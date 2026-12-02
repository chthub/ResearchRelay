"""Generic harness reuses the job-cgroup guard across roles and evaluator trees."""

import dataclasses
import json
import os
import signal
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from researchrelay import agentbox, memguard
from researchrelay.harness.agents import PiAgents
from researchrelay.harness.evaluator import EvaluatorRunner, _MemoryExecution
from researchrelay.harness.plugins.generic import audit

PI = ["/opt/node/bin/node", agentbox.PI_CLI, "--mode", "rpc"]


def fake_proc(root, pid, ppid, rss_mb, argv, children=""):
    folder = root / str(pid)
    (folder / "task" / str(pid)).mkdir(parents=True)
    (folder / "task" / str(pid) / "children").write_text(children)
    (folder / "status").write_text(
        f"Pid:\t{pid}\nPPid:\t{ppid}\nNSpid:\t{pid}\nRssAnon:\t{rss_mb * 1024} kB\n"
    )
    (folder / "cmdline").write_bytes(b"\0".join(a.encode() for a in argv) + b"\0")


def role_tree(proc, leader, python_mb, *, pi_mb=600):
    fake_proc(proc, leader, 1, 2, ["/usr/bin/bwrap"], f"{leader + 1}")
    fake_proc(proc, leader + 1, leader, 1, ["/usr/bin/bwrap"], f"{leader + 2}")
    fake_proc(proc, leader + 2, leader + 1, pi_mb, PI, f"{leader + 3} {leader + 4}")
    fake_proc(
        proc,
        leader + 3,
        leader + 2,
        900,
        [
            "/opt/venv/bin/python",
            "-I",
            memguard.HARNESS_FORWARDER,
            "/tmp/ready",
            "3128=/run/relay-proxy.sock",
            "18080=/run/relay-model.sock",
        ],
    )
    fake_proc(proc, leader + 4, leader + 2, python_mb, ["python", "fit.py"])


@pytest.mark.parametrize("evaluation_mb,root,pid", [(4000, 200, 204), (6000, 300, 302)])
def test_largest_killable_across_roles_and_evaluator(
    tmp_path, monkeypatch, evaluation_mb, root, pid
):
    proc = tmp_path / "proc"
    proc.mkdir()
    role_tree(proc, 100, 3000)
    role_tree(proc, 200, 5000, pi_mb=7000)
    fake_proc(proc, 300, 1, 2, ["bwrap"], "301")
    fake_proc(proc, 301, 300, 1, ["bwrap"], "302")
    fake_proc(proc, 302, 301, evaluation_mb, ["python", "score.py"], "303")
    fake_proc(proc, 303, 302, 10, ["python", "helper.py"])
    monkeypatch.setattr(memguard, "tightest", lambda _: (95 * 10**8, 10**10))
    killed = []
    roots = (100, 200, 300)
    guard = memguard.MemoryGuard(
        lambda: roots, [], proc_root=proc, kill=lambda pid, sig: killed.append((pid, sig))
    )
    event = guard.check()
    assert event is not None and event["root"] == root and event["pid"] == pid
    assert killed == [(p, signal.SIGKILL) for p in ([302, 303] if root == 300 else [204])]
    assert memguard.protected(memguard.snapshot(proc, 100), 100) == {100, 101, 102, 103}
    # The boot process carries Pi's argv and execs into Pi; accounting lives in Pi.
    boot = ("/opt/venv/bin/python", "-I", "/opt/harness/boot.py", "--", *PI)
    assert memguard._infrastructure(boot)
    roots = ()
    assert callable(guard.root) and guard.root() == ()


def test_only_infrastructure_is_never_killed(tmp_path, monkeypatch):
    for root in (100, 200):
        role_tree(tmp_path, root, 100)
        (tmp_path / str(root + 2) / "task" / str(root + 2) / "children").write_text(
            str(root + 3)
        )
    monkeypatch.setattr(memguard, "tightest", lambda _: (95, 100))
    killed = []
    guard = memguard.MemoryGuard(
        lambda: (100, 200), [], proc_root=tmp_path, kill=lambda pid, sig: killed.append(pid)
    )
    event = guard.check()
    assert event is not None and not event["killed"]
    assert "infrastructure" in event["reason"] and killed == []


@pytest.mark.parametrize(
    "argv,label",
    [
        (
            ["/opt/venv/bin/python3.12", "-u", "/hidden/score.py", "--value", "secret"],
            "python3.12 score.py",
        ),
        (["/opt/venv/bin/python", "-c", "secret", "/hidden/data.py"], "python"),
        (["/opt/bin/scorer", "/hidden/data.py", "secret"], "scorer"),
    ],
)
def test_memory_guard_event_only_names_executable_and_script(tmp_path, monkeypatch, argv, label):
    fake_proc(tmp_path, 100, 1, 2, ["bwrap"], "101")
    fake_proc(tmp_path, 101, 100, 800, argv)
    monkeypatch.setattr(memguard, "tightest", lambda _: (95, 100))
    guard = memguard.MemoryGuard(100, [], proc_root=tmp_path, kill=lambda pid, sig: None)
    record = guard.check()
    assert record is not None and record["killed"]
    assert record["command"] == label and f"({label})" in memguard.message(record)
    assert "/hidden/" not in json.dumps(record) and "secret" not in json.dumps(record)


def event(root, *, killed=True):
    return {
        "root": root,
        "pid": root + 4,
        "sandbox_pid": 11,
        "command": "python fit.py",
        "process_gb": 5.0,
        "cgroup_gb": 90.0,
        "limit_gb": 100.0,
        "killed": killed,
        "killed_pids": [root + 4] if killed else [],
        "reason": "killed largest process",
    }


def session(root, role, *, closed=False, paused=False, send_error=False):
    sent = []

    def send(command):
        if send_error:
            raise BrokenPipeError("already closed")
        sent.append(command)
        return object()

    instance = f"{role}-{root}"
    return SimpleNamespace(
        role=role,
        private=Path(instance),
        host=Path("host"),
        disposed=closed,
        request={"number": root},
        request_delta={},
        request_line=1,
        prompt="role prompt",
        handle=SimpleNamespace(
            process=SimpleNamespace(pid=root, poll=lambda: 0 if closed else None),
            context=SimpleNamespace(principal=SimpleNamespace(instance_id=instance + "-launch")),
            receipt=object() if closed else None,
            paused=paused,
            send=send,
        ),
    ), sent


def runner_with(tmp_path, events, sessions, evaluator=None):
    runner = PiAgents.__new__(PiAgents)
    runner.__dict__.update(
        root=tmp_path / "agents",
        _lock=threading.RLock(),
        _memory_lock=threading.RLock(),
        _guard=SimpleNamespace(drain=lambda: list(events)),
        _guard_sessions=sessions,
        _closed=False,
        _evaluator=evaluator,
    )
    return runner


def records(tmp_path, kind):
    return [
        r
        for line in (tmp_path / "events.jsonl").read_text().splitlines()
        if (r := json.loads(line))["type"] == kind
    ]


def test_only_affected_live_role_is_steered_and_host_message_recorded(tmp_path):
    worker, sent = session(200, "worker")
    reviewer, other = session(100, "experiment_reviewer")
    runner = runner_with(
        tmp_path, [event(200), event(100, killed=False)], {200: worker, 100: reviewer}
    )
    runner._memory_events()
    assert other == []
    assert sent == [
        {"type": "prompt", "streamingBehavior": "steer", "message": memguard.message(event(200))}
    ]
    messages = records(tmp_path, "host_message")
    assert len(messages) == 1 and messages[0]["message"] == sent[0]["message"]
    rows = records(tmp_path, "memory_guard")
    assert [(r["role"], r["instance"], r["experiment"], r["delivered"]) for r in rows] == [
        ("worker", "worker-200", 200, True),
        ("experiment_reviewer", "experiment_reviewer-100", 100, False),
    ]
    assert rows[0]["instance_id"] == "worker-200-launch"
    for key, value in event(200).items():
        assert rows[0][key] == value


@pytest.mark.parametrize("state", ["closed", "paused", "closing", "send_error"])
def test_ended_or_unsendable_role_only_records(tmp_path, state):
    role, sent = session(100, "worker", **({state: True} if state != "closing" else {}))
    runner = runner_with(tmp_path, [event(100)], {100: role})
    runner._closed = state == "closing"
    runner._memory_events()
    assert sent == [] and not records(tmp_path, "memory_guard")[0]["delivered"]
    assert records(tmp_path, "host_message") == []


def test_evaluator_event_marks_only_its_execution_and_never_steers(tmp_path):
    evaluator = EvaluatorRunner.__new__(EvaluatorRunner)
    evaluator.__dict__.update(
        _lock=threading.Lock(),
        _guard_executions={300: _MemoryExecution("execution_1", 7, "development", "scoring")},
    )
    worker, sent = session(200, "worker")
    runner = runner_with(tmp_path, [event(300)], {200: worker}, evaluator)
    runner._memory_events()
    assert sent == []
    row = records(tmp_path, "memory_guard")[0]
    assert (row["role"], row["instance"], row["experiment"], row["stage"]) == (
        "evaluator",
        "execution_1",
        7,
        "scoring",
    )
    assert not row["delivered"]
    assert evaluator._guard_executions[300].event == event(300)
    assert evaluator.memory_event(event(999)) is None


@pytest.mark.parametrize("enabled", [True, False])
def test_unavailable_or_disabled_guard_is_harmless(tmp_path, monkeypatch, capsys, enabled):
    calls = []

    def unavailable():
        calls.append(True)
        raise memguard.GuardUnavailable("test: no numeric memory.max")

    monkeypatch.setattr(memguard, "memory_cgroups", unavailable)
    runner = PiAgents(
        tmp_path / "agents",
        config={"memory_guard": enabled},
        runtime_env=Path(".venv"),
        node_modules=Path("node_modules"),
        cpus=1,
        deadline=time.monotonic() + 10,
        max_model_calls=1,
    )
    assert runner._guard is None
    runner._memory_events()
    runner.close()
    assert len(calls) == int(enabled)
    assert capsys.readouterr().err.splitlines() == (
        ["memory guard off: test: no numeric memory.max"] if enabled else []
    )


def test_generic_audit_counts_guard_events(tmp_path):
    run, out = tmp_path / "run", tmp_path / "audit"
    run.mkdir()
    out.mkdir()
    (run / "events.jsonl").write_text(
        "".join(
            json.dumps(
                {
                    "type": "memory_guard",
                    **event(root, killed=killed),
                    "delivered": delivered,
                }
            )
            + "\n"
            for root, killed, delivered in [
                (100, True, True),
                (200, True, False),
                (300, False, False),
            ]
        )
    )
    report = audit(run, out)
    assert report["anomalies"]["memory_guard"] == {"events": 3, "killed": 2, "delivered": 1}
    assert (
        "Memory guard: {'events': 3, 'killed': 2, 'delivered': 1}"
        in (out / "report.md").read_text()
    )


def fake_sandbox_proc(root, pid, ppid, rss_mb, argv, nspid=None):
    folder = root / str(pid)
    folder.mkdir()
    rss = f"RssAnon:\t{rss_mb * 1024} kB\nRssShmem:\t0 kB\n" if rss_mb is not None else ""
    nested = f"\t{nspid}" if nspid else ""
    status = f"Name:\tx\nPid:\t{pid}\nPPid:\t{ppid}\nNSpid:\t{pid}{nested}\n{rss}"
    (folder / "status").write_text(status)
    (folder / "cmdline").write_bytes(b"\0".join(a.encode() for a in argv) + b"\0")


@pytest.fixture
def sandbox_procs(tmp_path):
    """A host view of the sandbox: bwrap -> bwrap -> Pi (+ forwarder, bash tool -> python)."""
    proc = tmp_path / "proc"
    proc.mkdir()
    pi = ["/opt/node/bin/node", agentbox.PI_CLI, "--mode", "rpc"]
    fake_sandbox_proc(proc, 1, 0, None, ["/sbin/init"])
    fake_sandbox_proc(proc, 100, 1, 2, ["/usr/bin/bwrap", "--unshare-pid"])
    fake_sandbox_proc(proc, 101, 100, 1, ["/usr/bin/bwrap", "--unshare-pid"], nspid=1)
    fake_sandbox_proc(proc, 102, 101, 900, pi, nspid=2)
    fake_sandbox_proc(
        proc, 103, 102, 30, ["/opt/venv/bin/python", "-I", memguard.HARNESS_FORWARDER], nspid=3
    )
    fake_sandbox_proc(proc, 110, 102, 3, ["/bin/bash", "-c", "python densify.py"], nspid=10)
    fake_sandbox_proc(proc, 111, 110, 5000, ["python", "densify.py"], nspid=11)
    fake_sandbox_proc(proc, 112, 111, 700, ["python", "-c", "from multiprocessing ..."], nspid=12)
    fake_sandbox_proc(proc, 113, 112, None, ["python", "grandchild"], nspid=13)
    fake_sandbox_proc(proc, 120, 102, 800, ["lsp-server"], nspid=20)
    fake_sandbox_proc(proc, 200, 1, 9000, ["other", "job"])
    return proc


def test_memory_guard_kills_largest_agent_process_with_descendants(sandbox_procs):
    procs = memguard.snapshot(sandbox_procs)
    assert procs[111].rss == 5000 * 1024**2 and procs[113].rss == 0
    assert procs[111].nspid == 11 and procs[111].command == "python densify.py"
    assert memguard.protected(procs, 100) == {100, 101, 102, 103}
    # The tree walk through children files finds the same processes below the root.
    for pid, kids in {100: "101", 101: "102", 102: "103 110 120", 110: "111", 111: "112"}.items():
        (sandbox_procs / str(pid) / "task" / str(pid)).mkdir(parents=True)
        (sandbox_procs / str(pid) / "task" / str(pid) / "children").write_text(kids + " ")
    walked = memguard.snapshot(sandbox_procs, 100)
    assert set(walked) == set(procs) - {1, 113, 200} and walked[111] == procs[111]
    decision = memguard.choose(procs, 100)
    assert decision.victim is not None and decision.victim.pid == 111
    assert decision.kill == [111, 112, 113]
    # The agent process is still eligible when Pi itself uses the most memory.
    big_pi = {**procs, 102: dataclasses.replace(procs[102], rss=10**11)}
    decision = memguard.choose(big_pi, 100)
    assert decision.victim is not None and decision.victim.pid == 111
    assert decision.kill == [111, 112, 113]
    # The largest agent process is too small to matter: kill nothing.
    small = {pid: p for pid, p in procs.items() if pid not in {111, 112, 113}}
    small[120] = dataclasses.replace(small[120], rss=400 * 1024**2)
    small[102] = dataclasses.replace(small[102], rss=0)
    assert memguard.choose(small, 100).kill == []
    assert memguard.choose(small, 100, min_bytes=0).kill == [120]
    assert memguard.choose({}, 100).victim is None


def test_memory_guard_reads_the_limited_ancestor_cgroup(tmp_path):
    mount = tmp_path / "cgroup"
    job = mount / "system.slice/slurmstepd.scope/job_1"
    task = job / "step_batch/user/task_0"
    task.mkdir(parents=True)
    (tmp_path / "self").write_text(
        "0::/system.slice/slurmstepd.scope/job_1/step_batch/user/task_0\n"
    )
    for folder, limit in ((task, "max"), (task.parent, "max"), (job, str(10**10))):
        (folder / "memory.max").write_text(limit + "\n")
        (folder / "memory.stat").write_text("anon 4000000000\nfile 9000000000\nshmem 500000000\n")
    cgroups = memguard.memory_cgroups(tmp_path / "self", mount)
    assert cgroups == [(job, 10**10)]
    assert memguard.tightest(cgroups) == (4_500_000_000, 10**10)
    (job / "memory.max").write_text("max\n")
    with pytest.raises(memguard.GuardUnavailable):
        memguard.memory_cgroups(tmp_path / "self", mount)
    with pytest.raises(memguard.GuardUnavailable):
        memguard.memory_cgroups(tmp_path / "missing", mount)


def test_memory_guard_threshold_and_debounce(tmp_path, sandbox_procs, monkeypatch):
    usage = {"used": 0}
    monkeypatch.setattr(memguard, "tightest", lambda cgroups: (usage["used"], 10**10))
    now = {"t": 0.0}
    killed = []
    guard = memguard.MemoryGuard(
        100,
        [],
        proc_root=sandbox_procs,
        clock=lambda: now["t"],
        kill=lambda pid, sig: killed.append(pid),
    )
    usage["used"] = 8_900_000_000  # below 90%
    assert guard.check() is None and not killed
    usage["used"] = 9_100_000_000
    event = guard.check()
    assert event is not None and event["killed"] and killed == [111, 112, 113]
    assert event["sandbox_pid"] == 11 and event["cgroup_gb"] == 9.1 and event["limit_gb"] == 10.0
    now["t"] = 1.0
    assert guard.check() is None  # debounced
    usage["used"] = 5_000_000_000
    assert guard.check() is None  # dropped below: next episode may kill at once
    usage["used"] = 9_500_000_000
    assert guard.check() is not None and len(killed) == 6
    now["t"] = 3.5
    assert guard.check() is not None and len(killed) == 9  # still over after 2 s
    assert [e["killed"] for e in guard.drain()] == [True, True, True]
    # Nothing killable: one record per episode, no kills.
    guard.root = 200
    now["t"] = 6.0
    event = guard.check()
    assert event is not None and not event["killed"] and len(killed) == 9
    now["t"] = 9.0
    assert guard.check() is None


def test_memory_guard_turns_itself_off_without_cgroups(monkeypatch, capsys):
    def missing():
        raise memguard.GuardUnavailable("no cgroup v2 entry")

    monkeypatch.setattr(memguard, "memory_cgroups", missing)
    assert memguard.MemoryGuard.start_for(os.getpid()) is None
    assert "memory guard off" in capsys.readouterr().err
