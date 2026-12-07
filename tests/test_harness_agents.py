"""Real namespace + fake Pi JSONL acceptance; no real model or credentials."""

import http.client
import json
import os
import shutil
import subprocess
import sys
import time
import tomllib
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Event, Thread
from types import SimpleNamespace

import pytest
from harness_role_helpers import feed_scripted_requests

from researchrelay.common import write_json
from researchrelay.harness import agents, pi_launch, worker_resources
from researchrelay.harness.agents import AgentError, PiAgents, ToolHandlers
from researchrelay.harness.engine import run_role
from researchrelay.harness.gpu import GPUJobs
from researchrelay.harness.gpu_backends import JobSpec, JobStatus, LocalBackend
from researchrelay.harness.requests import HOST_FIELDS, read_request, request_records
from researchrelay.harness.task import RESPONSE_FIELDS
from researchrelay.modelrelay import ModelRelay
from researchrelay.providers import claude, codex, deepseek, glm
from researchrelay.providers.codex import AUTH_RESTART_NOTE, QUOTA_RESTART_NOTE
from researchrelay.runtime import providers
from researchrelay.runtime.providers import ProviderResources

PROJECT = Path(__file__).parents[1]
FIXTURES = PROJECT / "tests/fixtures/harness_agents"
pytestmark = pytest.mark.integration


@pytest.fixture
def setup(tmp_path, monkeypatch):
    project = tmp_path / "project"
    prompts = project / "config/harness-roles"
    prompts.mkdir(parents=True)
    (prompts / "common.md").write_text("Shared harness instructions")
    for role in RESPONSE_FIELDS:
        (prompts / f"{role}.md").write_text(f"You are {role}")
    for relative in (
        "pi-extensions/harness-bridge/index.ts",
        "pi-extensions/harness-bridge/gpu.ts",
        "pi-extensions/harness-bridge/host.ts",
        "pi-extensions/harness-bridge/respond.ts",
        "pi-extensions/harness-bridge/accounting.ts",
        "pi-extensions/no-detach/index.ts",
    ):
        target = project / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(PROJECT / relative, target)
    modules = tmp_path / "modules"
    cli = modules / "@earendil-works/pi-coding-agent/dist/bundle/cli.js"
    cli.parent.mkdir(parents=True)
    shutil.copyfile(FIXTURES / "fake_pi.cjs", cli)
    feed_scripted_requests(monkeypatch, modules)
    released = []

    @contextmanager
    def provider(run, config, **kwargs):
        if config.get("auth_file") or config["provider"] in {deepseek.NAME, claude.NAME, glm.NAME}:
            with providers.provider_runtime(run, config, **kwargs) as resources:
                yield resources
            released.append(run)
            return
        # Synthetic credentials only; each process gets a distinct private Pi home.
        (run / "pi-home/auth.json").write_text(
            json.dumps(
                {"test_only_token": json.loads((run / "host/role.json").read_text())["instance_id"]}
            )
        )
        try:
            yield ProviderResources()
        finally:
            released.append(run)

    monkeypatch.setattr(pi_launch, "PROJECT", project)
    monkeypatch.setattr(agents, "provider_runtime", provider)
    config = {
        "provider": "openai-codex",
        "model": "gpt-6.1-sol",
        "thinking": "high",
        "snapshot": {"providers": {"openai-codex": {"models": [{"id": "gpt-6.1-sol"}]}}},
    }
    runners = []

    def make(budget=20, seconds=30, cpus=1, max_workers=1):
        runtime_env = Path(sys.prefix)
        runner = PiAgents(
            tmp_path / f"roles-{len(runners)}",
            config={**config, "max_workers": max_workers},
            runtime_env=runtime_env,
            node_modules=modules,
            cpus=cpus,
            deadline=time.monotonic() + seconds,
            max_model_calls=budget,
        )
        runners.append(runner)
        return runner

    yield make, released
    for runner in runners:
        runner.close()
        assert not runner._sessions


def request(role="worker", *, workspace, **extra):
    response = {
        "worker": {"summary": "done"},
        "planner": {
            "experiments": [{"instruction": "try this", "kind": "candidate", "parent": 0}],
            "stop": False,
        },
        "experiment_reviewer": {
            "verdict": "approve",
            "feedback": "fine",
            "implementation": "as_planned",
        },
        "finish_reviewer": {"verdict": "revise", "feedback": "fix this", "goal_met": False},
    }[role]
    sandbox = f"/work/{workspace.name}"
    return {
        "workspace": sandbox,
        "output_directory": f"{sandbox}/output",
        "response": response,
        "attempts": 1,
        "parallel_delay": 0,
        **({"current_candidate": f"{sandbox}/output"} if role == "experiment_reviewer" else {}),
        **extra,
    }


def act(
    runner, workspace, role="worker", on_question=None, tools: ToolHandlers | None = None,
    resource_note="", **extra,
):
    if on_question is not None:
        tools = {"ask_planner": lambda _, args: {"answer": on_question(args["question"])}}
    return run_role(
        runner,
        role,
        request(role, workspace=workspace, **extra),
        experiment=extra.get(
            "number", extra.get("experiment", extra.get("selection", {}).get("number"))
        ),
        inputs={},
        materials={},
        workspace=workspace,
        deadline=time.monotonic() + 15,
        tools=tools, resource_note=resource_note,
    )


def prompt_rows(directory):
    return [
        json.loads(line) for line in (directory / "fake.prompts.jsonl").read_text().splitlines()
    ]


def tool_replies(directory):
    return [
        json.loads(line) for line in (directory / "fake.responses.jsonl").read_text().splitlines()
    ]


def test_respond_receipt_text_keeps_protocol_acceptance():
    subprocess.run(
        [
            "node",
            "--experimental-strip-types",
            "--input-type=module",
            "-e",
            """
            import assert from 'node:assert/strict';
            import {installRespond} from './pi-extensions/harness-bridge/respond.ts';
            let tool;
            const pi = {registerTool(spec) { tool = spec; }};
            for (const message of [undefined, 'Selection recorded.']) {
              installRespond(pi, async () => ({accepted: true, message}), 'planner');
              const reply = await tool.execute('1', {response: {}}, new AbortController().signal);
              assert.equal(reply.content[0].text, message ?? 'Received.');
              assert.equal(reply.terminate, true);
            }
            """,
        ],
        cwd=PROJECT,
        check=True,
    )


def test_role_launch_uses_packaged_resources(setup, tmp_path, monkeypatch):
    build = tomllib.loads((PROJECT / "pyproject.toml").read_text())["tool"]["hatch"]["build"]
    includes = build["targets"]["wheel"].get("force-include", {})
    installed = tmp_path / "site-packages"
    for source in ("config/harness-roles", "pi-extensions"):
        shutil.copytree(PROJECT / source, installed / includes[source])
    package = installed / "researchrelay"
    monkeypatch.setattr(pi_launch, "PACKAGE_ROOT", package)
    monkeypatch.setattr(pi_launch, "PROJECT", tmp_path / "no-checkout")

    make, _ = setup
    runner = make()
    assert act(runner, tmp_path / "shared/work")["summary"] == "done"
    prompts = package / "config/harness-roles"
    host = runner.root / "work-worker/host"
    assert (host / "prompt.md").read_text() == (
        (prompts / "common.md").read_text() + "\n\n" + (prompts / "worker.md").read_text()
    )
    paths = json.loads((host / "paths.json").read_text())["paths"]
    mounts = {p["target"]: p["source"] for p in paths}
    assert mounts["/opt/harness/harness-bridge"] == str(
        package / "pi-extensions/harness-bridge"
    )
    assert (package / "pi-extensions/harness-bridge/accounting.ts").is_file()
    assert not any("research-tools" in target for target in mounts)
    assert mounts["/opt/relay/ext/no-detach"] == str(package / "pi-extensions/no-detach")


@pytest.mark.skipif(len(os.sched_getaffinity(0)) < 2, reason="needs distinct worker and GPU masks")
def test_worker_gpu_completion_wakes_and_submission_cancels_jobs(setup, monkeypatch, tmp_path):
    public = tmp_path / "public.txt"
    public.write_text("public data")

    class Backend(LocalBackend):
        ticks = 0
        jobs: dict[str, JobSpec] = {}
        cancelled: list[str] = []

        def submit(self, spec):
            launch = json.loads((spec.directory / "launch.json").read_text())
            assert launch["command"][-3:] == ["/work/worker_reviewer1/gpu-check.py", "x y", ";"]
            assert launch["mounts"] == [[str(public), "/inputs/data/public"]]
            self.jobs[spec.directory.name] = spec
            return spec.directory.name

        def poll(self, handles):
            self.ticks += 1
            if self.ticks == 1:
                return {handle: JobStatus("running") for handle in handles}
            results = {}
            for handle in handles:
                if self.jobs[handle] == next(iter(self.jobs.values())):
                    self.jobs[handle].stdout.write_text("42\n")
                    results[handle] = JobStatus("succeeded", 0)
            return results

        def cancel(self, handle):
            self.cancelled.append(handle)
            return JobStatus("cancelled")

    make, _ = setup
    original_affinity = os.sched_getaffinity(0)
    pool = sorted(original_affinity)[:2]
    try:
        os.sched_setaffinity(0, pool)
        backend = Backend({})
        monkeypatch.setattr("researchrelay.harness.gpu.make_backend", lambda _: backend)
        runner = make()
        gpu = GPUJobs(
            runner.root.parent, {
                "backend": "local",
                "max_gpus_per_job": 2,
                "max_minutes_per_job": 2,
                "max_running_jobs_per_experiment": 1,
                "max_jobs_per_experiment": 2,
                "max_gpu_hours": 1,
                "local": {"cpus_per_gpu": 2, "memory_per_gpu": "1G"},
            }, Path(sys.prefix),
        )
        workspace = runner.root.parent / "work/worker_reviewer1"
        os.sched_setaffinity(0, pool[:1])
        try:
            response = run_role(
                runner, "worker", request(workspace=workspace, number=1, fake="gpu"),
                inputs={"public": public}, materials={}, workspace=workspace,
                deadline=time.monotonic() + 15, experiment=1, tools=gpu.tools(1),
                resource_note=gpu.resource_message(),
                background_work=lambda: gpu.has_active(1),
            )
            assert response["gpu_output"] == "42\n"
            gpu.cancel_experiment(1, "worker submitted result")
        finally:
            gpu.close()
    finally:
        os.sched_setaffinity(0, original_affinity)
    prompt, = (row["message"] for row in prompt_rows(workspace))
    assert "CPUs assigned to this experiment: 1." in prompt
    assert "Local GPU jobs are also limited to 2 CPUs per job." in prompt
    assert runner.model_calls == 1
    records = [json.loads(p.read_text()) for p in (workspace / "gpu-jobs").glob("*/record.json")]
    assert sorted(record["state"] for record in records) == ["cancelled", "succeeded"]
    assert all(record["cpus"] == 2 for record in records)
    assert len(backend.cancelled) <= 1  # The second job might still be in the host queue.


@pytest.mark.parametrize("early_end", [True, False], ids=["cancelled-early", "normal-reply"])
def test_queued_bridge_end_does_not_block_later_request(setup, tmp_path, early_end):
    make, _ = setup
    runner = make(seconds=5)
    steps = []

    def probe(_, args):
        steps.append(args["step"])
        return args

    reply = act(
        runner, tmp_path / "shared/work", tools={"bridge_probe": probe},
        fake="queued_tool_end", early_end=early_end,
    )
    assert reply["summary"] == "done"
    assert steps == (["first", "final"] if early_end else ["first", "second", "final"])


@pytest.mark.parametrize("end_after_notice", [False, True])
def test_worker_waits_for_async_bash_before_reminding(setup, tmp_path, end_after_notice):
    make, _ = setup
    runner = make()
    workspace = tmp_path / "shared/work"
    reply = act(runner, workspace, fake="background_bash", end_after_notice=end_after_notice)
    assert reply["summary"] == "done"
    assert len(prompt_rows(workspace)) == 1 + end_after_notice
    log = runner.root / "work-worker/logs/trajectory.jsonl"
    trail = [json.loads(line) for line in log.read_text().splitlines()]
    idle = next(i for i, event in enumerate(trail) if event["type"] == "agent_settled")
    notice = next(
        i for i, event in enumerate(trail)
        if event.get("message", {}).get("customType") == "async_bash_result"
    )
    assert idle < notice
    assert not any(
        event["type"] == "response" and event.get("command") == "prompt"
        for event in trail[idle + 1:notice]
    )


@pytest.mark.parametrize("idle", [False, True], ids=["steer-running", "prompt-idle"])
def test_timed_message_reaches_live_session_once(setup, monkeypatch, tmp_path, idle):
    make, _ = setup
    runner = make()
    workspace = tmp_path / "shared/work"
    notice_at = time.monotonic() + 5
    due = False
    poll = runner._poll
    sent = []
    submitted = []

    def observe(session):
        nonlocal due
        observed = poll(session)
        if not idle and session.handle.state.agent_starts:
            due = True
        return observed

    def follow_up(_text):
        nonlocal due
        if submitted:
            return None
        assert idle
        due = True
        return "Keep working."

    def notice():
        sent.append("Time left: 1 min.")
        return sent[-1]

    def respond(_context, args):
        submitted.append(args["response"])
        return {"accepted": True}

    monkeypatch.setattr(runner, "_poll", observe)
    monkeypatch.setattr(agents, "time", SimpleNamespace(
        time=time.time, sleep=time.sleep,
        monotonic=lambda: max(time.monotonic(), notice_at) if due else time.monotonic(),
    ))
    runner.act(
        "worker", request(workspace=workspace, fake="timed_message", idle=idle),
        inputs={}, materials={}, workspace=workspace, deadline=runner.deadline, experiment=1,
        message=lambda *_: "Start working.",
        follow_up=follow_up, tools={"respond": respond},
        background_work=lambda: idle and not submitted,
        timed_message=(notice_at, notice),
    )
    assert sent == ["Time left: 1 min."]
    assert len(submitted) == 1
    assert runner.model_calls == (2 if idle else 1)
    assert [row["message"] for row in prompt_rows(workspace)] == (
        ["Start working.", *sent] if idle else ["Start working."]
    )
    trajectory = runner.root / "work-worker/logs/trajectory.jsonl"
    replies = [json.loads(line) for line in trajectory.read_text().splitlines()]
    dispositions = [
        row["data"]["disposition"] for row in replies
        if row["type"] == "response" and row.get("command") == "prompt"
        and row.get("data", {}).get("disposition") != "handled"
    ]
    assert dispositions == ["started", "started" if idle else "queued"]


def test_prompt_response_and_readonly_mounts(setup, tmp_path):
    make, released = setup
    runner = make()
    train = tmp_path / "train.txt"
    train.write_text("public train")
    candidate = tmp_path / "candidate"
    candidate.mkdir()
    (candidate / "value").write_text("candidate output")
    secret = tmp_path / "private-evaluator"
    secret.write_text("never expose")
    result = run_role(
        runner,
        "worker",
        request(workspace=tmp_path / "shared/work", inspect=True, host_only=str(secret)),
        experiment=None,
        inputs={"train": train},
        materials={"reference": candidate},
        workspace=tmp_path / "shared" / "work",
        deadline=time.monotonic() + 15,
    )
    assert result["summary"] == "done"
    prompts = (tmp_path / "shared/work/fake.prompts.jsonl").read_text().splitlines()
    message = json.loads(prompts[0])["message"]
    assert "Your output directory: /work/work/output" in message
    assert "worker-response.json" not in message
    assert result["system_prompt"] == "Shared harness instructions\n\nYou are worker"
    assert result["readonly"] and result["host_hidden"] and result["output_exists"]
    assert result["data"] == "public train" and result["candidate"] == "candidate output"
    assert train.read_text() == "public train"
    assert runner.model_calls == 1 and len(released) == 1
    assert not runner._sessions
    saved = next(runner.root.glob("*-worker/host/paths.json"))
    snapshot = json.loads(saved.read_text())
    assert snapshot["resources"]["cpus"] == 1
    assert len(snapshot["resources"]["cpu_ids"]) == 1
    assert snapshot["resources"]["memory_scope"] == "shared_job"
    paths = snapshot["paths"]
    by_target = {p["target"]: p for p in paths}
    assert by_target["/work"]["source"] == str(tmp_path / "shared")
    assert by_target["/work"]["mode"] == "ro"
    assert by_target["/work/work"]["source"] == str(tmp_path / "shared/work")
    assert by_target["/work/work"]["mode"] == "rw"
    assert result["cwd"] == result["workspace"] == "/work/work"
    assert result["output_directory"] == "/work/work/output"
    assert "response_path" not in result
    assert json.loads((tmp_path / "shared/work/worker-response.json").read_text()) == result
    assert by_target["/inputs/data/train"]["source"] == str(train)
    assert by_target["/inputs/data/train"]["mode"] == "ro"
    assert by_target["/pi/auth.json"]["mode"] == "ro"
    assert result["controls_hidden"]
    assert not any(p.startswith("/materials/host") for p in by_target)
    assert read_request(saved.parent / "request.jsonl")["workspace"] == "/work/work"
    assert by_target["/opt/harness/harness-bridge"]["mode"] == "ro"
    assert by_target["/opt/harness/boot.py"]["mode"] == "ro"
    assert "/evidence" not in by_target
    assert not (saved.parent.parent / "evidence").exists()
    assert str(secret) not in json.dumps(paths)


@pytest.mark.parametrize("fake", [None, "bad_once"])
def test_worker_opens_copied_session_and_gets_continuation_and_assignment(setup, tmp_path, fake):
    from test_harness_resume import source_run

    from researchrelay.harness.resume import load_resume

    source, task, config, limits = source_run(tmp_path)
    (source / "work/worker_reviewer1/worker-response.json").unlink()
    session = source / "sessions/worker_reviewer1-worker/worker.jsonl"
    session.parent.mkdir(parents=True)
    session.write_text(
        '{"type":"session","version":3,"id":"old","cwd":"/work/worker_reviewer1"}\n'
        '{"type":"message","id":"u1","parentId":null,"message":'
        '{"role":"user","content":"Sum"}}\n'
    )
    (source / "work/worker_reviewer1/checks.txt").write_text("previous check")
    make, _ = setup
    runner = make()
    resume = load_resume(source, task, config, limits)
    destination = runner.root.parent
    resume.copy_to(destination)
    runner.root = destination / "agents"
    workspace = destination / "work/worker_reviewer1"
    result = act(
        runner, workspace, number=1, attempt=0, fake=fake, task={"outputs": ["answer.txt"]}
    )
    assert result["summary"] == "done"
    assert result["session_directory"] == "/pi/shared-sessions"
    assert result["session_file"] == "/pi/shared-sessions/worker.jsonl"
    assert "session_id" not in result
    assert result["session_prompts"] == 2
    prompts = prompt_rows(workspace)
    assert len(prompts) == 1 and prompts[0]["message"].startswith("The run was interrupted")
    assert "Implement the assignment" in prompts[0]["message"]
    if fake:
        assert "Response must be a JSON object" in tool_replies(workspace)[0]["error"]
    assert (workspace / "checks.txt").read_text() == "previous check"
    assert (workspace / "output/answer.txt").read_text() == "42"
    saved = next(runner.root.glob("*-worker/host/request.jsonl"))
    req = read_request(saved)
    assert (
        set(req)
        == set(
            request(
                workspace=workspace,
                number=1,
                attempt=0,
                fake=fake,
                task={"outputs": ["answer.txt"]},
            )
        )
        - HOST_FIELDS
    )
    assert "interrupted" not in saved.read_text()
    assert session.read_text().count('"role":"user"') == 1  # Source session remains unchanged.


@pytest.mark.parametrize(
    "role,extra,notice",
    [
        (
            "experiment_reviewer",
            {"number": 1, "incremental": True, "prior_findings": {"feedback": "check repair"}},
            "Re-check the earlier findings",
        ),
        (
            "finish_reviewer",
            {"selection": {"number": 1, "candidate": "/work/shared/output"}},
            "Review the delivery and assess whether it meets the task goal.",
        ),
        (
            "planner",
            {
                "mode": "answer_question",
                "experiment": 1,
                "question": "Which input?",
                "response": {"answer": "Use the public input."},
            },
            "Answer with the respond tool",
        ),
    ],
)
def test_copied_role_context_continues_with_current_notification(
    setup, tmp_path, role, extra, notice
):
    make, _ = setup
    first = make()
    workspace = tmp_path / "shared" / role
    with pytest.raises(AgentError, match="No accepted response"):
        act(first, workspace, role, fake="missing", **extra)
    first.close()
    source_request = next(first.root.glob("*/host/request.jsonl"))
    runner = make()
    target = runner.root / source_request.relative_to(first.root)
    target.parent.mkdir(parents=True)
    shutil.copyfile(source_request, target)
    prompt_log = (
        source_request.parents[1] / "pi-home" if role == "experiment_reviewer" else workspace
    ) / "fake.prompts.jsonl"
    previous_prompts = prompt_log.read_text().splitlines()
    result = act(runner, workspace, role, fake=None, **extra)
    assert result["session_prompts"] == 3
    if role == "experiment_reviewer":
        prompt_log = target.parents[1] / "pi-home/fake.prompts.jsonl"
        prompts = [json.loads(line) for line in prompt_log.read_text().splitlines()]
    else:
        prompts = [
            json.loads(line)
            for line in prompt_log.read_text().splitlines()[len(previous_prompts) :]
        ]
    assert len(prompts) == 1
    message = prompts[0]["message"]
    assert message.startswith("The run was interrupted") and notice in message
    assert "response_path" not in request_records(target)[-1]



@pytest.mark.parametrize("final_repair", [False, True], ids=["result", "final"])
@pytest.mark.parametrize("keep_session", [False, True], ids=["missing-session", "original-session"])
def test_worker_repair_reopens_original_session_or_starts_fresh(
    setup, tmp_path, final_repair, keep_session
):
    make, released = setup
    runner = make()
    workspace = tmp_path / "work/worker_reviewer1"
    first = act(runner, workspace, attempt=0)
    session = runner.root.parent / "sessions" / f"{workspace.name}-worker" / "worker.jsonl"
    original = session.read_text()
    assert first["session_prompts"] == 1
    feedback = {
        "verdict": "revise",
        "feedback": "Fix the off-by-one implementation; preserve the design.",
        **({"goal_met": False} if final_repair else {}),
    }
    (workspace / "review.json").write_text(json.dumps(feedback))
    evaluation_path = "/work/worker_reviewer1/evaluation.json"
    (workspace / "evaluation.json").write_text('{"valid":false,"score":null}')
    if not keep_session:
        session.unlink()
    result = act(
        runner,
        workspace,
        attempt=1,
        repair=feedback,
        repair_round=0 if final_repair else 1,
        evaluation_path=evaluation_path,
    )
    assert result["session_file"] == first["session_file"] == "/pi/shared-sessions/worker.jsonl"
    assert result["session_prompts"] == (2 if keep_session else 1)
    turn = prompt_rows(workspace)[-1]
    assert "without changing the hypothesis" in turn["message"]
    assert feedback["feedback"] in turn["message"] and evaluation_path in turn["message"]
    if keep_session:
        assert session.read_text().startswith(original)
        assert "Assignment:" not in turn["message"] and "Task:" not in turn["message"]
    else:
        assert "Your output directory:" in turn["message"]
    assert len(released) == 2 and not runner._sessions
    folders = list(runner.root.glob("*-worker"))
    assert [folder.name for folder in folders] == ["worker_reviewer1-worker"]
    rows = request_records(folders[0] / "host/request.jsonl")
    assert len(rows) == 2 and "response_path" not in rows[1]
    assert rows[1]["repair"] == feedback
    assert all(not HOST_FIELDS.intersection(row) for row in rows)
    assert json.loads((folders[0] / "host/context.json").read_text())["attempt"] == 1
    launches = [
        r
        for r in request_records(folders[0] / "logs/trajectory.jsonl")
        if r.get("type") == "role_launch"
    ]
    assert [r["launch"] for r in launches] == [1, 2]


@pytest.mark.parametrize("usage_on_entry", [False, True], ids=["message-end", "completion-entry"])
def test_host_records_usage_and_cost_without_double_counting(setup, tmp_path, usage_on_entry):
    from researchrelay.harness.builtin_audit import audit

    make, _ = setup
    runner = make()
    usage = {
        "input": 10,
        "output": 5,
        "cacheRead": 20,
        "cacheWrite": 30,
        "reasoning": 2,
        "totalTokens": 65,
        "cost": {
            "input": 0.00001,
            "output": 0.000025,
            "cacheRead": 0.000001,
            "cacheWrite": 0.0000375,
            "total": 0.0000735,
        },
    }
    act(
        runner,
        tmp_path / "work/worker_reviewer3",
        number=3,
        synthetic_usage=usage,
        usage_on_entry=usage_on_entry,
    )
    events = request_records(runner.root.parent / "events.jsonl")
    saved = [event for event in events if event.get("usage") is not None]
    assert len(saved) == 1
    event = saved[0]
    assert event["type"] == ("model_request" if usage_on_entry else "model_usage")
    (start,) = [
        row["data"]
        for row in events
        if row["type"] == "model_request" and row["data"]["phase"] == "start"
    ]
    completion = event["data"] if usage_on_entry else event
    assert completion["instance_id"] == start["instance_id"]
    assert completion["call_id"] == start["call_id"]
    assert event["usage"] == usage and event["cost"] == usage["cost"]
    assert event["role"] == "worker" and event["experiment"] == 3
    assert event["provider"] == "openai-codex" and event["model"] == "gpt-6.1-sol"
    # PiAgents test roots are named roles-N; audit the same private artifacts via a link.
    (runner.root.parent / "agents").symlink_to(runner.root, target_is_directory=True)
    out = tmp_path / "audit"
    out.mkdir()
    report = audit(runner.root.parent, out)["usage"]
    assert report["totals"]["requests"] == report["totals"]["usage_requests"] == 1
    assert report["totals"]["cost_usd"]["total"] == usage["cost"]["total"]
    assert report["by_experiment"]["3"]["tokens"]["reasoning"] == 2


def test_pi_native_retry_settings(setup, tmp_path):
    make, _ = setup
    runner = make()
    act(runner, tmp_path / "shared/work")
    settings = json.loads(next(runner.root.glob("*/pi-home/settings.json")).read_text())
    assert settings["retry"] == {
        "enabled": True,
        "maxRetries": 12,
        "baseDelayMs": 10000,
        "maxAgentDelayMs": 900000,
        "provider": {"maxRetries": 0},
    }


PROVIDER_ERROR = "Codex error: Unable to verify model access right now. Please retry."


def test_unrecognized_provider_error_resends_in_same_session(setup, tmp_path, monkeypatch):
    make, released = setup
    runner = make()
    work = tmp_path / "shared/work"
    monkeypatch.setattr(
        runner, "_wait_backoff", lambda session, *_: runner._poll(session),
    )

    result = act(runner, work, number=7, provider_error=PROVIDER_ERROR, provider_error_at=1)

    assert result["summary"] == "done" and result["session_prompts"] == 2
    assert runner.model_calls == 2 and len(released) == 1
    first, resent = prompt_rows(work)
    assert resent["message"] == (
        "The previous turn ended with a provider error. This request is being resent in the same "
        "session.\n\n" + first["message"]
    )
    events = request_records(runner.root.parent / "events.jsonl")
    (retry,) = [event for event in events if event["type"] == "provider_retry"]
    (launch,) = [event for event in events if event["type"] == "role_launch"]
    assert {k: v for k, v in retry.items() if k != "timestamp"} == {
        "type": "provider_retry", "phase": "provider_retry", "role": "worker",
        "instance": "work-worker", "instance_id": launch["instance_id"], "experiment": 7,
        "attempt": 1, "max_attempts": 12, "delay_ms": 10_000, "error": PROVIDER_ERROR,
    }
    from researchrelay.harness.builtin_audit import audit

    out = tmp_path / "audit"
    out.mkdir()
    report = audit(runner.root.parent, out)
    assert report["anomalies"]["provider_retries"] == [retry | {"line": events.index(retry) + 1}]
    assert PROVIDER_ERROR in (out / "report.md").read_text()


def test_provider_error_after_retry_bound_is_reported(setup, tmp_path, monkeypatch):
    make, released = setup
    runner = make(seconds=3600)
    work = tmp_path / "shared/work"
    waits = []

    def wait_backoff(session, delay, deadline, starts_before):
        waits.append(delay)
        return runner._poll(session)

    monkeypatch.setattr(runner, "_wait_backoff", wait_backoff)
    with pytest.raises(AgentError, match="No accepted response") as caught:
        run_role(
            runner, "worker", request(workspace=work, provider_error=PROVIDER_ERROR),
            inputs={}, materials={}, workspace=work, deadline=runner.deadline, experiment=None,
        )
    assert str(caught.value).endswith(f"last provider error: {PROVIDER_ERROR}")
    assert len(prompt_rows(work)) == runner.model_calls == 13 and len(released) == 1
    assert waits == [10, 20, 40, 80, 160, 320, 640] + [900] * 5
    events = request_records(runner.root.parent / "events.jsonl")
    retries = [event for event in events if event["type"] == "provider_retry"]
    assert [event["attempt"] for event in retries] == list(range(1, 13))
    assert all(event["error"] == PROVIDER_ERROR for event in retries)


@pytest.mark.parametrize("rolling", [False, True], ids=["serial", "rolling"])
def test_provider_retry_attaches_early_when_async_bash_wakes_pi_during_backoff(
    setup, tmp_path, monkeypatch, rolling
):
    make, released = setup
    runner = make()
    if rolling:
        runner.begin_worker_batch(1, rolling=True)
    work = tmp_path / "shared/work"
    real_wait_backoff = runner._wait_backoff

    def wait_backoff(session, delay, deadline, starts_before):
        (work / "in_backoff").write_text("1")
        return real_wait_backoff(session, delay, deadline, starts_before)

    monkeypatch.setattr(runner, "_wait_backoff", wait_backoff)
    started = time.monotonic()
    result = act(
        runner, work, number=31, fake="provider_error_async_wake",
        provider_error=PROVIDER_ERROR, provider_error_at=1,
    )
    elapsed = time.monotonic() - started
    # Real 10s backoff must wake early as soon as Pi resumes (including rolling budget grants).
    assert elapsed < 3.0
    assert result["summary"] == "done"
    assert len(prompt_rows(work)) == 1
    assert runner.model_calls == 2 and len(released) == 1
    events = request_records(runner.root.parent / "events.jsonl")
    assert not [event for event in events if event["type"] == "provider_retry"]


@pytest.mark.parametrize(
    "wake_error", [None, "Transient error during wake turn"], ids=["reminder", "second-error"]
)
def test_provider_retry_handles_async_turn_already_settled_during_backoff(
    setup, tmp_path, monkeypatch, wake_error
):
    make, released = setup
    runner = make()
    work = tmp_path / "shared/work"
    waits = 0

    def wait_backoff(session, delay, deadline, starts_before):
        nonlocal waits
        waits += 1
        if waits == 1:
            (work / "in_backoff").write_text("1")
            limit = time.monotonic() + 5
            while not (work / "wake.settled").exists() and time.monotonic() < limit:
                time.sleep(0.005)
            assert (work / "wake.settled").exists()
        return runner._poll(session)

    monkeypatch.setattr(runner, "_wait_backoff", wait_backoff)
    result = act(
        runner, work, number=31, fake="provider_error_async_settled",
        provider_error=PROVIDER_ERROR, provider_error_at=1, wake_error=wake_error,
    )
    assert result["summary"] == "done"
    assert len(prompt_rows(work)) == 2 and runner.model_calls == 3 and len(released) == 1
    events = request_records(runner.root.parent / "events.jsonl")
    retries = [event for event in events if event["type"] == "provider_retry"]
    if wake_error is None:
        assert retries == []
    else:
        assert len(retries) == 1 and retries[0]["error"] == wake_error


@pytest.mark.parametrize(
    "wake_error", [None, "Transient error before exit"], ids=["reminder-dead", "retry-dead"]
)
def test_provider_retry_raises_clean_exit_error_if_pi_exits_after_settling_in_backoff(
    setup, tmp_path, monkeypatch, wake_error
):
    make, released = setup
    runner = make()
    work = tmp_path / "shared/work"

    def wait_backoff(session, delay, deadline, starts_before):
        (work / "in_backoff").write_text("1")
        limit = time.monotonic() + 5
        while not (work / "wake.settled").exists() and time.monotonic() < limit:
            time.sleep(0.005)
        assert (work / "wake.settled").exists()
        while time.monotonic() < limit:
            observation = runner._poll(session)
            if not observation.running:
                return observation
            time.sleep(0.005)
        raise AssertionError("Fake Pi did not exit after settling")

    monkeypatch.setattr(runner, "_wait_backoff", wait_backoff)
    with pytest.raises(AgentError, match="Pi exited before the role settled"):
        act(
            runner, work, number=31, fake="provider_error_async_settled",
            provider_error=PROVIDER_ERROR, provider_error_at=1,
            wake_error=wake_error, exit_after_settle=True,
        )
    assert len(released) == 1


def test_provider_retry_queues_follow_up_on_streaming_toctou_race(setup, tmp_path, monkeypatch):
    make, released = setup
    runner = make()
    work = tmp_path / "shared/work"
    monkeypatch.setattr(
        runner, "_wait_backoff", lambda session, *_: runner._poll(session),
    )

    result = act(
        runner, work, number=31, fake="provider_error_toctou_streaming",
        provider_error=PROVIDER_ERROR, provider_error_at=1,
    )
    assert result["summary"] == "done"
    assert runner.model_calls == 2 and len(released) == 1
    first, queued = prompt_rows(work)
    assert first["streamingBehavior"] == "followUp"
    assert queued["streamingBehavior"] == "followUp" and queued["queued"] is True
    log = runner.root / "work-worker/logs/trajectory.jsonl"
    replies = [json.loads(line) for line in log.read_text().splitlines()]
    dispositions = [
        row["data"]["disposition"] for row in replies
        if row["type"] == "response" and row.get("command") == "prompt"
        and row.get("data", {}).get("disposition") != "handled"
    ]
    assert dispositions == ["started", "queued"]


def test_rejected_host_command_preserves_pi_error_detail(setup, tmp_path):
    make, released = setup
    runner = make()
    work = tmp_path / "shared/work"
    reason = "Cannot submit a prompt while compaction is in progress."

    with pytest.raises(AgentError) as caught:
        act(runner, work, fake="reject_prompt", reject_error=reason)
    assert str(caught.value) == f"Pi rejected the host command: {reason}"
    assert len(released) == 1


@pytest.fixture
def codex_setup(setup, tmp_path, monkeypatch):
    """Use the real credential provider with synthetic files, never the host profile."""
    monkeypatch.setattr(codex, "AUTH_REFRESH_WAIT_SECONDS", 0.3)
    make, released = setup
    runner = make()
    auth = tmp_path / "synthetic-auth.json"
    expires = (time.time() + 86400) * 1000

    def replace(access="synthetic-old-access", expiry=expires):
        temporary = auth.with_suffix(".new")
        temporary.write_text(
            json.dumps(
                {
                    "openai-codex": {
                        "type": "oauth",
                        "access": access,
                        "refresh": "synthetic-host-refresh",
                        "accountId": "synthetic-account",
                        "expires": expiry,
                    }
                }
            )
        )
        temporary.chmod(0o600)
        temporary.replace(auth)

    replace()
    # A role override must win over an unusable run-wide auth path.
    runner.config["auth_file"] = str(tmp_path / "unused.json")
    runner.config["roles"] = {role: {"auth_file": str(auth)} for role in RESPONSE_FIELDS}
    return runner, released, replace


def _auth_events(runner):
    return [
        json.loads(line) for line in (runner.root.parent / "events.jsonl").read_text().splitlines()
    ]


def _replace_after_failure(workspace, replace):
    updated = Event()

    def update():
        until = time.monotonic() + 10
        while not (workspace / "fake.auth_failed").exists():
            if time.monotonic() >= until:
                return
            time.sleep(0.002)
        replace("synthetic-new-access")
        updated.set()

    thread = Thread(target=update)
    thread.start()
    return thread, updated


@pytest.mark.parametrize("role", RESPONSE_FIELDS)
def test_auth_failure_reloads_host_file_and_relaunches_same_native_session(
    codex_setup, tmp_path, monkeypatch, role
):
    runner, released, replace = codex_setup
    handles = _capture_handles(monkeypatch)
    work = tmp_path / "shared" / role
    scratch = runner.root / f"{role}-reviewer/pi-home" if role == "experiment_reviewer" else work
    thread, updated = _replace_after_failure(scratch, replace)
    try:
        result = act(runner, work, role, auth_failure="once", number=7)
    finally:
        thread.join(timeout=11)
    assert updated.is_set()
    assert result["account_id"] == "synthetic-account" and result["refresh_hidden"]
    assert result["session_prompts"] == 2 and runner.model_calls == 2
    prompts = [
        json.loads(line) for line in (scratch / "fake.prompts.jsonl").read_text().splitlines()
    ]
    assert len(prompts) == len(handles) == 2
    assert handles[0].process.pid != handles[1].process.pid
    assert prompts[1]["message"] == AUTH_RESTART_NOTE + prompts[0]["message"]
    assert handles[0].closure is not None and handles[0].process.poll() is not None
    events = _auth_events(runner)
    refresh = [event for event in events if event["type"] == "provider_auth_refresh"]
    assert len(refresh) == 1 and refresh[0]["result"] == "restarted"
    assert refresh[0]["role"] == role and refresh[0]["experiment"] == 7
    assert refresh[0]["instance_id"] != refresh[0]["new_instance_id"]
    assert not [event for event in events if event["type"] == "format_correction"]
    assert "synthetic-old-access" not in json.dumps(events)
    assert "synthetic-new-access" not in json.dumps(events)
    assert "synthetic-host-refresh" not in json.dumps(events)
    runner.close()
    assert len(released) == 2 and not runner._sessions
    assert all(handle.closure is not None for handle in handles)
    assert not json.loads(next(runner.root.glob("*/pi-home/auth.json")).read_text())


@pytest.mark.parametrize("bad_at,auth_at", [(2, 1)])
def test_auth_failure_does_not_spend_format_correction(codex_setup, tmp_path, bad_at, auth_at):
    runner, _, replace = codex_setup
    work = tmp_path / "shared/work"
    thread, updated = _replace_after_failure(work, replace)
    try:
        result = act(runner, work, auth_failure="once", auth_failure_at=auth_at, bad_at=bad_at)
    finally:
        thread.join(timeout=11)
    assert updated.is_set() and result["summary"] == "done"
    assert result["session_prompts"] == 2 and runner.model_calls == 3
    events = _auth_events(runner)
    assert sum(event["type"] == "format_correction" for event in events) == 1
    assert sum(event["type"] == "provider_auth_refresh" for event in events) == 1
    prompts = [json.loads(line) for line in (work / "fake.prompts.jsonl").read_text().splitlines()]
    # The credential restart resends the message it interrupted, with the restart note.
    assert prompts[auth_at]["message"] == AUTH_RESTART_NOTE + prompts[auth_at - 1]["message"]


@pytest.mark.parametrize(
    "fallback,failures,expected_switches,expected_wait",
    [(True, 1, 1, False), (True, 2, 2, True), (False, 1, 0, True)],
    ids=["switch-same-session", "all-exhausted-wait-resume", "no-fallback-wait-resume"],
)
def test_quota_recovery(
    codex_setup, tmp_path, monkeypatch, fallback, failures, expected_switches, expected_wait
):
    runner, _, _ = codex_setup
    primary = Path(runner.config["roles"]["worker"]["auth_file"])
    alternate = tmp_path / "agent-alternate/auth.json"
    alternate.parent.mkdir()
    shutil.copyfile(primary, alternate)
    alternate.chmod(0o600)
    alternate_entry = json.loads(alternate.read_text())
    alternate_entry["openai-codex"]["access"] = "synthetic-new-access"
    alternate_entry["openai-codex"]["accountId"] = "synthetic-alternate-account"
    alternate.write_text(json.dumps(alternate_entry))
    monkeypatch.setattr(codex, "QUOTA_RETRY_SECONDS", 2)
    if fallback:
        runner.config["auth_fallbacks"] = [str(alternate)]
    handles = _capture_handles(monkeypatch)
    work = tmp_path / "shared/work"
    result = act(runner, work, quota_failures=failures, number=7)
    assert result["summary"] == "done" and result["refresh_hidden"]
    assert result["account_id"] == (
        "synthetic-alternate-account" if fallback and failures == 1 else "synthetic-account"
    )
    assert result["session_prompts"] == failures + 1
    assert len(handles) == failures + 1 and runner.model_calls == failures + 1
    assert len({h.process.pid for h in handles}) == failures + 1
    assert all(h.closure is not None for h in handles)
    events = _auth_events(runner)
    quota = [e for e in events if e["type"] == "provider_quota"]
    assert sum(e["action"] == "switch" for e in quota) == expected_switches
    assert any(e["action"] == "wait" for e in quota) == expected_wait
    assert quota[-1]["action"] == "resume"
    assert all(e["role"] == "worker" and e["experiment"] == 7 for e in quota)
    assert all(e["instance_id"] and e["timestamp"] for e in quota)
    assert not [e for e in events if e["type"] in {"format_correction", "provider_auth_refresh"}]
    stats = runner.provider_quota
    assert stats["switches"] == expected_switches
    assert (stats["waits"] > 0) == expected_wait
    assert (stats["wait_seconds"] > 0) == expected_wait
    prompts = [json.loads(s) for s in (work / "fake.prompts.jsonl").read_text().splitlines()]
    first = prompts[0]["message"]
    assert not first.startswith(QUOTA_RESTART_NOTE)
    # Every quota restart resends the same assignment with the restart note.
    assert all(p["message"] == QUOTA_RESTART_NOTE + first for p in prompts[1:])
    serialized = json.dumps(quota)
    assert str(tmp_path) not in serialized and "synthetic-" not in serialized
    if fallback and failures == 1:
        assert quota[0]["account"] == "agent-alternate"
        for role in RESPONSE_FIELDS:
            assert runner._config(role)["auth_file"] == str(alternate)
        # The next role uses the new account even though its role override names the old one.
        review = act(
            runner, tmp_path / "shared/review", "experiment_reviewer",
            sandbox_credential_probe=True,
        )
        assert review["account_id"] == "synthetic-alternate-account"


@pytest.mark.parametrize("bad_at,quota_at", [(2, 1)])
def test_quota_does_not_spend_format_correction(codex_setup, tmp_path, bad_at, quota_at):
    runner, _, _ = codex_setup
    primary = Path(runner.config["roles"]["worker"]["auth_file"])
    alternate = tmp_path / "agent-alternate/auth.json"
    alternate.parent.mkdir()
    shutil.copyfile(primary, alternate)
    alternate.chmod(0o600)
    runner.config["auth_fallbacks"] = [str(alternate)]
    result = act(
        runner,
        tmp_path / "shared/work",
        quota_failures=1,
        quota_failure_at=quota_at,
        bad_at=bad_at,
    )
    assert result["session_prompts"] == 2
    events = _auth_events(runner)
    assert sum(e["type"] == "format_correction" for e in events) == 1
    assert sum(e["type"] == "provider_quota" and e["action"] == "switch" for e in events) == 1


def test_quota_switch_restarts_idle_planner_in_same_session(codex_setup, tmp_path):
    runner, _, _ = codex_setup
    primary = Path(runner.config["roles"]["worker"]["auth_file"])
    alternate = tmp_path / "agent-alternate/auth.json"
    alternate.parent.mkdir()
    shutil.copyfile(primary, alternate)
    alternate.chmod(0o600)
    runner.config["auth_fallbacks"] = [str(alternate)]
    planner = tmp_path / "shared/planner"
    act(runner, planner, "planner")
    act(runner, tmp_path / "shared/work", quota_failures=1)
    result = act(runner, planner, "planner", sandbox_credential_probe=True)
    assert result["session_prompts"] == 2
    recovery = runner._planner.provider.recovery
    assert isinstance(recovery, codex._CodexAuthRefresh)
    assert recovery.auth_file == str(alternate)


def test_quota_wait_stops_at_time_budget(codex_setup, tmp_path):
    runner, _, _ = codex_setup
    work = tmp_path / "shared/work"
    with pytest.raises(AgentError, match="time budget exhausted while waiting for provider quota"):
        run_role(
            runner,
            "worker",
            request(workspace=work, quota_failures=100),
            experiment=None,
            inputs={},
            materials={},
            workspace=work,
            deadline=time.monotonic() + 1,
        )
    assert runner.provider_quota["waits"] == 1
    assert runner.provider_quota["wait_seconds"] > 0 and not runner._sessions
    assert not [e for e in _auth_events(runner) if e["type"] == "format_correction"]


def test_auth_failure_unchanged_stops_without_correction(codex_setup, tmp_path):
    runner, released, _ = codex_setup
    work = tmp_path / "shared/work"
    with pytest.raises(AgentError, match="log in again or refresh this account on the host"):
        act(runner, work, auth_failure="once")
    assert runner.model_calls == 1 and len(released) == 1 and not runner._sessions
    events = _auth_events(runner)
    assert [e["result"] for e in events if e["type"] == "provider_auth_refresh"] == ["unchanged"]
    assert not [e for e in events if e["type"] == "format_correction"]


def test_auth_failure_after_relaunch_is_not_retried_again(codex_setup, tmp_path):
    runner, released, replace = codex_setup
    work = tmp_path / "shared/work"
    thread, updated = _replace_after_failure(work, replace)
    try:
        with pytest.raises(AgentError, match="log in again or refresh this account on the host"):
            act(runner, work, auth_failure="always")
    finally:
        thread.join(timeout=11)
    assert updated.is_set() and runner.model_calls == 2 and len(released) == 2
    events = _auth_events(runner)
    assert [e["result"] for e in events if e["type"] == "provider_auth_refresh"] == [
        "restarted",
        "retry_exhausted",
    ]
    assert not [e for e in events if e["type"] in {"format_correction", "provider_retry"}]
    assert not runner._sessions


def test_review_stage_is_explicit_in_the_model_message(setup, tmp_path):
    make, _ = setup
    runner = make()
    workspace = tmp_path / "shared" / "review"
    candidate = tmp_path / "shared/worker_reviewer1/output"
    candidate.mkdir(parents=True)
    web = tmp_path / "web-search.json"
    web.write_text("{}")
    runner.config["roles"] = {"experiment_reviewer": {"web_search_config": str(web)}}
    result = act(
        runner,
        workspace,
        role="experiment_reviewer",
        scope="result",
        current_candidate="/work/worker_reviewer1/output",
        shared_probe={
            "read": ["/pi/web-search.json"],
            "write": ["/pi/web-search.json"],
            "hidden": [],
        },
    )
    reads = result["shared_reads"]
    assert json.loads(reads["/pi/web-search.json"])
    assert result["shared_writes"]["/pi/web-search.json"] == "EROFS"
    assert not (workspace / "home").exists()
    prompts = runner.root / "review-reviewer/pi-home/fake.prompts.jsonl"
    message = json.loads(prompts.read_text().splitlines()[0])["message"]
    assert result["verdict"] == "approve"
    assert "Candidate: /work/worker_reviewer1/output" in message
    saved_request = next(runner.root.glob("*-reviewer/host/request.jsonl"))
    assert (
        json.loads(saved_request.read_text())["current_candidate"]
        == "/work/worker_reviewer1/output"
    )
    assert "/materials/candidate" not in message
    assert "/materials/original" not in message
    assert "/materials/best" not in message
    assert not (runner.root / "review-reviewer/pi-home/review.json").exists()
    assert "DESIGN REVIEW" not in message


def test_each_role_reopens_with_its_own_web_config(setup, tmp_path):
    make, released = setup
    runner = make()
    shared = tmp_path / "shared"
    workspaces = {
        "planner": shared / "planner",
        "worker": shared / "worker_reviewer1",
        "experiment_reviewer": shared / "worker_reviewer1",
        "finish_reviewer": shared / "finish_reviewer",
    }
    runner.config["roles"] = {}
    for role in workspaces:
        web = tmp_path / f"{role}-web.json"
        runner.config["roles"][role] = {"web_search_config": str(web)}

    for attempt in range(2):
        for role, workspace in workspaces.items():
            path = Path(runner.config["roles"][role]["web_search_config"])
            user_agent = f"{role} attempt {attempt}"
            path.write_text(json.dumps({"searxng": {"headers": {"User-Agent": user_agent}}}))
            reads = act(
                runner,
                workspace,
                role,
                shared_probe={
                    "read": ["/pi/web-search.json"],
                    "write": [],
                    "hidden": [],
                },
            )["shared_reads"]
            web = json.loads(reads["/pi/web-search.json"])
            assert web["searxng"]["headers"] == {"User-Agent": user_agent}
        runner.begin_worker_batch(1)  # Force the next planner turn to reopen Pi too.
    assert len(released) == 2 * len(workspaces)


@pytest.mark.parametrize("fake", ["planner_stop_only_once", "planner_empty_once"])
def test_incomplete_planner_batch_gets_one_same_session_correction(setup, tmp_path, fake):
    make, _ = setup
    runner = make()
    result = act(runner, tmp_path / "shared" / "planner", role="planner", fake=fake)
    assert result["prompts"] == 1 and len(result["experiments"]) == 1
    assert runner.model_calls == 2
    rejected, accepted = tool_replies(tmp_path / "shared/planner")
    assert rejected["error"] and not rejected["saved"]
    assert accepted["result"] == {"accepted": True}


@pytest.mark.parametrize("invalid_selection", [None, True, "1", 1.5])
def test_planner_stop_requires_an_integer_selection(setup, tmp_path, invalid_selection):
    make, _ = setup
    runner = make()
    workspace = tmp_path / "shared/planner"
    result = act(
        runner,
        workspace,
        "planner",
        fake="planner_selection_once",
        invalid_selection=invalid_selection,
        response={"stop": True, "experiments": [], "selection": 1},
    )
    assert result["stop"] is True and type(result["selection"]) is int
    assert result["selection"] == 1 and result["prompts"] == 1
    assert runner.model_calls == 2
    rejected = tool_replies(workspace)[0]
    assert "must select an experiment" in rejected["error"]
    assert rejected["response"]["selection"] == invalid_selection


@pytest.mark.parametrize(
    ("role", "field", "invalid"),
    [
        ("planner", "experiments", ""),
        ("worker", "summary", []),
        ("experiment_reviewer", "verdict", []),
        ("experiment_reviewer", "verdict", "accept"),
        ("experiment_reviewer", "feedback", False),
        ("finish_reviewer", "verdict", []),
        ("finish_reviewer", "feedback", {}),
    ],
)
def test_invalid_response_field_gets_one_same_session_correction(
    setup, tmp_path, role, field, invalid
):
    make, _ = setup
    runner = make()
    workspace = tmp_path / "shared" / role
    extra: dict = (
        {"response": {"stop": True, "experiments": [], "selection": 0}}
        if role == "planner"
        else {}
    )
    result = act(
        runner,
        workspace,
        role,
        fake="invalid_field_once",
        invalid_fields={field: invalid},
        **extra,
    )
    assert result[field] != invalid
    assert result["prompts"] == 1 and runner.model_calls == 2


@pytest.mark.parametrize("case", ["final", "deferred", "no-result"])
def test_planner_selection_of_unaccepted_experiment_gets_one_correction(setup, tmp_path, case):
    make, _ = setup
    runner = make()
    workspace = tmp_path / "shared/planner"
    result = act(
        runner,
        workspace,
        "planner",
        fake="planner_selection_once",
        invalid_selection=2 if case == "no-result" else 1,
        history=[{"number": 1, "status": "not_accepted"}],
        running_experiments=[{"number": 2, "kind": "candidate"}] if case != "final" else [],
        baseline={"number": 0, "status": "accepted"},
        response={"stop": True, "experiments": [], "selection": 0},
    )
    assert result["selection"] == 0 and result["prompts"] == 1
    expected = "Experiment 2 has no result yet" if case == "no-result" else (
        "Selection 1 is not deliverable"
    )
    assert expected in tool_replies(workspace)[0]["error"]


@pytest.mark.parametrize("initial", ["missing", None, True, -1, "0", 0.5, [], {}, 2, 3])
def test_parent_gets_one_same_session_format_correction(setup, tmp_path, initial):
    make, _ = setup
    runner = make()
    workspace = tmp_path / "shared/planner"
    result = act(
        runner,
        workspace,
        "planner",
        fake="planner_parent_once",
        initial_parent=initial,
        history=[{"number": 1, "status": "scored"}],
        response={
            "stop": False,
            "experiments": [{"instruction": "Extend", "kind": "candidate", "parent": 1}],
        },
    )
    assert result["experiments"] == [{"instruction": "Extend", "kind": "candidate", "parent": 1}]
    assert result["prompts"] == 1 and runner.model_calls == 2
    rejected = tool_replies(workspace)[0]
    assert "parent must be an integer" in rejected["error"]
    before = rejected["response"]["experiments"][0]
    assert before["instruction"] == "Extend"
    if initial == "missing":
        assert "parent" not in before
    else:
        assert before["parent"] == initial
    assert result["session_prompts"] == 1


def test_invalid_parent_stops_after_one_correction(setup, tmp_path):
    make, _ = setup
    runner = make()
    with pytest.raises(AgentError, match="No accepted response"):
        act(
            runner,
            tmp_path / "shared/planner",
            "planner",
            response={
                "stop": False,
                "experiments": [{"instruction": "Sum", "kind": "candidate", "parent": 1}],
            },
        )
    assert runner.model_calls == 4


def test_missing_structured_goal_gets_one_same_session_correction(setup, tmp_path):
    make, _ = setup
    runner = make()
    result = act(
        runner, tmp_path / "shared" / "finish", role="finish_reviewer", fake="finish_goal_once"
    )
    assert result["prompts"] == 1 and result["goal_met"] is False
    assert result["verdict"] == "approve" and result["feedback"] == "done"
    assert runner.model_calls == 2
    rejected = tool_replies(tmp_path / "shared/finish")[0]
    assert "missing required fields: goal_met" in rejected["error"]
    assert rejected["response"] == {"verdict": "approve", "feedback": "done"}


@pytest.mark.parametrize("initial", ["missing", "unknown", None, [], {}, 1])
def test_implementation_gets_one_same_session_format_correction(setup, tmp_path, initial):
    make, _ = setup
    runner = make()
    workspace = tmp_path / "shared/review"
    result = act(
        runner,
        workspace,
        role="experiment_reviewer",
        fake="implementation_once",
        initial_implementation=initial,
    )
    assert result["implementation"] == "as_planned"
    assert result["prompts"] == 1 and runner.model_calls == 2
    rejected = tool_replies(runner.root / "review-reviewer/pi-home")[0]
    correction, before = rejected["error"], rejected["response"]
    assert before["verdict"] == "approve" and before["feedback"] == "fine"
    if initial == "missing":
        assert "missing required fields: implementation" in correction
        assert "implementation" not in before
    else:
        assert (
            "implementation must be one of: as_planned, deviated, incomplete, error" in correction
        )
        assert before["implementation"] == initial
    events = [
        json.loads(line) for line in (runner.root.parent / "events.jsonl").read_text().splitlines()
    ]
    assert sum(event["type"] == "format_correction" for event in events) == 1
    assert len(list(runner.root.glob("*-reviewer"))) == 1


def test_invalid_implementation_stops_after_one_correction(setup, tmp_path):
    make, _ = setup
    runner = make()
    with pytest.raises(AgentError, match="No accepted response"):
        act(
            runner,
            tmp_path / "shared/review",
            role="experiment_reviewer",
            response={"verdict": "approve", "feedback": "fine", "implementation": "unknown"},
        )
    assert runner.model_calls == 4


def test_missing_worker_output_is_corrected_before_closing_the_session(setup, tmp_path):
    make, _ = setup
    runner = make()
    workspace = tmp_path / "shared" / "worker"
    result = act(runner, workspace, fake="worker_output_once", task={"outputs": ["predict.py"]})
    assert result["prompts"] == 1 and runner.model_calls == 2
    assert (workspace / "output/predict.py").is_file()
    rejected = tool_replies(workspace)[0]
    assert "Missing output file: predict.py" in rejected["error"] and not rejected["saved"]
    assert rejected["response"]["summary"] == "done"


def test_rejected_response_is_fixed_without_a_new_host_prompt(setup, tmp_path):
    make, released = setup
    runner = make()
    workspace = tmp_path / "shared/work"
    result = act(runner, workspace, fake="bad_once")
    assert result["prompts"] == 1 and runner.model_calls == 2 and len(released) == 1
    rejected, accepted = tool_replies(workspace)
    assert rejected["response"] == [] and not rejected["saved"]
    assert "Response must be a JSON object" in rejected["error"]
    assert accepted["result"] == {"accepted": True} and accepted["saved"]


@pytest.mark.parametrize("fake", ["missing", "bad"])
def test_stale_response_is_never_accepted_and_correction_is_bounded(setup, tmp_path, fake):
    make, _ = setup
    runner = make()
    work = tmp_path / "shared" / "work"
    act(runner, work, response={"summary": "stale"})
    assert json.loads((work / "worker-response.json").read_text())["summary"] == "stale"
    with pytest.raises(AgentError, match="No accepted response"):
        act(runner, work, fake=fake)
    assert runner.model_calls == (3 if fake == "missing" else 5)
    assert len(prompt_rows(work)) == 3 and prompt_rows(work)[1]["response_before"] is None
    assert not (work / "worker-response.json").exists()
    assert not runner._sessions


@pytest.mark.parametrize("recovers", [True, False], ids=["accepted", "still-missing"])
def test_text_only_planner_answer_gets_one_follow_up_in_same_session(setup, tmp_path, recovers):
    make, released = setup
    runner = make()
    workspace = tmp_path / "shared/planner"
    request = {
        "mode": "answer_question",
        "experiment": 1,
        "question": "Which input?",
        "response": {"answer": "Use the public input."},
        "fake": "missing_once" if recovers else "missing",
    }
    with runner.assumption():
        if recovers:
            result = act(runner, workspace, "planner", **request)
            assert result["answer"] == "Use the public input."
            assert result["session_prompts"] == 2
            assert tool_replies(workspace)[0]["result"] == {"accepted": True}
        else:
            with pytest.raises(AgentError, match="No accepted response"):
                act(runner, workspace, "planner", **request)
            assert not (workspace / "response.json").exists()
    first, reminder = prompt_rows(workspace)
    assert "Which input?" in first["message"]
    assert reminder["message"] == (
        "Your turn ended without an accepted response. Submit it with the respond tool."
    )
    assert len(request_records(runner.root / "planner/host/request.jsonl")) == 1
    assert runner.model_calls == 2 and len(released) == 1


@pytest.mark.parametrize("pending", ["running_experiments", "queued_experiments", None])
def test_text_only_planning_turn_waits_only_with_pending_work(setup, tmp_path, pending):
    make, _ = setup
    runner = make()
    workspace = tmp_path / "shared/planner"
    study = [{"number": 1, "kind": "study"}]
    result = act(
        runner,
        workspace,
        "planner",
        fake="missing_once",
        response={
            "stop": False,
            "experiments": [
                {"instruction": "Try another method", "kind": "candidate", "parent": 0}
            ],
        },
        running_experiments=study if pending == "running_experiments" else [],
        queued_experiments=study if pending == "queued_experiments" else [],
    )
    if pending:
        assert result == {
            "stop": False,
            "experiments": [],
            "wait_text": "Here is my answer in plain text.",
        }
        assert len(prompt_rows(workspace)) == runner.model_calls == 1
        assert not (workspace / "response.json").exists()
    else:
        assert len(prompt_rows(workspace)) == runner.model_calls == 2
        assert "respond tool" in prompt_rows(workspace)[1]["message"]
        assert result["experiments"]


def test_waits_for_settled_not_agent_end(setup, tmp_path):
    make, _ = setup
    runner = make()
    result = act(runner, tmp_path / "shared" / "work", settle_delay=50)
    assert result["summary"] == "done"
    assert (tmp_path / "shared/work/fake.settled").exists()


def test_planner_reuses_session_and_budget_is_run_wide(setup, tmp_path):
    make, released = setup
    runner = make(budget=4)
    work = tmp_path / "shared" / "planner"
    first = act(runner, work, "planner", experiment_limit=10, remaining_candidates=10)
    handle = runner._planner.handle
    second = act(
        runner,
        work,
        "planner",
        experiment_limit=10,
        remaining_candidates=8,
        completed_experiments=[
            {"number": 1, "evaluation_path": "/materials/evaluations/001-worker.json"},
            {"number": 2, "evaluation_path": "/materials/evaluations/002-worker.json"},
        ],
    )
    first_request, second_request = [row["message"] for row in prompt_rows(work)]
    assert "Experiments left: 10." in first_request
    assert "Experiments left: 8." in second_request
    assert "Evaluation file: /materials/evaluations/001-worker.json" in second_request
    assert "Evaluation file: /materials/evaluations/002-worker.json" in second_request
    assert first["pid"] == second["pid"] and second["prompts"] == 2
    assert runner._planner.handle is handle and not released
    assert runner.model_calls == 2
    act(runner, tmp_path / "shared" / "worker", attempts=2)
    assert runner.model_calls == 4
    with pytest.raises(AgentError, match="budget"):
        act(runner, work, "planner")
    runner.close()
    runner.close()
    assert handle.closure is not None and handle.process.poll() is not None
    assert len(released) == 2


def test_planner_jsonl_keeps_questions_and_only_new_scientific_content(setup, tmp_path):
    make, _ = setup
    runner = make()
    workspace = tmp_path / "shared/planner"
    history = [{"number": 1, "status": "accepted", "summary": "old result" * 1000}]
    baseline = {"number": 0, "status": "accepted", "attempt": 0, "evaluation_stale": False}
    act(
        runner,
        workspace,
        "planner",
        task={"instructions": "Sum"},
        baseline=baseline,
        history=[],
        remaining_candidates=3,
        experiment_limit=3,
    )
    runner.begin_worker_batch(1)
    answer = act(
        runner,
        workspace,
        "planner",
        mode="answer_question",
        experiment=1,
        instruction="Compute sum",
        question="Which input?",
        response={"answer": "Use public data"},
    )
    assert answer["answer"] == "Use public data"
    # An identical question is still a new collaboration request, with its own assignment.
    act(
        runner,
        workspace,
        "planner",
        mode="answer_question",
        experiment=1,
        instruction="Compute sum",
        question="Which input?",
        response={"answer": "Use public data"},
    )
    act(
        runner,
        workspace,
        "planner",
        task={"instructions": "Sum"},
        baseline=baseline,
        history=history,
        remaining_candidates=2,
        experiment_limit=3,
        running_experiments=[{"number": 2, "instruction": "Already assigned running work"}],
        queued_experiments=[{"number": 3, "instruction": "Already assigned queued work"}],
        completed_experiments=[
            {
                "number": 1,
                "score": 42,
                "evaluation_path": "/work/worker_reviewer1/evaluation.json",
                "review_path": "/work/worker_reviewer1/review.json",
                "review": {"verdict": "approve", "implementation": "deviated"},
                "implementation": "deviated",
            }
        ],
    )
    rows = request_records(runner.root / "planner/host/request.jsonl")
    assert len(rows) == 4
    assert [row["mode"] for row in rows] == ["plan", "answer_question", "answer_question", "plan"]
    for row in rows[1:3]:
        assert row["experiment"] == 1 and row["question"] == "Which input?"
        assert row["instruction"] == "Compute sum"
    assert rows[-1]["completed_experiments"][0]["score"] == 42
    assert rows[-1]["completed_experiments"][0]["implementation"] == "deviated"
    prompts = (workspace / "fake.prompts.jsonl").read_text().splitlines()
    for line in prompts[1:3]:
        question = json.loads(line)["message"]
        assert "Which input?" in question and "Compute sum" not in question
    inline = json.loads(prompts[-1])["message"]
    assert "Score 42." in inline and "Still running: Experiment 2. Queued: Experiment 3." in inline
    running = rows[-1]["running_experiments"][0]
    assert running["instruction"] == "Already assigned running work"
    assert rows[0]["experiment_limit"] == 3 and rows[0]["remaining_candidates"] == 3
    assert rows[-1]["remaining_candidates"] == 2 and "experiment_limit" not in rows[-1]
    assert "task" not in rows[-1] and "baseline" not in rows[-1]
    serialized = json.dumps(rows)
    assert "old result" not in serialized
    assert all(f'"{key}":' not in serialized for key in HOST_FIELDS)
    assert [p.name for p in runner.root.iterdir()] == ["planner"]


def test_planner_allowance_accounts_for_intervening_worker(setup, tmp_path):
    make, _ = setup
    runner = make(budget=4)
    work = tmp_path / "shared" / "planner"
    act(runner, work, "planner")
    session = runner._planner
    assert (
        json.loads((session.host / "budget.json").read_text())["deadline_ms"] <= time.time() * 1000
    )
    act(runner, tmp_path / "shared" / "worker", attempts=2)
    with pytest.raises(AgentError, match="budget"):
        act(runner, work, "planner", attempts=2)
    assert runner.model_calls == 4
    assert not runner._sessions


def test_provider_attempts_include_failed_retry_and_prevent_overshoot(setup, tmp_path):
    make, _ = setup
    runner = make(budget=2)
    with pytest.raises(AgentError, match="budget"):
        act(runner, tmp_path / "shared" / "worker", attempts=3)
    assert runner.model_calls == 2
    assert not runner._sessions


def test_timeout_closes_sandbox_and_provider(setup, tmp_path):
    make, released = setup
    runner = make()
    started = time.monotonic()
    with pytest.raises(AgentError, match="deadline"):
        run_role(
            runner,
            "worker",
            request(workspace=tmp_path / "shared/work", fake="hang"),
            experiment=None,
            inputs={},
            materials={},
            workspace=tmp_path / "shared" / "work",
            deadline=started + 0.35,
        )
    assert time.monotonic() - started < 3
    assert len(released) == 1 and not runner._sessions


@pytest.mark.parametrize("role", ["experiment_reviewer", "finish_reviewer"])
def test_reviewers_have_separate_closed_sandboxes(setup, tmp_path, role):
    make, released = setup
    runner = make()
    first = act(runner, tmp_path / "shared" / "review-one", role, scope="result")
    second = act(runner, tmp_path / "shared" / "review-two", role, scope="result")
    assert first["prompts"] == second["prompts"] == 1
    if role == "experiment_reviewer":
        assert first["session_prompts"] == second["session_prompts"] == 1
    assert not (tmp_path / "shared" / "review-one/output").exists()
    assert len(released) == 2 and not runner._sessions


@pytest.mark.parametrize("role", ["planner", "worker", "experiment_reviewer"])
def test_shared_work_is_readable_but_only_own_directory_is_writable(setup, tmp_path, role):
    make, _ = setup
    runner = make()
    shared = tmp_path / "shared"
    names = ("planner", "worker_reviewer1", "worker_reviewer2")
    for name in names:
        directory = shared / name
        directory.mkdir(parents=True)
        (directory / "visible.txt").write_text(name)
    own = "planner" if role == "planner" else "worker_reviewer1"
    read = [f"/work/{name}/visible.txt" for name in names]
    write = [*read, *(f"/work/{name}/created.txt" for name in names), "/work/root.txt"]
    hidden = [
        str(tmp_path / "project"),
        str(runner.root),
        "/work/sessions",
        *(
            f"/work/{name}/{relative}"
            for name in names
            for relative in (
                "auth.json",
                "models.json",
                "settings.json",
                "pi-home",
                "home/.pi/agent/auth.json",
                ".review-session",
                ".planner-session",
            )
        ),
    ]
    result = act(
        runner,
        shared / own,
        role,
        scope="result",
        shared_probe={"read": read, "write": write, "hidden": hidden},
    )
    assert result["shared_reads"] == {f"/work/{name}/visible.txt": name for name in names}
    writable = role != "experiment_reviewer"
    for target, outcome in result["shared_writes"].items():
        if writable and target.startswith(f"/work/{own}/"):
            assert outcome is True, (target, outcome)
        else:
            assert outcome in {"EROFS", "EACCES", "EPERM"}, (target, outcome)
    assert all(result["hidden_paths"].values())
    assert result["private_auth_verified"]
    assert result["cwd"] == f"/work/{own}"
    saved = next(runner.root.glob("*/host/paths.json"))
    mounts = {mount["target"]: mount for mount in json.loads(saved.read_text())["paths"]}
    assert mounts["/work"] == {
        "kind": "bind",
        "source": str(shared),
        "target": "/work",
        "mode": "ro",
    }
    assert mounts[f"/work/{own}"] == {
        "kind": "bind",
        "source": str(shared / own),
        "target": f"/work/{own}",
        "mode": "rw" if writable else "ro",
    }
    assert mounts["/pi/auth.json"]["mode"] == "ro"
    for name in names:
        if not writable or name != own:
            assert (shared / name / "visible.txt").read_text() == name
            assert not (shared / name / "created.txt").exists()
    assert not (shared / "root.txt").exists()
    assert not list(shared.rglob("*.fake.json"))
    assert not list(shared.rglob("auth.json"))


@pytest.mark.parametrize("resume_run", [False, True], ids=["same-run", "continued"])
def test_worker_and_reviewer_share_pair_but_keep_pi_and_sessions_private(
    setup, tmp_path, monkeypatch, resume_run
):
    from test_harness_resume import source_run

    from researchrelay.dashboard.model.facts import session_files
    from researchrelay.harness.resume import load_resume

    make, released = setup
    runner = make()
    handles = _capture_handles(monkeypatch)
    source, task, config, limits = source_run(tmp_path)
    runner.root = source / "agents"
    workspace = source / "work/worker_reviewer1"
    worker = act(runner, workspace, number=1, marker="worker output")
    target = "/work/worker_reviewer1/output/candidate.txt"
    worker_session = "/pi/shared-sessions/worker.jsonl"
    reviewer_session = "/pi/shared-sessions/fake_reviewer.jsonl"
    evidence = {
        "checks/check.txt": "worker check",
        "notes.md": "worker note",
        "evaluation.json": "{}",
    }
    (workspace / "checks").mkdir()
    for path, value in evidence.items():
        (workspace / path).write_text(value)
    readable = {target: "worker output"} | {
        f"/work/{workspace.name}/{path}": value for path, value in evidence.items()
    }
    response_path = f"/work/{workspace.name}/worker-response.json"
    readable[response_path] = (workspace / "worker-response.json").read_text()
    probe = {
        "read": list(readable),
        "write": [*readable, worker_session, "/pi/scratch.txt", "$HOME/home-probe"],
        "hidden": [str(runner.root), "/work/worker_reviewer1/pi-home", worker_session],
    }
    first = act(
        runner,
        workspace,
        "experiment_reviewer",
        scope="result",
        number=1,
        response={
            "verdict": "revise",
            "feedback": "Repair the output",
            "implementation": "incomplete",
        },
        shared_probe=probe,
    )
    assert first["shared_reads"] == readable
    for path in readable:
        assert first["shared_writes"][path] == "EROFS"
    assert first["hidden_paths"][worker_session]
    assert first["shared_writes"][worker_session] == "ENOENT"
    assert first["shared_writes"]["/pi/scratch.txt"] is True
    assert first["shared_writes"]["$HOME/home-probe"] is True
    assert first["verdict"] == "revise"
    assert (workspace / "output/candidate.txt").read_text() == "worker output"
    assert "response_path" not in first
    assert json.loads((workspace / "review.json").read_text()) == first
    if resume_run:
        runner.close()
        for suffix, path in (("worker", worker_session), ("reviewer", reviewer_session)):
            assert [
                p.name
                for p in session_files(
                    SimpleNamespace(role_root=runner.root), f"{workspace.name}-{suffix}"
                )
            ] == [Path(path).name]
        runner = make()
        destination = runner.root.parent
        load_resume(source, task, config, limits).copy_to(destination)
        runner.root = destination / "agents"
        workspace = destination / "work" / workspace.name
    review_path = f"/work/{workspace.name}/review.json"
    repair = act(
        runner,
        workspace,
        number=1,
        marker="repaired output",
        repair=first,
        evaluation_path=f"/work/{workspace.name}/evaluation.json",
        shared_probe={
            "read": [review_path],
            "write": [reviewer_session],
            "hidden": [reviewer_session],
        },
    )
    assert json.loads(repair["shared_reads"][review_path]) == first
    assert repair["session_prompts"] == 2
    assert repair["hidden_paths"][reviewer_session]
    assert repair["shared_writes"][reviewer_session] == "ENOENT"
    second = act(
        runner,
        workspace,
        "experiment_reviewer",
        scope="result",
        number=1,
        incremental=True,
        prior_findings=first,
        shared_probe={**probe, "write": [worker_session]},
    )
    assert second["shared_reads"][target] == "repaired output"
    assert first["private_auth_verified"] and second["private_auth_verified"]
    if not resume_run:
        assert first["instance_id"] != second["instance_id"]
    assert all(first["hidden_paths"].values()) and all(second["hidden_paths"].values())
    assert second["shared_writes"][worker_session] == "ENOENT"
    assert first["prompts"] == second["prompts"] == 1
    assert first["session_prompts"] == 1 and second["session_prompts"] == 2
    assert first["session_directory"] == second["session_directory"] == "/pi/shared-sessions"
    assert first["session_id"] == second["session_id"] == "reviewer"
    assert (workspace / "output/candidate.txt").read_text() == "repaired output"
    assert (
        json.loads((workspace / "worker-response.json").read_text())["summary"] == worker["summary"]
    )
    reviewer = runner.root / f"{workspace.name}-reviewer"
    scratch = reviewer / "pi-home"
    assert not (scratch / "review.json").exists()
    assert json.loads((workspace / "review.json").read_text()) == second
    assert len({handle.process.pid for handle in handles}) == 4
    assert len(released) == 4 and not runner._sessions
    assert all(
        handle.closure is not None and handle.process.poll() is not None for handle in handles
    )
    sessions = runner.root.parent / "sessions" / reviewer.name
    assert (sessions / Path(reviewer_session).name).is_file()
    assert (reviewer / "pi-home/sessions").resolve() == sessions.resolve()
    assert not list(workspace.rglob("*.fake.json"))
    update = prompt_rows(scratch)[-1]
    assert "Re-check the earlier findings" in update["message"]
    assert "Repair the output" not in update["message"]
    assert "/materials/original" not in update["message"]
    assert "/materials/candidate" not in update["message"]


def test_planner_restores_private_session_after_worker_batch(setup, tmp_path):
    make, _ = setup
    runner = make()
    workspace = tmp_path / "shared/planner"
    first = act(runner, workspace, "planner")
    previous = runner._planner.handle
    runner.begin_worker_batch(1)
    assert previous.process.poll() is not None and previous.closure is not None
    act(runner, tmp_path / "shared/worker_reviewer1")
    second = act(runner, workspace, "planner")
    assert first["prompts"] == second["prompts"] == 1
    assert first["session_prompts"] == 1 and second["session_prompts"] == 2
    assert first["session_directory"] == second["session_directory"] == "/pi/shared-sessions"
    assert first["session_id"] == second["session_id"] == "planner"
    assert runner._planner.handle.process.pid != previous.process.pid
    assert not list(workspace.rglob("*.fake.json"))
    assert [p.name for p in runner.root.glob("planner*")] == ["planner"]
    rows = request_records(runner.root / "planner/host/request.jsonl")
    assert len(rows) == 2 and rows[-1] == {"mode": "plan"}
    launches = [
        r
        for r in request_records(runner.root / "planner/logs/trajectory.jsonl")
        if r.get("type") == "role_launch"
    ]
    assert [r["launch"] for r in launches] == [1, 2]
    assert all(r["timestamp"].endswith("+00:00") and r["mode"] == "plan" for r in launches)


def test_startup_failure_does_not_fallback_to_host(setup, tmp_path, monkeypatch):
    make, released = setup
    runner = make()

    def fail(*args, **kwargs):
        raise AgentError("sandbox unavailable")

    monkeypatch.setattr(agents.RuntimeRegistry, "launch", fail)
    with pytest.raises(AgentError, match="sandbox unavailable"):
        act(runner, tmp_path / "shared" / "work")
    assert len(released) == 1 and runner.model_calls == 0
    assert not (tmp_path / "shared" / "work/worker-response.json").exists()


def test_missing_accounting_command_fails_before_any_model_prompt(setup, tmp_path):
    make, released = setup
    runner = make()
    cli = runner.node_modules / "@earendil-works/pi-coding-agent/dist/bundle/cli.js"
    cli.write_text(
        cli.read_text().replace(
            "reply({commands:[{name:'__harness_ready',source:'extension',\n"
            "      sourceInfo:{path:'/opt/harness/harness-bridge/index.ts'}}]});",
            "reply({commands:[]});",
        )
    )
    with pytest.raises(AgentError, match="readiness command is unavailable"):
        act(runner, tmp_path / "shared" / "work")
    assert runner.model_calls == 0 and len(released) == 1
    assert not (tmp_path / "shared" / "work/fake.prompts.jsonl").exists()


def test_role_override_and_snapshot_path_are_explicit(setup, tmp_path):
    make, _ = setup
    runner = make()
    snapshot = tmp_path / "worker-models.json"
    snapshot.write_text(
        json.dumps({"providers": {"openai-codex": {
            "api": "openai-codex-responses",
            "models": [{"id": "explicit-worker", "api": "openai-responses"}],
        }}})
    )
    runner.config["roles"] = {"worker": {"model": "explicit-worker", "snapshot": str(snapshot)}}
    act(runner, tmp_path / "shared" / "worker")
    private = runner.root / "worker-worker"
    role = json.loads((private / "host/role.json").read_text())
    assert role["model"] == "explicit-worker"
    assert role["api"] == "openai-responses"
    assert json.loads((private / "pi-home/models.json").read_text()) == json.loads(
        snapshot.read_text()
    )
    assert runner._config("planner")["model"] == "gpt-6.1-sol"


def test_harness_extension_preentry_budget_with_fake_delegate(tmp_path):
    result = subprocess.run(
        ["node", str(FIXTURES / "accounting.mjs"), str(PROJECT), str(PROJECT / "node_modules")],
        capture_output=True,
        text=True,
        timeout=20,
        env={**os.environ, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"},
    )
    assert result.returncode == 0, result.stdout + result.stderr
    report = json.loads(result.stdout)
    assert report == {"provider_attempts": 3, "failed_attempts": 1, "real_models": 0}


def test_gpu_completion_extension_rearms_and_sends_one_notice():
    result = subprocess.run(
        ["node", str(FIXTURES / "gpu_notices.mjs")], capture_output=True, text=True, timeout=15
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_native_pi_prompt_projection_without_model(tmp_path):
    result = subprocess.run(
        [
            "node",
            str(FIXTURES / "native_prompt.mjs"),
            str(PROJECT),
            str(PROJECT / "node_modules"),
            str(tmp_path / "native"),
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    report = json.loads(result.stdout)
    assert report["model_calls"] == report["network_calls"] == 0
    assert report["tools_preserved"] and report["rules_preserved"]
    assert report["other_sections_preserved"] and report["dynamic_tools_preserved"]
    assert not report["private_payload_in_context"]
    assert report["private_environment_rule_removed"] and report["rules_byte_stable"]
    assert "You can inspect PI_*" not in (tmp_path / "native/rules.txt").read_text()


@pytest.mark.parametrize("rolling", [False, True], ids=["batch", "rolling"])
def test_real_pi_rpc_initializes_private_controls_without_model(setup, tmp_path, rolling):
    make, _ = setup
    runner = make(budget=3)
    runner.node_modules = PROJECT / "node_modules"
    if rolling:
        # Use native Pi and the production extension, with a local synthetic provider stream.
        extension = tmp_path / "project/pi-extensions/harness-bridge/index.ts"
        extension.write_text(
            'import { createAssistantMessageEventStream } from "@earendil-works/pi-ai";\n'
            + extension.read_text().replace(
                "installControl(pi);",
                """installControl(pi, (model) => {
                  const stream = createAssistantMessageEventStream();
                  const message = {
                    role: "assistant", content: [{type: "text", text: "offline"}],
                    api: model.api, provider: model.provider, model: model.id,
                    timestamp: Date.now(), stopReason: "stop",
                    usage: {input: 0, output: 0, cacheRead: 0, cacheWrite: 0, totalTokens: 0,
                      cost: {input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0}},
                  };
                  stream.push({type: "done", reason: "stop", message});
                  stream.end();
                  return stream;
                });""",
            )
        )
        runner.begin_worker_batch(1, rolling=True)
    runner.config["model"] = "native-no-model"
    runner.config["snapshot"] = {
        "providers": {
            "openai-codex": {
                "baseUrl": "https://example.invalid",
                "api": "openai-codex-responses",
                **({"apiKey": "synthetic-placeholder"} if rolling else {}),
                "models": [
                    {
                        "id": "native-no-model",
                        "name": "offline probe",
                        "reasoning": False,
                        "input": ["text"],
                        "contextWindow": 10000,
                        "maxTokens": 1000,
                    }
                ],
            }
        }
    }
    workspace = tmp_path / "shared/work"
    workspace.mkdir(parents=True)
    reservation = runner._claim("worker", runner.deadline)
    session = None
    try:
        session = runner._launch(
            "worker", workspace, (), (), runner.deadline, reservation,
            mode="worker", experiment=None,
        )
        runner._budget(session, runner.deadline)
        runner._control(
            session,
            {
                "config": json.loads((session.host / "role.json").read_text()),
                "budget": json.loads((session.host / "budget.json").read_text()),
            },
            runner.deadline,
        )
        assert session.ready
        runner._budget(session, time.monotonic(), idle=True)
        assert runner.model_calls == 0
        assert not session.exhausted
        assert not (workspace / "worker-response.json").exists()
        if rolling:
            runner._budget(session, runner.deadline)
            prompt = {"type": "prompt", "message": "Synthetic attempt"}
            runner._command(session, prompt, runner.deadline, settle=True)
            assert runner.model_calls == 1 and not session.exhausted
            with pytest.raises(AgentError, match="budget"):
                runner._command(session, prompt, runner.deadline, settle=True)
            assert runner.model_calls == 1
    finally:
        if session is not None:
            runner._shutdown(session)
        runner._release(reservation)


def test_relocated_boot_and_forwarder_with_model_socket(setup, tmp_path, monkeypatch):
    import socket

    make, _ = setup
    runner = make()
    model_socket = tmp_path / "model.sock"

    @contextmanager
    def provider(run, config, **kwargs):
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as server:
            server.bind(str(model_socket))
            server.listen(1)
            yield ProviderResources(model_socket=model_socket)

    monkeypatch.setattr(agents, "provider_runtime", provider)
    assert act(runner, tmp_path / "shared/work")["summary"] == "done"
    snapshot = json.loads(next(runner.root.glob("*-worker/host/paths.json")).read_text())
    targets = {p["target"] for p in snapshot["paths"]}
    assert "/opt/harness/netfwd.py" in targets
    assert not any(p.startswith("/materials/host") for p in targets)
    assert runner.model_calls == 1  # fake provider event, no model IO


@pytest.mark.parametrize("api", [codex, deepseek, claude, glm], ids=lambda api: api.NAME)
def test_role_sandbox_only_sees_model_placeholder(setup, tmp_path, monkeypatch, api):
    make, _ = setup
    runner = make()
    real = "synthetic-role-only-secret"
    refresh = "synthetic-role-only-refresh"
    host_file = tmp_path / "host-credentials"
    provider, model = api.NAME, api.MODEL
    upstream = f"https://{codex.UPSTREAM_HOST}{codex.BASE_PATH}" if api is codex else api.URL
    runner.config.update(
        provider=provider,
        model=model,
        snapshot={
            "providers": {
                provider: {
                    "baseUrl": upstream,
                    "models": [{"id": model, "baseUrl": upstream}],
                }
            }
        },
    )
    checked_env = {"OPENAI_API_KEY"}
    if provider == codex.NAME:
        write_json(
            host_file,
            {
                provider: {
                    "type": "oauth",
                    "access": real,
                    "refresh": refresh,
                    "accountId": "fake-account",
                    "expires": (time.time() + 86400) * 1000,
                }
            },
        )
        runner.config["auth_file"] = str(host_file)
        monkeypatch.setenv("OPENAI_API_KEY", real)
    else:
        host_file.write_text(real)
        host_file.chmod(0o600)
        key_file_env = glm.TOKEN_FILE_ENV if api is glm else api.KEY_FILE_ENV
        key_env = "RELAY_GLM_TOKEN" if api is glm else api.KEY_ENV
        key_envs = {key_env}
        if api is not glm:
            key_envs.add("ANTHROPIC_API_KEY" if api is claude else "DEEPSEEK_API_KEY")
        checked_env = key_envs | {key_file_env}
        monkeypatch.setenv(key_file_env, str(host_file))
        for env in key_envs:
            monkeypatch.setenv(env, real)

    result = act(runner, tmp_path / "shared/work", sandbox_credential_probe=str(host_file))
    visible = result["sandbox_credentials"]
    assert not visible["host_file_visible"] and not visible["env_has_test_secret"]
    serialized = json.dumps(visible)
    assert real not in serialized and refresh not in serialized
    saved = visible["models"]["providers"][provider]
    base_url = f"http://127.0.0.1:{agents.MODEL_PORT}"
    if provider == codex.NAME:
        base_url += codex.RESPONSES_PATH
        auth = visible["auth"][provider]
        assert auth["access"].endswith(".placeholder") and not auth["refresh"]
        assert result["account_id"] == "fake-account"
    else:
        assert saved["apiKey"] == api.PLACEHOLDER_KEY and not visible["auth"]
        if api is glm:
            base_url += "/v1"
            events = runner.root.parent / "events.jsonl"
            assert real.encode() not in events.read_bytes()
            for path in runner.root.rglob("*"):
                if path.is_file():
                    assert real.encode() not in path.read_bytes(), path
    assert saved["baseUrl"] == saved["models"][0]["baseUrl"] == base_url
    assert not checked_env.intersection(visible["env"])
    paths = json.loads(next(runner.root.glob("*-worker/host/paths.json")).read_text())["paths"]
    assert "/run/relay-model.sock" in {entry["target"] for entry in paths}


def test_mixed_provider_roles_use_their_own_relays(setup, tmp_path, monkeypatch):
    make, _ = setup
    runner = make(budget=4)
    opus = "claude-opus-5-5"
    for api in (claude, deepseek):
        key_file = tmp_path / f"{api.NAME}-key"
        key_file.write_text(f"synthetic-{api.NAME}-key\n")
        key_file.chmod(0o600)
        monkeypatch.setenv(api.KEY_FILE_ENV, str(key_file))
    ledger = tmp_path / "mixed-spend.jsonl"
    monkeypatch.setenv(claude.LIMIT_ENV, "1")
    monkeypatch.setenv(claude.FILE_ENV, str(ledger))
    planner_snapshot, default_snapshot = tmp_path / "planner.json", tmp_path / "default.json"
    claude.snapshot(claude.CATALOG, planner_snapshot, opus)
    # Use only bundled DeepSeek model metadata; production evidence scans are not needed here.
    entry = json.loads(deepseek.CATALOG.read_text())[deepseek.API][f"chat:{deepseek.MODEL}"]
    write_json(
        default_snapshot,
        {
            "providers": {
                deepseek.NAME: {
                    "baseUrl": deepseek.URL,
                    "api": deepseek.API,
                    "models": [entry],
                }
            }
        },
    )
    runner.config.update(
        provider=deepseek.NAME,
        model=deepseek.MODEL,
        snapshot=str(default_snapshot),
        network_allowlist=[],
        roles={
            "planner": {
                "provider": claude.NAME,
                "model": opus,
                "snapshot": str(planner_snapshot),
            }
        },
    )
    received = []
    payload = b'{"usage":{"input_tokens":10,"output_tokens":2}}'

    class Upstream(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            received.append(
                (
                    self.path,
                    body["model"],
                    self.headers["x-api-key"],
                    self.headers["authorization"],
                )
            )
            self.send_response_only(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    with ThreadingHTTPServer(("127.0.0.1", 0), Upstream) as upstream:
        worker = Thread(target=upstream.serve_forever)
        worker.start()
        try:

            def connect(relay):
                assert relay.host in {claude.UPSTREAM_HOST, deepseek.UPSTREAM_HOST}
                return http.client.HTTPConnection("127.0.0.1", upstream.server_port, timeout=5)

            monkeypatch.setattr(ModelRelay, "connect", connect)
            for role in ("planner", "worker", "experiment_reviewer", "finish_reviewer"):
                target = claude.MESSAGES_PATH if role == "planner" else deepseek.COMPLETIONS_PATH
                act(
                    runner, tmp_path / "shared" / role, role, model_relay_probe=target,
                    usage_on_entry=True, synthetic_usage={"cost": {"total": 0.0123}},
                )
        finally:
            upstream.shutdown()
            worker.join()

    assert runner.model_calls == 4
    assert received == [
        (claude.MESSAGES_PATH, opus, "synthetic-anthropic-key", None),
        *[(deepseek.COMPLETIONS_PATH, deepseek.MODEL, None, "Bearer synthetic-deepseek-key")] * 3,
    ]
    (spend,) = request_records(ledger)
    assert spend["model"] == opus and spend["usd"] == 0.0123


@pytest.mark.parametrize(
    ("model", "thinking", "effort", "fallback_model"),
    [
        (claude.MODEL, "off", None, None),
        ("claude-fable-5-1", "minimal", "low", None),
        ("claude-fable-5-2", "minimal", "low", "claude-opus-5"),
    ]
    + [
        (model, level, level, None)
        for model in (claude.MODEL, "claude-opus-5-5", "claude-fable-5-1")
        for level in ("low", "medium", "high", "xhigh", "max")
    ],
)
def test_anthropic_planner_streams_through_relay_and_records_usage(
    tmp_path, monkeypatch, model, thinking, effort, fallback_model
):
    key_file = tmp_path / "anthropic-key"
    key = "synthetic-anthropic-role-key"
    key_file.write_text(key + "\n")
    key_file.chmod(0o600)
    monkeypatch.setenv(claude.KEY_FILE_ENV, str(key_file))
    ledger = tmp_path / "spend.jsonl"
    monkeypatch.setenv(claude.LIMIT_ENV, "100")
    monkeypatch.setenv(claude.FILE_ENV, str(ledger))
    snapshot = tmp_path / "claude.json"
    claude.snapshot(claude.CATALOG, snapshot, model)
    (descriptor,) = json.loads(snapshot.read_text())["providers"][claude.NAME]["models"]
    received = []
    frames = [
        (
            "message_start",
            {
                "message": {
                    "id": "msg_test",
                    "role": "assistant",
                    "model": fallback_model or model,
                    "content": [],
                    "usage": {"input_tokens": 10, "output_tokens": 0},
                }
            },
        ),
        ("content_block_start", {"index": 0, "content_block": {"type": "text", "text": "OK"}}),
        ("content_block_stop", {"index": 0}),
        ("message_delta", {"delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 2}}),
        ("message_stop", {}),
    ]
    payload = "".join(
        f"event: {kind}\ndata: {json.dumps({'type': kind, **data})}\n\n" for kind, data in frames
    ).encode()

    class Upstream(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            received.append((self.path, dict(self.headers.items()), body))
            self.send_response_only(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    with ThreadingHTTPServer(("127.0.0.1", 0), Upstream) as upstream:
        worker = Thread(target=upstream.serve_forever)
        worker.start()
        try:

            def connect(relay):
                assert relay.host == claude.UPSTREAM_HOST
                return http.client.HTTPConnection("127.0.0.1", upstream.server_port, timeout=5)

            monkeypatch.setattr(ModelRelay, "connect", connect)
            deadline = time.monotonic() + 30
            runner = PiAgents(
                tmp_path / "run/agents",
                config={
                    "provider": claude.NAME,
                    "model": model,
                    "thinking": thinking,
                    "snapshot": str(snapshot),
                    "default_tools": [],
                    "network_allowlist": [],
                    "memory_guard": False,
                },
                runtime_env=Path(sys.prefix),
                node_modules=PROJECT / "node_modules",
                cpus=1,
                deadline=deadline,
                max_model_calls=1,
            )
            workspace = tmp_path / "run/work/planner"
            workspace.mkdir(parents=True)
            reservation = runner._claim("planner", deadline)
            try:
                session = runner._launch(
                    "planner",
                    workspace,
                    (),
                    (str(workspace), ()),
                    deadline,
                    reservation,
                    mode="plan",
                    experiment=None,
                )
                runner._prepare_session(session, deadline)
                runner._command(
                    session,
                    {"type": "prompt", "message": "Reply exactly OK, with no tools."},
                    deadline,
                    settle=True,
                )
            finally:
                runner._release(reservation)
                runner.close()
        finally:
            upstream.shutdown()
            worker.join()

    assert runner.model_calls == 1
    ((target, raw_headers, body),) = received
    headers = {name.lower(): value for name, value in raw_headers.items()}
    assert target == "/v1/messages?beta=true"
    assert headers["x-api-key"] == key and "authorization" not in headers
    assert headers["anthropic-version"] == "2023-06-01" and headers["anthropic-beta"]
    assert body["model"] == model and body["stream"] is True
    if effort is None:
        assert body["thinking"]["type"] == "disabled"
        assert all("output_config" not in message for message in body["messages"])
    else:
        assert body["thinking"]["type"] == "adaptive"
        assert body["messages"][-1]["output_config"]["effort"] == effort
    if fallback_model:
        assert body["fallbacks"] == [{"model": fallback_model}]
        assert "server-side-fallback-2026-07-01" in headers["anthropic-beta"]
    logs = runner.root / "planner/logs"
    (relay,) = request_records(logs / "network.jsonl")
    assert relay["transport"] == "model_relay" and relay["http_status"] == 200
    messages = [
        event["message"]
        for event in request_records(logs / "trajectory.jsonl")
        if event["type"] == "message_end" and event["message"]["role"] == "assistant"
    ]
    assert messages[-1]["content"] == [{"type": "text", "text": "OK"}]
    (call,) = [
        event
        for event in request_records(runner.root.parent / "events.jsonl")
        if event["type"] == "model_request" and event["data"]["phase"] == "end"
    ]
    assert (call["provider"], call["model"]) == (claude.NAME, model)
    assert call["usage"]["totalTokens"] == 12
    cost = descriptor["cost"]
    (spend,) = request_records(ledger)
    if fallback_model:
        (fallback,) = descriptor["compat"]["allowedFallbackModels"]
        assert messages[-1]["responseModel"] == fallback["model"] == fallback_model
        assert call["data"]["response_model"] == fallback_model
        cost = fallback["cost"]
    assert call["prices"] == cost
    assert call["cost"]["total"] == pytest.approx((10 * cost["input"] + 2 * cost["output"]) / 1e6)
    assert spend == {"utc": spend["utc"], "model": model, "usd": call["cost"]["total"]}
    assert all(key not in path.read_text() for path in logs.iterdir() if path.is_file())


def _cpu_set(value):
    result = set()
    for span in value.split(","):
        bounds = span.split("-")
        result.update(range(int(bounds[0]), int(bounds[-1]) + 1))
    return result


def _capture_handles(monkeypatch):
    handles = []
    launch = agents.RuntimeRegistry.launch

    def capture(self, context):
        handle = launch(self, context)
        handles.append(handle)
        return handle

    monkeypatch.setattr(agents.RuntimeRegistry, "launch", capture)
    return handles


@pytest.mark.skipif(
    len(os.sched_getaffinity(0)) < 4, reason="needs two disjoint 2-CPU reservations"
)
def test_concurrent_assumptions_hold_reservations_through_review_and_repair(
    setup, tmp_path, monkeypatch
):
    make, released = setup
    original_affinity = os.sched_getaffinity(0)
    runner = make(budget=12, cpus=4, max_workers=2)
    monkeypatch.setattr(worker_resources, "memory_capacity", lambda: (32 * 10**9, True))
    handles = _capture_handles(monkeypatch)
    planner = act(runner, tmp_path / "shared" / "planner", "planner")
    assert len(_cpu_set(planner["cpus"])) == 1
    planner_handle = runner._planner.handle
    runner.begin_worker_batch(2)
    assert runner._planner is None and planner_handle.closure is not None
    assert planner_handle.process.poll() is not None and len(released) == 1

    def pipeline(i):
        before = os.sched_getaffinity(0)
        with runner.assumption():
            reservation = runner._local.reservation
            cpus = os.sched_getaffinity(0)
            assert cpus == set(reservation.cpus)
            workspace = tmp_path / "shared" / f"worker_reviewer{i + 1}"
            first = act(
                runner,
                workspace,
                attempts=2,
                parallel_delay=400,
                marker=f"candidate-{i}",
            )
            for role in ("experiment_reviewer", "worker", "experiment_reviewer"):
                assert runner._local.reservation is reservation and reservation.active
                assert os.sched_getaffinity(0) == cpus
                result = act(runner, workspace, role, scope="result")
                assert _cpu_set(result["cpus"]) == cpus
            assert reservation.active  # Individual act closure cannot release the slot.
        assert os.sched_getaffinity(0) == before
        assert not reservation.active
        return first

    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(pipeline, i) for i in range(2)]
        first, second = [future.result(timeout=15) for future in futures]
    assert max(first["started"], second["started"]) < min(first["finished"], second["finished"])
    first_cpus, second_cpus = _cpu_set(first["cpus"]), _cpu_set(second["cpus"])
    assert len(first_cpus) == len(second_cpus) == 2
    assert first_cpus.isdisjoint(second_cpus)
    assert first_cpus | second_cpus == set(runner._cpu_set)
    for i, cpus in enumerate((first_cpus, second_cpus)):
        workspace = tmp_path / "shared" / f"worker_reviewer{i + 1}"
        assert (workspace / "output/candidate.txt").read_text() == f"candidate-{i}"
        paths = runner.root / f"{workspace.name}-worker" / "host/paths.json"
        resources = json.loads(paths.read_text())["resources"]
        assert set(resources["cpu_ids"]) == cpus
        assert resources["cpus"] == len(cpus)
        opening = json.loads((workspace / "fake.prompts.jsonl").read_text().splitlines()[0])
        assert (
            f"CPUs assigned to this experiment: {resources['cpus']}. "
            "Memory limit: 32.0 GB, shared by all roles and evaluations in this run. "
            "Configured parallel workers: 2."
        ) in opening["message"]
    assert os.sched_getaffinity(0) == original_affinity
    assert runner.model_calls == 11
    runner.begin_worker_batch(1)
    serial = act(runner, tmp_path / "shared" / "serial-worker")
    assert _cpu_set(serial["cpus"]) == set(runner._cpu_set)
    assert runner.model_calls == 12
    runner.close()
    assert len(released) == 10
    assert all(
        handle.closure is not None and handle.process.poll() is not None for handle in handles
    )


@pytest.mark.parametrize(
    "early_end", [False, True], ids=["normal-reply", "end-during-budget-poll"],
)
def test_worker_question_keeps_end_during_nested_planner_budget_poll(setup, tmp_path, early_end):
    make, released = setup
    runner = make(budget=2)
    runner.begin_worker_batch(1)
    answer = "Reply to experiment 1 worker:\nUse only the assigned public input."
    with runner.assumption():
        reservation = runner._local.reservation
        cpus = os.sched_getaffinity(0)

        def respond(question):
            assert question == "Which input?"
            assert runner._local.reservation is reservation and reservation.active
            assert os.sched_getaffinity(0) == cpus
            result = act(
                runner,
                tmp_path / "shared" / "planner",
                "planner",
                mode="answer_question",
                experiment=1,
                question=question,
                response={"answer": answer},
            )
            assert runner._local.reservation is reservation and reservation.active
            return result["answer"]

        worker = act(
            runner,
            tmp_path / "shared" / "worker",
            fake="question",
            question="Which input?",
            on_question=respond,
            end_question_on_budget=early_end,
        )
        assert worker["summary"] == "done" and _cpu_set(worker["cpus"]) == cpus
        assert worker.get("answer") == (None if early_end else answer)
        assert reservation.active
    assert runner.model_calls == 2 and len(released) == 2 and not runner._sessions


@pytest.mark.parametrize("rolling", [False, True], ids=["batch", "rolling"])
def test_concurrent_worker_quotas_count_failures_without_total_overshoot(
    setup, tmp_path, monkeypatch, rolling
):
    make, released = setup
    runner = make(budget=6 if rolling else 4, cpus=2, max_workers=2)
    handles = _capture_handles(monkeypatch)
    runner.begin_worker_batch(2, rolling=rolling)
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [
            pool.submit(act, runner, tmp_path / "shared" / f"worker-{i}", attempts=5)
            for i in range(2)
        ]
        for future in futures:
            with pytest.raises(AgentError, match="budget"):
                future.result(timeout=15)
    assert runner.model_calls == 4
    assert not runner._sessions and len(released) == 2
    assert all(handle.closure is not None for handle in handles)
    starts = []
    for path in runner.root.glob("*-worker/logs/trajectory.jsonl"):
        starts.extend(
            event
            for event in map(json.loads, path.read_text().splitlines())
            if event.get("entry", {}).get("customType") == "research_model_call"
            and event["entry"]["data"]["phase"] == "start"
        )
    assert len(starts) == 4


def test_worker_batch_slots_refill_and_return_unused_quota(setup, tmp_path):
    make, released = setup
    runner = make(budget=10, cpus=2, max_workers=2)
    runner.begin_worker_batch(2)
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [
            pool.submit(
                act,
                runner,
                tmp_path / "shared" / f"worker-{i}",
                parallel_delay=50,
                marker=f"candidate-{i}",
            )
            for i in range(5)
        ]
        results = [future.result(timeout=15) for future in futures]
    assert len(results) == 5 and runner.model_calls == 5
    assert len(released) == 5 and not runner._sessions
    runner.begin_worker_batch(1)
    act(runner, tmp_path / "shared" / "review", "experiment_reviewer")
    assert runner.model_calls == 6


def test_rolling_worker_can_spend_unreserved_calls_on_recheck(setup, tmp_path):
    make, _ = setup
    runner = make(budget=8)
    runner.begin_worker_batch(1, rolling=True)
    planner = tmp_path / "shared/planner"
    workspace = tmp_path / "shared/worker_reviewer1"
    act(runner, planner, "planner")
    with runner.assumption():
        act(runner, workspace)
        act(runner, workspace, "experiment_reviewer")
        act(runner, workspace, attempts=2)
        act(runner, workspace, "experiment_reviewer")
    assert runner.model_calls == 6
    act(runner, planner, "planner", response={"stop": True, "experiments": [], "selection": 1})
    runner.begin_worker_batch(1)
    act(runner, tmp_path / "shared/finish_reviewer", "finish_reviewer")
    assert runner.model_calls == 8


def test_rolling_workers_and_planner_share_the_run_budget(setup, tmp_path):
    make, _ = setup
    runner = make(budget=12, cpus=3, max_workers=3)
    runner.begin_worker_batch(3, rolling=True)
    planner = tmp_path / "shared/planner"
    first = act(runner, planner, "planner")
    held = [Event(), Event()]
    release = [Event(), Event()]

    def worker(i):
        with runner.assumption():
            act(runner, tmp_path / f"shared/worker-{i}")
            held[i].set()
            assert release[i].wait(10)

    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            workers = [pool.submit(worker, i) for i in range(2)]
            for event in held:
                assert event.wait(5)
            assert runner.model_calls == 3
            available = runner.available_model_calls
            assert available == 12 - runner.model_calls
            pending = [
                {"number": 1, "kind": "candidate", "parent": 0, "instruction": "Still running"}
            ]
            turn = act(
                runner,
                planner,
                "planner",
                history=[],
                running_experiments=pending,
                response={"stop": False, "experiments": []},
            )
            assert turn["pid"] == first["pid"] and turn["prompts"] == 2
            assert runner.available_model_calls == available - 1
            early = act(
                runner,
                planner,
                "planner",
                history=[{"number": 2, "status": "scored"}],
                running_experiments=pending,
                response={"stop": True, "experiments": [], "selection": 2},
            )
            assert early["selection"] == 2 and early["prompts"] == 3
            before_release = runner.available_model_calls
            release[0].set()
            workers[0].result(timeout=5)
            assert runner.available_model_calls == before_release
            act(runner, tmp_path / "shared/worker-refill")
            release[1].set()
            workers[1].result(timeout=5)
    finally:
        for event in release:
            event.set()

    act(runner, planner, "planner", running_experiments=[], attempts=11 - runner.model_calls)
    assert runner.model_calls == 11 and runner.available_model_calls == 1
    with pytest.raises(AgentError, match="budget"):
        act(runner, planner, "planner")
    runner.begin_worker_batch(1)
    act(runner, tmp_path / "shared/finish_reviewer", "finish_reviewer")
    assert runner.model_calls == 12 and runner.available_model_calls == 0


def test_close_interrupts_concurrent_workers_and_joins_acts(setup, tmp_path, monkeypatch):
    make, released = setup
    runner = make(budget=4, cpus=2, max_workers=2)
    handles = _capture_handles(monkeypatch)
    runner.begin_worker_batch(2)
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [
            pool.submit(act, runner, tmp_path / "shared" / f"worker-{i}", fake="hang")
            for i in range(2)
        ]
        until = time.monotonic() + 10
        while not all(
            (tmp_path / "shared" / f"worker-{i}/fake.prompts.jsonl").exists() for i in range(2)
        ):
            assert time.monotonic() < until
            time.sleep(0.005)
        started = time.monotonic()
        runner.close()
        runner.close()
        assert time.monotonic() - started < 3
        for future in futures:
            with pytest.raises(AgentError):
                future.result(timeout=1)
    assert not runner._sessions and not any(r.active for r in runner._reservations)
    assert len(released) == 2
    assert all(
        handle.closure is not None and handle.process.poll() is not None for handle in handles
    )


def test_worker_batch_requires_call_budget(setup):
    make, _ = setup
    with pytest.raises(AgentError, match="one attempt per assumption"):
        make(budget=1, cpus=2, max_workers=2).begin_worker_batch(2)
