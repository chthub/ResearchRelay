"""Host memory guard: stop the agent's largest process before the job hits its memory limit.

The cluster runs Slurm with OOMKillStep: one kernel OOM kill inside the job ends the whole
batch step, controller included, so the run leaves no result. Jobs cannot create their own
sub-cgroups, so the controller watches the job cgroup itself and SIGKILLs the largest process
the agent started (with its descendants) once anonymous plus shared memory comes within
HEADROOM of the limit. The guard thread only kills and queues an event; the controller's main
loop logs the event and tells the agent (memory.current is not used: it counts page cache
the kernel can reclaim).
"""

from __future__ import annotations

import os
import queue
import re
import signal
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from .agentbox import PI_CLI
from .host_timeouts import SHUTDOWN_SECONDS

POLL_SECONDS = 0.2
HEADROOM = 0.10
DEBOUNCE_SECONDS = 2.0
# Below this the largest process cannot be what fills the job (tmpfs files, host side): the
# guard records the episode and kills nothing rather than picking off small processes.
MIN_VICTIM_BYTES = 512 * 1024**2
HARNESS_FORWARDER = "/opt/harness/netfwd.py"
COMMAND_CHARS = 200
# Fixed, task-neutral text sent to the agent after a kill.
MESSAGE = (
    "The host stopped process {pid} ({command}) because memory use in this run reached "
    "{used_gb:.1f} GB of the {limit_gb:.1f} GB limit; exceeding the limit ends the whole run. "
    "Reduce memory before retrying, for example by reading only the cells or genes you need, "
    "keeping matrices sparse, or processing in chunks."
)


class GuardUnavailable(Exception):
    """No readable cgroup v2 memory limit; the guard stays off."""


@dataclass(frozen=True)
class Proc:
    pid: int
    ppid: int
    rss: int  # RssAnon + RssShmem, bytes
    argv: tuple[str, ...]
    nspid: int  # pid inside the innermost pid namespace (what the agent sees)

    @property
    def command(self) -> str:
        if not self.argv:
            return ""
        executable = os.path.basename(self.argv[0])
        script = ""
        if re.fullmatch(r"python(?:\d+(?:\.\d+)?)?|bash|sh|node|Rscript", executable):
            for arg in self.argv[1:]:
                # Skip only switches that take no value; never scan past inline code,
                # a module name, or an option whose argument might look like a script.
                if executable.startswith("python") and arg in {
                    "-B", "-E", "-I", "-O", "-OO", "-s", "-S", "-u",
                }:
                    continue
                if not arg.startswith("-") and (executable, arg) != ("node", "inspect"):
                    script = os.path.basename(arg)
                break
        return " ".join(f"{executable} {script}".split())[:COMMAND_CHARS]


def memory_cgroups(
    cgroup_file: Path = Path("/proc/self/cgroup"), mount: Path = Path("/sys/fs/cgroup")
) -> list[tuple[Path, int]]:
    """(cgroup dir, memory.max bytes) for this process's cgroup and every ancestor with a limit."""
    try:
        lines = cgroup_file.read_text().splitlines()
    except OSError as error:
        raise GuardUnavailable(f"cannot read {cgroup_file}: {error}") from error
    relative = next((line[3:] for line in lines if line.startswith("0::")), None)
    if relative is None:
        raise GuardUnavailable("no cgroup v2 entry")
    found = []
    folder = mount / relative.strip("/")
    while True:
        try:
            limit = (folder / "memory.max").read_text().strip()
            if limit.isdigit():
                memory_used(folder)
                found.append((folder, int(limit)))
        except (OSError, ValueError):
            pass
        if folder == mount or mount not in folder.parents:
            break
        folder = folder.parent
    if not found:
        raise GuardUnavailable(f"no readable numeric memory.max above {mount / relative}")
    return found


def memory_used(folder: Path) -> int:
    """anon + shmem bytes from a cgroup's memory.stat (hierarchical in cgroup v2)."""
    fields = dict(line.split() for line in (folder / "memory.stat").read_text().splitlines())
    return int(fields["anon"]) + int(fields["shmem"])


def tightest(cgroups: list[tuple[Path, int]]) -> tuple[int, int]:
    """(used, limit) of the limited cgroup closest to its limit."""
    samples = [(memory_used(folder), limit) for folder, limit in cgroups]
    return max(samples, key=lambda sample: sample[0] / sample[1])


def snapshot(proc_root: Path = Path("/proc"), root: int | None = None) -> dict[int, Proc]:
    """Processes with parent, resident anon+shmem memory, argv and namespace pid.

    With root, only root's tree, walked through /proc/<pid>/task/*/children (a full scan of
    a busy node takes ~0.1 s); without it, or without children files, every readable process.
    """
    if root is not None and (proc_root / str(root) / "task").is_dir():
        pids, pending = [], [root]
        while pending:
            pid = pending.pop()
            pids.append(pid)
            for children in (proc_root / str(pid) / "task").glob("*/children"):
                try:
                    pending.extend(int(child) for child in children.read_text().split())
                except OSError:
                    pass
    else:
        pids = [int(entry.name) for entry in proc_root.iterdir() if entry.name.isdigit()]
    procs = {}
    for pid in pids:
        entry = proc_root / str(pid)
        try:
            status = (entry / "status").read_text()
            argv = (entry / "cmdline").read_bytes()
        except OSError:  # Exited meanwhile, or not ours to read.
            continue
        fields = {}
        for line in status.splitlines():
            key, _, value = line.partition(":")
            fields[key] = value.split()
        rss = sum(int(fields[k][0]) * 1024 for k in ("RssAnon", "RssShmem") if fields.get(k))
        procs[pid] = Proc(
            pid=pid,
            ppid=int(fields.get("PPid", ["0"])[0]),
            rss=rss,
            argv=tuple(part.decode(errors="replace") for part in argv.split(b"\0") if part),
            nspid=int((fields.get("NSpid") or [str(pid)])[-1]),
        )
    return procs


def descendants(procs: dict[int, Proc], pid: int) -> list[int]:
    """All processes below pid (not pid itself), parents before children."""
    children: dict[int, list[int]] = {}
    for proc in procs.values():
        children.setdefault(proc.ppid, []).append(proc.pid)
    found, pending = [], list(children.get(pid, []))
    while pending:
        current = pending.pop(0)
        found.append(current)
        pending.extend(children.get(current, []))
    return found


def _infrastructure(argv: tuple[str, ...]) -> bool:
    """bwrap, the bash wrapper and Pi (both carry Pi's cli.js in argv), the network forwarder."""
    return bool(argv) and (
        os.path.basename(argv[0]) == "bwrap"
        or PI_CLI in argv
        or HARNESS_FORWARDER in argv[1:3]
    )


def protected(procs: dict[int, Proc], root: int) -> set[int]:
    """The sandbox root and the infrastructure chain hanging directly off it."""
    keep, pending = {root}, [root]
    while pending:
        parent = pending.pop()
        for proc in procs.values():
            if proc.ppid == parent and proc.pid not in keep and _infrastructure(proc.argv):
                keep.add(proc.pid)
                pending.append(proc.pid)
    return keep


@dataclass(frozen=True)
class Decision:
    victim: Proc | None  # largest unprotected process below the root, killed or not
    kill: list[int]  # victim first, then its descendants; empty when nothing is killed
    reason: str


def choose(procs: dict[int, Proc], root: int, min_bytes: int = MIN_VICTIM_BYTES) -> Decision:
    """The largest unprotected process below the sandbox root, with its descendants."""
    tree = descendants(procs, root)
    if not tree:
        return Decision(None, [], "no processes below the sandbox root")
    keep = protected(procs, root)
    victim = max((procs[pid] for pid in tree if pid not in keep), key=lambda p: p.rss, default=None)
    if victim is None:
        return Decision(None, [], "only sandbox infrastructure below the root")
    group = [victim.pid, *descendants(procs, victim.pid)]
    if sum(procs[pid].rss for pid in group) < min_bytes:
        return Decision(victim, [], "largest process is too small to be the cause")
    return Decision(victim, group, "killed largest process")


def choose_among(
    trees: dict[int, dict[int, Proc]], min_bytes: int = MIN_VICTIM_BYTES
) -> tuple[int | None, Decision]:
    """(root, decision) for the largest killable process over several sandbox trees."""
    decisions = [(root, choose(procs, root, min_bytes)) for root, procs in trees.items()]
    if not decisions:
        return None, Decision(None, [], "no sandbox roots")
    killable = [item for item in decisions if item[1].kill]
    pool = killable or [item for item in decisions if item[1].victim] or decisions
    return max(pool, key=lambda item: item[1].victim.rss if item[1].victim else -1)


def message(event: dict) -> str:
    """The agent-facing text for a kill event."""
    return MESSAGE.format(
        pid=event["sandbox_pid"],
        command=event["command"],
        used_gb=event["cgroup_gb"],
        limit_gb=event["limit_gb"],
    )


def _gb(value: int) -> float:
    return round(value / 1e9, 2)


class MemoryGuard:
    """Polls the job cgroup; kills and queues events, never writes to Pi itself.

    Runners watch their sandbox leaders. The largest killable process over all watched
    trees is chosen, and its callback is dispatched by a polling runner.
    """

    def __init__(
        self,
        cgroups: list[tuple[Path, int]],
        *,
        on_unowned: Callable[[dict], None] | None = None,
        proc_root: Path = Path("/proc"),
        poll: float = POLL_SECONDS,
        headroom: float = HEADROOM,
        debounce: float = DEBOUNCE_SECONDS,
        min_victim: int = MIN_VICTIM_BYTES,
        clock: Callable[[], float] = time.monotonic,
        kill: Callable[[int, int], None] = os.kill,
    ):
        self.cgroups, self.proc_root = cgroups, proc_root
        self.interval, self.headroom, self.debounce = poll, headroom, debounce
        self.min_victim, self.clock, self._kill = min_victim, clock, kill
        self._on_unowned = on_unowned
        self._watches: dict[int, tuple[int, Callable[[dict], None]]] = {}
        self._watch_lock = threading.Lock()
        self._dispatch_lock = threading.RLock()
        self._events: queue.SimpleQueue[tuple[dict, Callable[[dict], None] | None]] = (
            queue.SimpleQueue()
        )
        self.last_event: float | None = None  # this episode above the threshold
        self.quiet = False  # a no-kill event was already queued this episode
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, name="memory-guard", daemon=True)

    @classmethod
    def start(cls, **options) -> MemoryGuard | None:
        """Start a run's guard, or return None with a stderr note."""
        try:
            cgroups = memory_cgroups()
        except GuardUnavailable as error:
            print(f"memory guard off: {error}", file=sys.stderr)
            return None
        guard = cls(cgroups, **options)
        guard._thread.start()
        return guard

    def watch(self, pid: int, on_kill: Callable[[dict], None], *, priority: int = 0) -> None:
        """Register a leader and callback (also notified if the guard kills nothing)."""
        with self._watch_lock:
            self._watches[pid] = (priority, on_kill)

    def unwatch(self, pid: int) -> None:
        with self._watch_lock:
            self._watches.pop(pid, None)

    def close(self) -> None:
        self._stop.set()
        if self._thread.is_alive() and self._thread is not threading.current_thread():
            self._thread.join(timeout=SHUTDOWN_SECONDS)
        self.dispatch()

    def dispatch(self) -> None:
        """Deliver queued events once, in order, outside the memory thread."""
        with self._dispatch_lock:
            while True:
                try:
                    event, callback = self._events.get_nowait()
                except queue.Empty:
                    return
                if callback is not None:
                    callback(event)

    def check(self) -> dict | None:
        """One poll: kill if over the threshold and not debounced; queue and return the event."""
        used, limit = tightest(self.cgroups)
        now = self.clock()
        if used < limit * (1 - self.headroom):
            self.last_event, self.quiet = None, False
            return None
        if self.last_event is not None and now - self.last_event < self.debounce:
            return None
        with self._watch_lock:
            watches = self._watches.copy()
        # Preserve the registration order within each priority for victim selection ties.
        roots = sorted(watches, key=lambda pid: watches[pid][0])
        trees = {root: snapshot(self.proc_root, root) for root in roots}
        root, decision = choose_among(trees, self.min_victim)
        self.last_event = now
        if not decision.kill and self.quiet:
            return None
        for pid in decision.kill:
            try:
                self._kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        victim = decision.victim
        event = {
            "pid": victim.pid if victim else None,
            "sandbox_pid": victim.nspid if victim else None,
            "command": victim.command if victim else "",
            "process_gb": _gb(victim.rss) if victim else 0.0,
            "cgroup_gb": _gb(used),
            "limit_gb": _gb(limit),
            "killed": bool(decision.kill),
            "killed_pids": decision.kill,
            "reason": decision.reason,
            "root": root,
        }
        self.quiet = not decision.kill
        # Retain attribution if the leader exits before the event is delivered.
        callback = self._on_unowned if root is None else watches[root][1]
        self._events.put((event, callback))
        return event

    def _loop(self) -> None:
        while not self._stop.wait(self.interval):
            try:
                self.check()
            except Exception as error:  # Never take the run down with the guard.
                print(f"memory guard off after error: {error!r}", file=sys.stderr)
                return
