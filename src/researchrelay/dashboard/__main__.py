"""python -m researchrelay.dashboard --port 8741 --runs-dir outputs/harness-runs"""

from __future__ import annotations

import argparse
import sys
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path

from .profile import Profiles
from .registry import Registry
from .server import Handler
from .snapshot import write_snapshot


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Read-only ResearchRelay dashboard (listens on 127.0.0.1 only)"
    )
    parser.add_argument("extra", nargs="*", type=Path, help="additional run directories")
    parser.add_argument("--port", type=int, default=8741)
    parser.add_argument("--runs-dir", type=Path, action="append", default=[])
    parser.add_argument(
        "--profile", type=Path, action="append", default=[], help="task display profile JSON"
    )
    parser.add_argument("--job", action="append", default=[], metavar="RUN=JOB_ID")
    parser.add_argument(
        "--snapshot",
        type=Path,
        metavar="DIR",
        help="write a single-file snapshot instead of serving",
    )
    parser.add_argument("--keep-paths", action="store_true", help="keep full paths in the snapshot")
    args = parser.parse_args()
    runs_dirs = args.runs_dir or ([] if args.extra else [Path("outputs/harness-runs")])
    registry = Registry(runs_dirs, args.extra)
    for mapping in args.job:
        name, separator, job = mapping.partition("=")
        if not separator or not name or not job.isdigit():
            parser.error("--job takes RUN_NAME=NUMERIC_JOB_ID")
        registry.jobs[name] = job
    profiles = Profiles(args.profile)
    if args.snapshot:
        wanted = {path.name for path in args.extra}
        runs = [run for run in registry.scan() if not wanted or run.name in wanted]
        page = write_snapshot(args.snapshot, runs, profiles, args.keep_paths)
        print(f"Snapshot written: {page} ({len(runs)} runs)")
        return 0
    Handler.registry, Handler.profiles = registry, profiles
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    server.daemon_threads = True
    threading.Thread(target=registry.scan, daemon=True).start()
    print(f"Dashboard: http://127.0.0.1:{args.port}/", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped; runs are unaffected.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
