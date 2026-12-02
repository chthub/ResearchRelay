"""python -m researchrelay.dashboard --port 8741 --runs-dir outputs/harness-runs"""

from __future__ import annotations

import argparse
import base64
import secrets
import sys
import tempfile
from http.server import ThreadingHTTPServer
from pathlib import Path

from .profile import Profiles
from .registry import Registry, resolve_run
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
    try:
        runs = registry.scan()
    except ValueError as error:
        parser.error(str(error))
    if args.snapshot:
        wanted = {resolve_run(path).resolve() for path in args.extra}
        if wanted:
            runs = [
                run for run in runs if any(part.path in wanted for part in run.segments or (run,))
            ]
        if not runs:
            parser.error("No runs matched the snapshot paths")
        page = write_snapshot(args.snapshot, runs, profiles, args.keep_paths)
        print(f"Snapshot written: {page} ({len(runs)} runs)")
        return 0

    class LiveHandler(Handler):
        pass

    password = secrets.token_urlsafe(24)
    LiveHandler.registry, LiveHandler.profiles = registry, profiles
    LiveHandler.authorization = b"Basic " + base64.b64encode(f"relay:{password}".encode())
    with (
        tempfile.TemporaryDirectory(prefix="researchrelay-dashboard-") as directory,
        ThreadingHTTPServer(("127.0.0.1", args.port), LiveHandler) as server,
    ):
        password_file = Path(directory) / "password"
        password_file.touch(mode=0o600)
        password_file.write_text(password + "\n")
        print(f"Dashboard: http://127.0.0.1:{server.server_port}/", flush=True)
        print(f"Sign in as relay; password file: {password_file}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("\nStopped; runs are unaffected.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
