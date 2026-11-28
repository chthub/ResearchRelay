"""VEC CLI: competition data, baselines, contract checks, local scoring and uploads.

Every network or scoring action has its own explicit command. Run as `python -m vec_tools`
with examples/vec on PYTHONPATH.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from researchrelay.common import RelayError, require_new, write_json

from . import api
from .account import account_check
from .baseline import copy_last, make_fixture
from .contract import Panel, validate
from .evidence import package
from .inspect_data import inspect_data
from .scoring import local_score


def parser() -> argparse.ArgumentParser:
    cli = argparse.ArgumentParser(prog="python -m vec_tools", description=__doc__)
    sub = cli.add_subparsers(dest="command", required=True)
    sub.add_parser("account-check", help="Read-only account/consent/data access checks; no uploads")
    inspect = sub.add_parser("inspect-data", help="Stream data statistics; do not transform values")
    inspect.add_argument("--input", type=Path, required=True)
    inspect.add_argument("--out", type=Path)
    inspect.add_argument("--panel-dir", type=Path)
    inspect.add_argument("--board")
    public = sub.add_parser("public", help="Snapshot current public phase, boards and panels")
    public.add_argument("--out", type=Path, required=True)
    sub.add_parser("data-list", help="Read authorized manifest, no download")
    download = sub.add_parser("download")
    download.add_argument("--key", required=True)
    download.add_argument("--out", type=Path, required=True)
    sub.add_parser("quota", help="Read account quota without spending attempts")
    fixture = sub.add_parser("fixture", help="Generate labelled synthetic test data")
    fixture.add_argument("--out", type=Path, required=True)
    for command in ("baseline", "validate", "submit"):
        cmd = sub.add_parser(command)
        cmd.add_argument("--panel-dir", type=Path, required=True)
        cmd.add_argument("--board", required=True)
        cmd.add_argument("--input", type=Path, required=True)
        if command == "baseline":
            cmd.add_argument("--out", type=Path, required=True)
            cmd.add_argument("--cells", type=int)
            cmd.add_argument("--seed", type=int, default=0)
            cmd.add_argument("--normalization", required=True, choices=["log1p_normalized"])
        if command == "submit":
            mode = cmd.add_mutually_exclusive_group(required=True)
            mode.add_argument("--format-only", action="store_true")
            mode.add_argument("--official", action="store_true")
            cmd.add_argument("--approve-sha256", help="Required with --official: exact file digest")
            cmd.add_argument("--agent-framework", help="Required with --official")
            cmd.add_argument("--agent-model", help="Required with --official: actual model id")
            cmd.add_argument("--method-name", help="Optional 'model' field shown with the team")
            cmd.add_argument("--architecture", help="Optional architecture name")
            cmd.add_argument(
                "--confirm-final",
                action="store_true",
                help="P3 only: the user confirmed spending one final test attempt on this file",
            )
    evidence = sub.add_parser("evidence", help="Package existing run; no model calls or uploads")
    evidence.add_argument("--run", type=Path, required=True)
    evidence.add_argument(
        "--redact-secrets",
        action="store_true",
        help="Replace known secret values in the evidence copies (recorded in the manifest)",
    )
    upload = sub.add_parser(
        "evidence-upload", help="Attach one evidence file to a scored Agent Team submission"
    )
    upload.add_argument("--submission", required=True)
    upload.add_argument("--kind", required=True, choices=api.EVIDENCE_KINDS)
    upload.add_argument("--file", type=Path, required=True)
    upload.add_argument("--note")
    score = sub.add_parser("score-local", help="Optional pinned veckit; explicit real local target")
    score.add_argument("--task", required=True, choices=["T1", "T2", "T3"])
    score.add_argument("--input", required=True, type=Path)
    score.add_argument("--target", required=True, type=Path)
    score.add_argument("--reference", required=True, type=Path)
    # Default comes from --board; T2 without a board falls back to heart.
    score.add_argument("--setting", choices=["heart", "embryo"])
    score.add_argument("--panel-dir", type=Path)
    score.add_argument("--board")
    score.add_argument("--seed", type=int, default=0)
    score.add_argument("--out", type=Path, required=True)
    score.add_argument("--timeout-seconds", type=int, default=300)
    score.add_argument("--max-input-mib", type=int, default=1024)
    return cli


def dispatch(args):
    match args.command:
        case "account-check":
            return account_check()
        case "inspect-data":
            if bool(args.panel_dir) != bool(args.board):
                raise RelayError("Specify both --panel-dir and --board, or neither")
            if args.out:
                require_new(args.out)
            panel = Panel.load(args.panel_dir, args.board) if args.panel_dir else None
            report = inspect_data(args.input, panel)
            if args.out:
                write_json(args.out, report)
            return report
        case "public":
            return api.refresh_public(args.out)
        case "data-list":
            return api.list_data()
        case "download":
            return api.download(args.key, args.out)
        case "quota":
            return api.api_json("/challenge/integration/quota", authenticated=True)
        case "fixture":
            return make_fixture(args.out)
        case "baseline":
            return copy_last(
                args.input,
                args.out,
                Panel.load(args.panel_dir, args.board),
                cells=args.cells,
                seed=args.seed,
                normalization=args.normalization,
            )
        case "validate":
            return validate(args.input, Panel.load(args.panel_dir, args.board))
        case "submit":
            if args.official:
                missing = [
                    flag
                    for flag, value in (
                        ("--approve-sha256", args.approve_sha256),
                        ("--agent-framework", args.agent_framework),
                        ("--agent-model", args.agent_model),
                    )
                    if not value
                ]
                if missing:
                    raise RelayError(f"--official requires {', '.join(missing)}; nothing uploaded")
                return api.submit_scored(
                    args.input,
                    Panel.load(args.panel_dir, args.board),
                    approved_sha256=args.approve_sha256,
                    agent_framework=args.agent_framework,
                    agent_model=args.agent_model,
                    model=args.method_name,
                    architecture=args.architecture,
                    confirm_final=args.confirm_final,
                )
            return api.format_check(args.input, Panel.load(args.panel_dir, args.board))
        case "evidence":
            return package(args.run, redact=args.redact_secrets)
        case "evidence-upload":
            return api.upload_evidence(args.submission, args.kind, args.file, note=args.note)
        case "score-local":
            return local_score(args)
        case _:
            raise RelayError("Unsupported command")


def main() -> int:
    try:
        args = parser().parse_args()
        result = dispatch(args)
        print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
        if isinstance(result, dict):
            if result.get("result", {}).get("execution_ok") is False:
                return 1
            if result.get("execution_ok") is False or result.get("candidate") is False:
                return 1
            if result.get("ready_for_data") is False:
                return 1
            if result.get("expression", {}).get("finite_nonnegative") is False:
                return 1
        return 0
    except RelayError as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 2
    except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError) as error:
        # Do not print exception text: it can include URLs, tokens or authenticated payloads.
        print(f"ERROR: {type(error).__name__}; operation stopped without retry", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
