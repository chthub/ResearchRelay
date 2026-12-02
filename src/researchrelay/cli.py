"""CLI: task-independent harness workflow, environment diagnostics and model catalog snapshots."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from . import providers
from .common import RelayError
from .doctor import doctor

# The model-snapshot default only; runs name their provider in the runtime config.
DEFAULT_PROVIDER = "openai-codex"


def parser() -> argparse.ArgumentParser:
    cli = argparse.ArgumentParser(prog="researchrelay", description=__doc__)
    sub = cli.add_subparsers(dest="command", required=True)
    from .harness.cli import add_commands as add_harness_commands

    harness = sub.add_parser(
        "harness", help="Task-independent workflow: inputs, outputs, evaluator"
    )
    add_harness_commands(harness)
    sub.add_parser("doctor", help="No-model-call environment diagnostics")
    model = sub.add_parser("model-snapshot", help="Read existing catalog metadata; no inference")
    model.add_argument(
        "--profile-dir", type=Path, help="existing Pi profile, if the provider needs one"
    )
    model.add_argument("--out", type=Path, required=True)
    model.add_argument("--provider", choices=providers.names(), default=DEFAULT_PROVIDER)
    model.add_argument("--model", help="Model id (default: the provider's default model)")
    model.add_argument("--catalog", type=Path, help="model catalog file, if the provider reads one")
    return cli


def dispatch(args):
    match args.command:
        case "harness":
            from .harness.cli import dispatch as harness_dispatch

            return harness_dispatch(args)
        case "doctor":
            return doctor()
        case "model-snapshot":
            return providers.get(args.provider).snapshot(
                args.out, profile_dir=args.profile_dir, model=args.model, catalog=args.catalog
            )
        case _:
            raise RelayError("Unsupported command")


def operation_error(error: Exception, *, stop_message: str) -> str:
    # Do not print exception text: it can include URLs, tokens or authenticated payloads.
    name = type(error).__name__
    if isinstance(error, (FileNotFoundError, NotADirectoryError, PermissionError)) and (
        error.filename is not None
    ):
        return f"ERROR: {name}: {error.filename!r}"
    return f"ERROR: {name}; {stop_message}"


def main() -> int:
    try:
        args = parser().parse_args()
        result = dispatch(args)
        if args.command == "harness":
            from .harness.cli import exit_code as harness_exit_code

            if not isinstance(result, dict):
                raise RelayError("HARNESS_INVALID_RESULT")
            if "plan" in result:
                print(result["plan"])
            else:
                print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
            return harness_exit_code(args, result)
        print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
        return 0
    except RelayError as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 2
    except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError) as error:
        print(
            operation_error(error, stop_message="operation stopped without retry"), file=sys.stderr
        )
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
