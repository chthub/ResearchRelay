#!/usr/bin/env bash
# Usage: scripts/dashboard.sh [PORT] [dashboard options ...]; default port 8733.
# Serves runs under outputs/harness-runs with the examples/vec/dashboard.json profile; Ctrl-C stops.
# Forward the same port (e.g. VS Code's Ports panel) and open the local address in a browser.
# Read-only: no model calls, no writes to run directories; listens on 127.0.0.1 only.
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
PORT=8733
if [[ $# -gt 0 && "$1" =~ ^[0-9]+$ ]]; then
    PORT="$((10#$1))"
    shift
fi

cd "$ROOT"
printf 'Host: %s\n' "$(hostname)"
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src exec .venv/bin/python -m researchrelay.dashboard \
    --port "$PORT" --runs-dir outputs/harness-runs --profile examples/vec/dashboard.json "$@"
