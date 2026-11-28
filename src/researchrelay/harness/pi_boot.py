"""Sandbox-only fixed launcher. Starts the existing socket forwarder, then execs Pi."""

import os
import subprocess
import sys
import time
from pathlib import Path


def main():
    split = sys.argv.index("--")
    pairs, command = sys.argv[1:split], sys.argv[split + 1 :]
    ready = Path("/tmp/pi-role-net-ready")
    forwarder = subprocess.Popen(
        [
            "/opt/venv/bin/python",
            "-I",
            str(Path(__file__).with_name("netfwd.py")),
            str(ready),
            *pairs,
        ]
    )
    # Standalone sandbox launcher: mirrors host FORWARDER_STARTUP_SECONDS.
    deadline = time.monotonic() + 30
    while not ready.exists():
        if forwarder.poll() is not None or time.monotonic() >= deadline:
            forwarder.kill()
            forwarder.wait()
            raise RuntimeError("role socket forwarder failed closed")
        time.sleep(0.005)
    os.execv(command[0], command)


if __name__ == "__main__":
    main()
