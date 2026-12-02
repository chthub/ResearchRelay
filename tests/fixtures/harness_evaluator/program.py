"""Candidate-side fixture: both operations must be blind to scoring materials."""

import json
import os
import sys
import time
from pathlib import Path

operation, request_file, output_dir = sys.argv[1:]
request = json.loads(Path(request_file).read_text())
output = Path(output_dir)
parameters = request["parameters"]
assert not Path("/inputs/private").exists()
assert not Path("/inputs/evaluator").exists()
assert not Path("/inputs/generated").exists()
assert "private_inputs" not in request
assert not Path(parameters["hidden_host"]).exists()
assert request["candidate"] == "/inputs/candidate"
try:
    Path("/inputs/candidate/forbidden.txt").write_text("write")
except OSError:
    pass
else:
    raise AssertionError("candidate is writable")
if parameters.get("failure") == operation:
    print(f"{operation} candidate exploded", file=sys.stderr)
    raise SystemExit(9)
if parameters.get("sleep") == operation:
    time.sleep(30)
if parameters.get("background") == operation:
    if os.fork() == 0:
        os.setsid()
        time.sleep(30)
        raise SystemExit(0)
data = int(Path(request["inputs"]["data"]).read_text())
if operation == "generate":
    assert request["phase"] == "development"
    assert "extra" not in request["inputs"]
    target = output / "value.txt"
    if parameters.get("bad_entry") == "symlink":
        target.symlink_to("/inputs/data/data")
    elif parameters.get("bad_entry") == "fifo":
        os.mkfifo(target)
    else:
        target.write_text(str(data + 1))
else:
    assert request["phase"] == "delivery"
    data += int(Path(request["inputs"]["extra"]).read_text())
    (output / "nested").mkdir()
    destination = output / "nested" / "delivered.txt"
    if parameters.get("symlink_delivery"):
        destination.symlink_to("/inputs/data/extra")
    elif not parameters.get("missing_delivery"):
        destination.write_text(str(data))
