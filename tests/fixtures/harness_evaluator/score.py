"""Trusted scorer fixture; only this process sees the private truth."""

import json
import sys
from pathlib import Path

request = json.loads(Path(sys.argv[1]).read_text())
destination = Path(sys.argv[2])
parameters = request["parameters"]
assert request["phase"] == "development"
assert Path("/inputs/evaluator/score.py").is_file()
assert not Path(parameters["hidden_host"]).exists()
truth = int(Path(request["private_inputs"]["truth"]).read_text())
source = Path(request.get("generated", request["candidate"])) / "value.txt"
value = int(source.read_text())
for path in (source, Path(request["candidate"]) / "value.txt"):
    try:
        path.write_text("forbidden")
    except OSError:
        pass
    else:
        raise AssertionError("scorer inputs are writable")
if parameters.get("score_failure"):
    raise SystemExit(7)
if parameters.get("bad_json"):
    destination.write_text("not json")
elif parameters.get("symlink_result"):
    destination.symlink_to("/inputs/private/truth")
else:
    destination.write_text(
        json.dumps(
            {
                "valid": parameters.get("valid", True),
                "score": value if parameters.get("valid", True) else None,
                "passed": value == truth and parameters.get("valid", True),
                "metrics": {"observed": value},
                "feedback": "fixture score",
            }
        )
    )
