"""Trusted generated-sum scorer; only this process sees the expected answer."""

import json
import os
import sys
from pathlib import Path

request = json.loads(Path(sys.argv[1]).read_text())
Path(sys.argv[2]).with_name("observed_cpus.json").write_text(
    json.dumps(sorted(os.sched_getaffinity(0)))
)
expected = int(Path(request["private_inputs"]["expected"]).read_text())
if "generated" in request:
    actual = int((Path(request["generated"]) / "prediction.txt").read_text())
else:
    actual = int((Path(request["candidate"]) / "answer.txt").read_text())
control_file = Path(request["candidate"]) / "control.txt"
paired = {}
if control_file.is_file():
    control = int(control_file.read_text())
    paired["control_gain"] = abs(control - expected) - abs(actual - expected)
Path(sys.argv[2]).write_text(
    json.dumps(
        {
            "valid": True,
            "score": -abs(actual - expected),
            "passed": actual == expected,
            "metrics": {
                "absolute_error": abs(actual - expected),
                "exact_match": actual == expected,
                **paired,
            },
            "feedback": "correct" if actual == expected else "off-by-one implementation",
        }
    )
)
