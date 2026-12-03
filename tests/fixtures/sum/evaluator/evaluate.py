"""Tiny non-biological example evaluator; never imports candidate code."""

import json
import sys
from pathlib import Path

request = json.loads(Path(sys.argv[1]).read_text())
try:
    answer = int((Path(request["candidate"]) / "answer.txt").read_text().strip())
except (OSError, ValueError):
    result = {
        "valid": False,
        "score": None,
        "passed": False,
        "feedback": "answer.txt must contain one integer",
    }
else:
    expected = int(Path(request["private_inputs"]["expected"]).read_text())
    error = abs(answer - expected)
    result = {
        "valid": True,
        "score": -error,
        "passed": error == 0,
        "metrics": {"absolute_error": error, "exact_match": error == 0},
        "feedback": "Correct" if error == 0 else "Incorrect sum",
    }
Path(sys.argv[2]).write_text(json.dumps(result) + "\n")
