"""The no-detach Pi extension's command matcher, run with Node's TypeScript type stripping."""

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

EXTENSION = Path(__file__).parents[1] / "pi-extensions/no-detach/index.ts"
PROBE = """
const m = await import(process.argv[1]);
const cases = JSON.parse(process.argv[2]);
const reasons = cases.map((c) => m.detachReason(c) ?? null);
console.log(JSON.stringify({reasons}));
"""

REJECTED = {
    "sleep 1 &": "background &",
    "sleep 1 &\n": "background &",
    "python a.py > log 2>&1 &": "background &",
    "python a.py > log 2>&1 & echo started; sleep 2": "background &",
    "cmd &> /dev/null &": "background &",
    "(sleep 5 &)": "background &",
    "cd /work && ./run.sh & tail -f log": "background &",
    "wait; sleep 1 &": "background &",
    "cat > f <<EOF &\nbody\nEOF": "background &",
    "x=$(date) &": "background &",
    "nohup python a.py > log 2>&1 &": "nohup",
    "nohup python a.py": "nohup",
    "/usr/bin/nohup python a.py": "nohup",
    "'nohup' python a.py": "nohup",
    "cd /work; nohup ./x": "nohup",
    "FOO=1 nohup ./x": "nohup",
    "env FOO=1 setsid ./x": "setsid",
    "timeout 10 nohup ./x": "nohup",
    "setsid ./x": "setsid",
    "./x & disown": "disown",
    "disown -h %1": "disown",
    "if true; then nohup ./x; fi": "nohup",
    "echo $(nohup ./x)": "nohup",
}
ALLOWED = [
    "a && b",
    "a || b",
    "python a.py > log 2>&1",
    "python a.py 2>&1 | tee log",
    "cmd &> /dev/null",
    "cmd &>> log",
    "cmd >& log",
    "cmd |& grep x",
    "echo 'a & b'",
    'echo "a & b"',
    "echo a\\&b",
    'curl -s "https://x.org/q?a=1&b=2"',
    "echo nohup",
    "grep -n setsid notes.txt",
    'grep -c "nohup" log && echo done',
    "man disown",
    "# nohup ./x &\necho ok",
    "python - <<'PY'\nimport os\nos.system('nohup x &')\nPY\necho ok",
    "cat <<-EOF\n\tsleep 1 &\n\tEOF\necho ok",
    "python - <<PY\nprint(1 & 3)\nPY",
    "x=$((3 & 1)); echo $x",
    "((x = 3 & 1)); echo $x",
    "echo ${var//&/and}",
    'echo "$(echo "a & b")"',
    "sleep 1 & sleep 2 & wait",
    "for i in 1 2; do sleep $i & done; wait",
    "python a.py & pid=$!; wait $pid",
    "echo `date` && ls",
    "",
]


def run_probe(cases, probe=PROBE):
    node = shutil.which("node")
    if node is None:
        pytest.skip("node missing")
    result = subprocess.run(
        [
            node,
            "--experimental-strip-types",
            "--no-warnings",
            "--input-type=module",
            "-e",
            probe,
            str(EXTENSION),
            json.dumps(cases),
        ],
        capture_output=True,
        text=True,
        timeout=60,
        check=True,
    )
    return json.loads(result.stdout)


@pytest.mark.integration
def test_matcher_rejects_untracked_processes_without_false_positives():
    cases = [*REJECTED, *ALLOWED]
    result = run_probe(cases)
    reasons = dict(zip(cases, result["reasons"], strict=True))
    assert {c: reasons[c] for c in REJECTED} == REJECTED
    assert {c: reasons[c] for c in ALLOWED} == dict.fromkeys(ALLOWED)


@pytest.mark.integration
def test_detach_rejection_only_suggests_the_active_bash_option():
    probe = """
const m = await import(process.argv[1]);
async function reject(active, properties) {
  let handler;
  m.default({
    on: (name, callback) => { handler = callback; },
    getActiveTools: () => active ? ['bash'] : [],
    getAllTools: () => [{name: 'bash', parameters: {type: 'object', properties}}],
  });
  return await handler({toolName: 'bash', input: {command: 'sleep 1 &'}});
}
const command = {type: 'string'};
const background = {type: 'boolean'};
console.log(JSON.stringify({
  stock: await reject(true, {command}),
  extended: await reject(true, {command, background}),
  inactive: await reject(false, {command, background}),
}));
"""
    result = run_probe([], probe)
    assert all(row["block"] for row in result.values())
    assert "foreground" in result["stock"]["reason"]
    assert "background: true" not in result["stock"]["reason"]
    assert "background: true" in result["extended"]["reason"]
    assert "background: true" not in result["inactive"]["reason"]


@pytest.mark.integration
def test_extension_has_no_runtime_imports():
    # The extension must stay loadable from its read-only mount: no runtime imports.
    imports = re.findall(r"^import .*$", EXTENSION.read_text(), flags=re.M)
    assert imports == ['import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";']
