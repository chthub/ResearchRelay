"""Task-side row-equality labels and reviewer execution are separate from text claims."""

import json

import pytest
from test_closeout_plugins import load, put
from test_harness_closeout import jsonl, session
from test_spatial_closeout_plugins import score_candidate


def test_outcomes_exact_rows_pending_and_declarations(tmp_path):
    run = tmp_path / "run"
    base = score_candidate(0)
    same = score_candidate(1)
    change = score_candidate(2)
    change["evaluation"]["metrics"]["rows"][0]["raw"]["de_score"] = 123
    # Aggregate scores coincide; a changed row must still be scored_change.
    change["summary"] = "Repair does not consume a new experiment"
    unknown = score_candidate(3)
    unknown["instruction"] = "Unresolved parent"
    put(
        run / "state.json",
        {
            "baseline": base,
            "history": [same, change, unknown],
            "pending_experiments": [{"number": 4}],
        },
    )
    report = {
        "experiments": [
            {"number": 1, "parent": "unknown", "resolved_parent": 0},
            {"number": 2, "parent": 0},
            {"number": 3, "parent": "unknown"},
        ]
    }
    result = load("examples/vec/role_evidence.py").outcomes(run, report)
    assert result["counts"] == {
        "same_as_parent": 1,
        "scored_change": 1,
        "unscored": 1,
        "unavailable": 1,
    }
    assert result["experiment_denominator"] == 4
    assert result["experiments"][1]["declared"]["summary"] == change["summary"]
    assert "repair" not in result["experiments"][1]


def test_vec_public_entry_adds_labels_for_t1(tmp_path):
    run, out = tmp_path / "run", tmp_path / "out"
    out.mkdir()
    row = {
        "replicate_id": "a",
        "training_seed": 1,
        "generation_seed": 2,
        "scorer_seed": 3,
        "metric": 5,
    }
    base = {"number": 0, "accepted": True, "evaluation": {"score": 5, "metrics": {"rows": [row]}}}
    candidate = {
        **base,
        "number": 1,
        "instruction": "Exact parent/source: copy /materials/baseline; "
        "reference /work/worker_reviewer3/output/predict.py.",
    }
    put(run / "result.json", {"task": "vec_t1", "baseline": base, "history": [candidate]})
    report = load("examples/vec/vec_audit.py").audit(run, out)
    assert report["experiment_outcomes"]["counts"]["same_as_parent"] == 1
    assert report["reviewer_execution"]["status"] == "unavailable"


def test_reviewer_execution_excludes_inspection_and_resolves_parent(tmp_path):
    run = tmp_path / "run"
    commands = [
        "cat /work/worker_reviewer1/output/predict.py",
        "diff /materials/baseline/predict.py /work/worker_reviewer1/output/predict.py",
        "python3 -m pyright output/predict.py",
        "python3 -m py_compile output/predict.py",
        "cd /work/worker_reviewer1/output && python3 predict.py request.json /tmp/out",
        "cd /materials/baseline && python3 predict.py request.json /tmp/out",
        "cd /work/worker_reviewer1/checks\npython3 ../output/predict.py req.json /tmp/out",
        "cd /work/worker_reviewer2/output && python3 predict.py req.json /tmp/parent",
        "python3 - <<'PY'\n"
        "subprocess.run([sys.executable, '/materials/baseline/predict.py', req, out])\nPY",
        "cd /work/worker_reviewer1 && python3 checks/check_abi.py",
        "cd /work/worker_reviewer1 && python3 output/other_candidate.py req out",
    ]
    agent = run / "agents/reviewer"
    put(agent / "host/role.json", {"role": "experiment_reviewer"})
    put(agent / "host/request.json", {"number": 1, "workspace": "/work/worker_reviewer1"})
    jsonl(
        agent / "logs/trajectory.jsonl",
        [
            {
                "type": "tool_execution_start",
                "toolName": "bash",
                "toolCallId": str(i),
                "args": {"command": command},
            }
            for i, command in enumerate(commands)
        ],
    )
    script = run / "work/worker_reviewer1/checks/check_abi.py"
    script.parent.mkdir(parents=True)
    script.write_text(
        'HERE = Path(__file__).resolve().parent\nOUT = HERE.parent / "output"\n'
        'subprocess.run([sys.executable, str(OUT / "predict.py"), req, out])\n'
    )
    plugin = load("examples/vec/role_evidence.py")
    result = plugin.executions(run, {})
    assert result["executing_experiments"] == [1]
    assert result["candidate_experiments"] == [1]
    assert result["executing_session_count"] == 1
    evidence = result["evidence"]
    assert len(evidence) == 6
    assert {e["target_kind"] for e in evidence} == {"candidate", "baseline", "parent"}
    assert {e["line"] for e in evidence} == set(range(5, 11))
    expanded = plugin.executions(
        run, {"prediction_script_patterns": [r"(?:^|/)(?:predict|other_candidate)\.py$"]}
    )
    assert len(expanded["evidence"]) == 7


@pytest.mark.parametrize(
    ("source", "targets"),
    [
        ("from predict import score; score()", ["/work/worker_reviewer1/output/predict.py"]),
        ("import predict; predict.score()", ["/work/worker_reviewer1/output/predict.py"]),
        (
            "import importlib; importlib.import_module('predict').score()",
            ["/work/worker_reviewer1/output/predict.py"],
        ),
        (
            "import sys; sys.path.insert(0, '/materials/baseline'); from predict import score",
            ["/materials/baseline/predict.py"],
        ),
        (
            "import importlib.util\n"
            "spec = importlib.util.spec_from_file_location('c', '../checks/parent3_predict.py')\n"
            "m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)\n",
            ["/work/worker_reviewer1/checks/parent3_predict.py"],
        ),
        ("import json; print(json.load(open('result.json')))", []),
        ("import ast; ast.parse(open('predict.py').read())", []),
        ("import py_compile; py_compile.compile('predict.py')", []),
        (
            "import importlib.util\n"
            "spec = importlib.util.spec_from_file_location('c', 'predict.py')\n",
            [],
        ),
    ],
)
def test_python_import_targets(source, targets):
    plugin = load("examples/vec/role_evidence.py")
    assert plugin._python_imports(source, "/work/worker_reviewer1/output") == targets


@pytest.mark.parametrize(
    "command",
    [
        "grep \"python3 -c 'from predict import score'\" checks/unit.py",
        "echo 'python3 predict.py req out'",
        "cat <<'PY'\nfrom predict import score\npython3 predict.py req out\nPY",
    ],
)
def test_read_only_shell_text_is_not_execution(command):
    plugin = load("examples/vec/role_evidence.py")
    shell, blocks = plugin._python_blocks(command)
    assert blocks == []
    assert list(plugin.SHELL_SCRIPT.finditer(shell)) == []


def test_unit_script_imports_and_read_only_commands(tmp_path):
    run = tmp_path / "run"
    root = "/work/worker_reviewer1"
    commands = [
        f"cat {root}/output/predict.py",
        f"sed -n '1,80p' {root}/checks/unit.py",
        f"grep 'python3 predict.py' {root}/checks/unit.py",
        f"diff {root}/output/predict.py /materials/baseline/predict.py",
        f"sha256sum {root}/output/predict.py",
        f"python3 -m py_compile {root}/output/predict.py",
        f"cd {root}/output && python3 -c \"import json; json.load(open('scores.json'))\"",
        "cat <<'PY'\npython3 /materials/baseline/predict.py req out\nPY",
        "python3 - <<'PY'\n"
        "print(\"subprocess.run([sys.executable, '/materials/baseline/predict.py'])\")\nPY",
        f"cd {root}/checks && python3 compare_logs.py",
        f"cd {root}/checks && timeout 600 python3 unit.py",
        f"cd {root}/output && python3 -c 'from predict import score; score()'",
        f"cd {root}/checks && python3 - <<'PY'\n"
        "import importlib.util\n"
        "def load(name, path):\n"
        "    s = importlib.util.spec_from_file_location(name, path)\n"
        "    m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m\n"
        "cand = load('cand', '../output/predict.py')\n"
        "parent = load('parent', 'parent3_predict.py')\nPY",
    ]
    checks = run / "work/worker_reviewer1/checks"
    checks.mkdir(parents=True)
    (checks / "unit.py").write_text(
        "from pathlib import Path\nimport importlib.util\n"
        "HERE = Path(__file__).resolve().parent\n"
        "def load(name, path):\n"
        "    s = importlib.util.spec_from_file_location(name, path)\n"
        "    m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m\n"
        "cand = load('cand', HERE.parent / 'output' / 'predict.py')\n"
        "parent = load('parent', HERE / 'parent_snapshot' / 'predict.py')\n"
        "cand.score(); parent.score()\n"
    )
    (checks / "compare_logs.py").write_text(
        "import json\n# Compare only saved evidence about predict.py\n"
        "print(json.load(open('candidate.json')) == json.load(open('parent.json')))\n"
    )
    agent = run / "agents/reviewer"
    put(agent / "host/role.json", {"role": "experiment_reviewer"})
    put(agent / "host/request.json", {"number": 1, "workspace": root})
    jsonl(
        agent / "logs/trajectory.jsonl",
        [
            {
                "type": "tool_execution_start",
                "toolName": "bash",
                "toolCallId": str(i),
                "args": {"command": command},
            }
            for i, command in enumerate(commands)
        ],
    )
    result = load("examples/vec/role_evidence.py").executions(run, {})
    assert result["executing_experiments"] == [1]
    evidence = result["evidence"]
    assert {e["line"] for e in evidence} == {11, 12, 13}
    assert {e["target_kind"] for e in evidence} == {"candidate", "parent"}
    assert {e["match"] for e in evidence} == {"indirect_import", "python_import"}
    assert len(evidence) == 5
    assert all(e["arguments"]["command"] == commands[e["line"] - 1] for e in evidence)


@pytest.mark.parametrize(
    ("instruction", "expected"),
    [
        (
            "Exact parent/source: /work/worker_reviewer11/output/predict.py; "
            "original reference /work/worker_reviewer3/output/predict.py.",
            11,
        ),
        (
            "Exact parent/source: copy /work/worker_reviewer11/output/predict.py. "
            "Exact global-Q component source: /work/worker_reviewer3/output/predict.py.",
            11,
        ),
        (
            "Reference exact parent3 /work/worker_reviewer3/output. "
            "Exact implementation parent/source: copy /work/worker_reviewer11/output/predict.py.",
            11,
        ),
        ("Exact parent11. Reference /work/worker_reviewer3/output.", 11),
        ("Exact parent files: copy /materials/baseline", 0),
        ("Compare /work/worker_reviewer11/output and /work/worker_reviewer3/output", "unknown"),
    ],
)
def test_t1_exact_parent_source_and_reference(instruction, expected):
    assert load("examples/vec/t1_audit.py").parent(instruction) == expected


def test_baseline_only_native_fallback_and_missing_duration(tmp_path):
    run = tmp_path / "run"
    session(
        run / "sessions/worker_reviewer1/reviewer.jsonl",
        [
            {
                "id": "call",
                "message": {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "toolCall",
                            "name": "bash",
                            "arguments": {
                                "command": "cd /materials/baseline && python3 predict.py req out"
                            },
                        }
                    ],
                },
            }
        ],
    )
    result = load("examples/vec/role_evidence.py").executions(run, {})
    assert result["baseline_only_experiments"] == [1]
    assert result["experiment_reviewer_denominator"] == 1
    assert json.dumps(result)
