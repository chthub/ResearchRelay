"""Opt-in contribution policy, role coordination and evaluator sandbox."""

import json
import shutil
import time
from dataclasses import replace
from pathlib import Path

import pytest
from test_harness_engine import EXAMPLE, FakeEvaluator, ScriptedAgents, run

from researchrelay.common import RelayError
from researchrelay.harness import role_messages
from researchrelay.harness.engine import Harness
from researchrelay.harness.evaluator import EvaluatorRunner
from researchrelay.harness.plugins import contributions as plugin
from researchrelay.harness.runfiles import read_jsonl
from researchrelay.harness.task import Limits, Task, write_json

KINDS = {"finding": "Use actual evidence.\nKeep its limitations.", "improvement": "Above baseline."}
SCORE = {"valid": True, "score": 1.0, "passed": True, "metrics": {"a": {"full": [1]}, "b": 2}}


def claim(number=1, statement="One claim", kind="finding", **extra):
    return {"experiment": number, "kind": kind, "statement": statement, **extra}


def declaration():
    return plugin.Contributions(("python", "assess.py"), KINDS).declaration()


@pytest.fixture
def task_path(tmp_path):
    source = tmp_path / "task"
    shutil.copytree(EXAMPLE.parent, source)
    (source / "evaluator/assess.py").write_text("# task policy\n")
    path = source / "task.json"
    value = json.loads(path.read_text())
    # The fixture has a deliberately wrong supplied answer. Use it as the comparison.
    value["baseline"] = "baseline"
    (source / "baseline").mkdir(exist_ok=True)
    (source / "baseline/answer.txt").write_text("41\n")
    write_json(path, value)
    return path


def enable(path, value):
    write_json(path, {**json.loads(path.read_text()), "contributions": value})


def test_optional_locked_declaration_and_first_planner_text(task_path):
    task = Task.load(task_path)
    assert task.contributions is None and "contributions" not in task.evaluation_contract()
    assert "contribution_kinds" not in task.public_view("planner")
    enable(task_path, declaration())
    task = Task.load(task_path)
    contract = task.evaluation_contract()
    assert contract["contributions"] == declaration()
    assert "contribution_kinds" not in task.public_view("worker")
    request = {"task": task.public_view("planner")}
    first = role_messages.role_message("planner", request, {}, initial=True)
    assert (
        "Contribution kinds for this task (claims can be about any experiment in the run, "
        "regardless of the selection):\n- finding: Use actual evidence.\nKeep its limitations."
    ) in first
    assert "- improvement: Above baseline." in first
    assert "Contribution kinds" not in role_messages.role_message(
        "planner", request, request, initial=False
    )
    (task.evaluator.directory / "assess.py").write_text("# different policy\n")
    assert contract["directory_sha256"] != task.evaluation_contract()["directory_sha256"]


@pytest.mark.parametrize(
    ("value", "error"),
    [
        (None, "command and kinds"),
        (declaration() | {"command": "python assess.py"}, "argv"),
        (declaration() | {"command": ["python", "missing.py"]}, "missing.py"),
        (declaration() | {"kinds": []}, "nonempty list"),
        (declaration() | {"kinds": declaration()["kinds"] * 2}, "Duplicate"),
    ],
)
def test_invalid_declaration(task_path, value, error):
    enable(task_path, value)
    with pytest.raises(RelayError, match=error):
        Task.load(task_path)


@pytest.mark.parametrize(
    ("claims", "error"),
    [
        (None, "list"),
        ([claim(2)], "missing experiment"),
        ([claim(kind="unknown")], "undeclared"),
        ([claim(versus=True)], "missing comparison"),
        ([claim(statement=" ")], "nonempty"),
    ],
)
def test_stop_claim_validation(claims, error):
    with pytest.raises(RelayError, match=error):
        plugin.validate_claims(claims, KINDS, [{"number": 1}], {"number": 0})
    with pytest.raises(RelayError, match="task that declares"):
        plugin.validate_plan({"stop": True, "contributions": []}, {})


def test_full_request_and_host_cost(tmp_path):
    def event(event_type, second, **fields):
        return {
            "type": event_type,
            "experiment": 1,
            **fields,
            "timestamp": f"2026-08-01T00:00:{second:02}+00:00",
        }

    def model_event(phase, second, **data):
        return event(
            "model_request",
            second,
            role="worker",
            instance="worker_reviewer1-worker",
            data={"phase": phase, "instance_id": "worker_1", "call_id": "a", **data},
        )

    events = [
        event("worker_start", 0, attempt=0),
        model_event("start", 1),
        model_event("end", 2, usage={}, cost={"total": 0.25}),
        event("worker_end", 4, attempt=0),
    ]
    source = tmp_path / "source"
    source.mkdir()
    (source / "events.jsonl").write_text("\n".join(map(json.dumps, events)))
    continued = tmp_path / "continued"
    directory = continued / "gpu-jobs/fixture"
    directory.mkdir(parents=True)
    write_json(continued / "state.json", {"continuation": {"source": str(source)}})
    write_json(directory / "record.json", {"experiment": 1, "gpus": 2, "started": 1, "ended": 4})
    baseline = {"evaluation": {**SCORE, "score": 0.1}}
    history = [
        {"number": 1, "kind": "candidate", "parent": 0, "status": "accepted", "evaluation": SCORE},
        {"number": 2, "kind": "study", "parent": 0, "status": "accepted", "conclusion": "refuted"},
    ]
    claims = [claim(1, versus=0)]
    request = plugin.assessment_request(continued, claims, history, baseline, {"number": 1})
    assert request == {
        "claims": claims,
        "baseline": baseline["evaluation"],
        "selection": 1,
        "experiments": [
            {
                **history[0],
                "conclusion": None,
                "cost": {
                    "gpu_seconds": 6,
                    "gpu_job_count": 1,
                    "worker_wall_seconds": 4,
                    "model_calls": 1,
                    "model_cost_usd": 0.25,
                },
            },
            {
                **history[1],
                "evaluation": None,
                "cost": {"gpu_seconds": 0, "gpu_job_count": 0, "worker_wall_seconds": 0},
            },
        ],
    }


class AssessingEvaluator(FakeEvaluator):
    def __init__(self, effect):
        super().__init__()
        self.requests = []
        self.effect = effect

    def assess_contributions(self, request, selection):
        assert selection["number"] == request["selection"] == 0
        self.requests.append(request)
        return self.effect(request["claims"])


def verdicts(*values):
    return {
        "verdicts": [
            {"index": i, "verdict": value, "reason": f"Command: {value}"}
            for i, value in enumerate(values)
        ]
    }


class ClaimAgents(ScriptedAgents):
    def __init__(self, claims, correction, *, reviews=()):
        super().__init__(
            reviews=reviews,
            proposals=(
                {
                    "stop": False,
                    "experiments": [{"instruction": "Candidate", "kind": "candidate", "parent": 0}],
                },
                {"stop": True, "experiments": [], "selection": 0, "contributions": claims},
                {"contributions": correction},
            ),
        )

    def reply(self, role, request, **kwargs):
        response = super().reply(role, request, **kwargs)
        if role == "finish_reviewer":
            if request.get("contribution_correction"):
                response["verdict"] = "revise"  # Claim re-check cannot reopen delivery.
            pending = [
                item
                for item in request.get("contributions", [])
                if item["status"] in {"checked", "needs_review"}
            ]
            if pending:
                response["contribution_verdicts"] = [
                    {
                        "index": row["index"],
                        "verdict": "rejected"
                        if row["status"] == "needs_review"
                        or row["statement"] == "Every cohort improved"
                        else "accepted",
                        "feedback": {
                            "Every cohort improved": "Cut the claim about unseen cohorts.",
                            "A study finding": "Study evidence is insufficient.",
                        }.get(row["statement"], "The statement stays within the checked fact."),
                    }
                    for row in pending
                ]
        return response


@pytest.mark.parametrize("repeat_standing_claims", [False, True])
def test_stop_review_assessment_correction_and_finish(tmp_path, task_path, repeat_standing_claims):
    enable(task_path, declaration())
    claims = [
        claim(statement=s)
        for s in (
            "Highest development score",
            "Every cohort improved",
            "Bad comparator",
            "A study finding",
        )
    ]
    replacement = claim(statement="The development score improved")
    corrected = [*claims[:1], replacement, claims[-1]] if repeat_standing_claims else [replacement]
    agents = ClaimAgents(claims, corrected)
    evaluator = AssessingEvaluator(
        lambda rows: verdicts(
            *(
                {
                    "Highest development score": "accepted",
                    "Every cohort improved": "accepted",
                    "Bad comparator": "rejected",
                    "A study finding": "needs_review",
                    "The development score improved": "accepted",
                }[row["statement"]]
                for row in rows
            )
        )
    )
    result, _, _, root = run(
        tmp_path, task=Task.load(task_path), agents=agents, evaluator=evaluator
    )
    assert result["status"] == "completed" and result["selection"]["number"] == 0, result
    assert [request["claims"] for request in evaluator.requests] == [claims, [replacement]]
    assert all(r["experiments"][0]["status"] == "accepted" for r in evaluator.requests)
    assert len(agents.calls["experiment_reviewer"]) == 1
    assert len(agents.calls["planner"]) == 3
    correction = agents.calls["planner"][-1]["request"]
    assert correction["mode"] == "correct_contributions"
    correction_text = role_messages.role_message("planner", correction, {}, initial=False)
    assert [r["index"] for r in correction["rejected_contributions"]] == [1, 2]
    assert "Statement: Every cohort improved" in correction_text
    assert "Checked: Command: accepted" in correction_text
    assert "Reviewer feedback: Cut the claim about unseen cohorts." in correction_text
    first, second = [call["request"] for call in agents.calls["finish_reviewer"]]
    finish_text = role_messages.role_message("finish_reviewer", first, {}, initial=True)
    assert "judge only whether the statement goes beyond the checked fact" in finish_text
    assert "Judge each needs_review claim from the saved evidence." in finish_text
    assert (
        "Evidence: Experiment 1: /work/worker_reviewer1/worker-response.json, "
        "/work/worker_reviewer1/review.json, /work/worker_reviewer1/evaluation.json."
        in finish_text
    )
    assert finish_text.endswith(
        "Give verdicts for claims [0], [1], [3]; the others are already decided."
    )
    assert [r["status"] for r in first["contributions"]] == [
        "checked",
        "checked",
        "rejected",
        "needs_review",
    ]
    assert [r["status"] for r in second["contributions"]] == ["accepted", "rejected", "checked"]
    assert second["contribution_correction"] is True
    assert [r["status"] for r in result["contributions"]] == ["accepted", "rejected", "accepted"]
    assert result["contributions"][1]["checked"] == "Study evidence is insufficient."
    assert result["contributions"][2]["checked"] == "Command: accepted"
    assert result["contributions"][2]["statement"] == replacement["statement"]
    assert all(r["decided_by"] == "reviewer" for r in result["contributions"])
    events = [event for _, event in read_jsonl(root / "events.jsonl")]
    assert (
        next(e for e in events if e.get("phase") == "contributions_assessed")["contributions"]
        == (first["contributions"])
    )
    assert [e for e in events if e.get("phase") == "contributions_reviewed"][-1][
        "contributions"
    ] == (result["contributions"])
    assert [
        (event["trigger"], event["experiment"])
        for event in events
        if event["type"] == "review_start"
    ] == [("contribution", 1)]
    assert [
        event["type"] for event in events if event["type"].startswith("contribution_assessment")
    ] == [
        "contribution_assessment_start",
        "contribution_assessment_end",
        "contribution_assessment_start",
        "contribution_assessment_end",
    ]


@pytest.mark.parametrize("answer", [43, 44], ids=["updated-fact", "rejected-claim"])
def test_finish_repair_reassesses_referenced_contributions(tmp_path, task_path, answer):
    enable(task_path, declaration())
    unaffected = claim(2, "At least as good as the baseline", versus=0)
    subject = claim(1, "At least as good as the baseline", versus=0)
    comparator = claim(2, "At least as good as Experiment 1", versus=1)
    agents = ClaimAgents(
        [unaffected, subject, comparator], [],
        reviews=("approve", "approve", "revise", "approve", "approve"),
    )
    agents.answers = iter((42, 42, answer))
    agents.proposals[0]["experiments"].append(
        {"instruction": "Comparator", "kind": "candidate", "parent": 0}
    )
    agents.proposals[1]["selection"] = 1

    class RepairEvaluator(FakeEvaluator):
        def __init__(self):
            super().__init__()
            self.requests: list[dict] = []

        def evaluate(self, candidate, *, experiment):
            evaluation = super().evaluate(candidate, experiment=experiment)
            return replace(evaluation, execution=f"execution_{len(self.evaluated)}")

        def assess_contributions(self, request, selection):
            self.requests.append(request)
            scores = {
                item["number"]: item["evaluation"]["score"] for item in request["experiments"]
            }
            scores[0] = request["baseline"]["score"]
            rows = []
            for index, row in enumerate(request["claims"]):
                score, versus = scores[row["experiment"]], scores[row["versus"]]
                rows.append({
                    "index": index,
                    "verdict": "accepted" if score >= versus else "rejected",
                    "reason": f"Development score {score} vs. {versus} (gain {score - versus}).",
                })
            return {"verdicts": rows}

    evaluator = RepairEvaluator()
    result, _, _, _ = run(
        tmp_path, task=Task.load(task_path), agents=agents, evaluator=evaluator, candidates=2,
    )
    assert result["status"] == "completed", result
    assert len(agents.calls["planner"]) == 2  # No correction round after repair.
    assert [r["claims"] for r in evaluator.requests] == [
        [unaffected, subject, comparator], [subject, comparator],
    ]
    first, second = [call["request"] for call in agents.calls["finish_reviewer"]]
    assert first["contributions"][1]["checked_attempts"] == {"1": "execution_2", "0": "execution_1"}
    rows = second["contributions"]
    assert [row["index"] for row in rows] == [0, 1, 2]
    assert rows[0] == result["contributions"][0]
    assert rows[0]["status"] == "accepted"
    assert rows[0]["checked"] == first["contributions"][0]["checked"]
    assert rows[1]["checked_attempts"] == {"1": "execution_4", "0": "execution_1"}
    assert rows[2]["checked_attempts"] == {"2": "execution_3", "1": "execution_4"}
    assert rows[1]["checked"] == (
        f"Development score {42 - answer} vs. -1 (gain {43 - answer})."
    )
    assert rows[1]["status"] == ("checked" if answer == 43 else "rejected")
    assert [row["status"] for row in result["contributions"]] == [
        "accepted", "accepted" if answer == 43 else "rejected", "accepted",
    ]


def test_nonaccepted_candidate_cannot_carry_a_claim(tmp_path, task_path):
    enable(task_path, declaration())
    row = claim()
    agents = ClaimAgents([row], [row], reviews=("revise", "approve"))
    evaluator = AssessingEvaluator(lambda _: verdicts("accepted"))
    result, _, _, _ = run(
        tmp_path, retries=0, task=Task.load(task_path), agents=agents, evaluator=evaluator
    )
    assert result["status"] == "completed", result
    (record,) = result["contributions"]
    assert record["status"] == "rejected" and record["decided_by"] == "experiment_reviewer"
    assert "Correct the implementation" in record["checked"]
    assert len(evaluator.requests) == 1  # Unchanged claim reuses its verdict.


def test_finish_checks_only_pending_claim_indices():
    request = {
        "contributions": [
            {"index": 2, "status": "needs_review"},
            {"index": 3, "status": "checked"},
            {"index": 1, "status": "accepted"},
        ]
    }
    vote = {"index": 2, "verdict": "accepted", "feedback": "Matched the evidence"}
    plugin.validate_finish({"contribution_verdicts": [vote, vote | {"index": 3}]}, request)
    with pytest.raises(RelayError, match="Missing verdicts"):
        plugin.validate_finish({"contribution_verdicts": []}, request)
    with pytest.raises(
        RelayError,
        match=r"Give verdicts only for the claims marked checked or needs_review: \[2, 3\]",
    ):
        plugin.validate_finish({"contribution_verdicts": [vote | {"index": 1}]}, request)
    with pytest.raises(RelayError, match="Omit contribution_verdicts"):
        plugin.validate_finish({"contribution_verdicts": [vote]}, {})


def test_finish_message_links_both_experiment_workspaces_and_says_if_no_vote_is_needed():
    request = {
        "history": [
            {"number": 1, "kind": "candidate", "candidate": "/work/worker_reviewer1/output"},
            {"number": 2, "kind": "study", "candidate": "/work/worker_reviewer2/output"},
        ],
        "contributions": [
            {
                **claim(2, versus=1),
                "index": 0,
                "status": "accepted",
                "decided_by": "command",
                "checked": "Measured",
            },
        ],
    }
    message = role_messages.role_message("finish_reviewer", request, {}, initial=True)
    assert message.endswith(
        "Evidence: Study 2 at /work/worker_reviewer2; "
        "Experiment 1 at /work/worker_reviewer1.\n"
        "No claim needs your verdict."
    )
    assert plugin.finish_text({"contributions": []}) == "No claim needs your verdict."
    assert plugin.finish_text({}) == ""


def test_pending_claim_links_only_existing_evidence_for_subject_and_comparator(tmp_path, task_path):
    root = tmp_path / "run"
    history = []
    for number, kind in ((1, "candidate"), (2, "study")):
        workspace = root / "work" / f"worker_reviewer{number}"
        (workspace / "output").mkdir(parents=True)
        write_json(workspace / "worker-response.json", {"summary": "Evidence saved."})
        write_json(workspace / "review.json", {"verdict": "approve"})
        if kind == "candidate":
            write_json(workspace / "evaluation.json", SCORE)
        history.append({"number": number, "kind": kind, "candidate": str(workspace / "output")})
    harness = Harness(
        Task.load(task_path), root, agents=ScriptedAgents(), evaluator=FakeEvaluator(),
        limits=Limits(), deadline=time.monotonic() + 30,
    )
    request, _ = harness._prepare("finish_reviewer", {
        "history": history,
        "contributions": [{
            **claim(2, versus=1), "index": 0, "status": "needs_review", "checked": None,
        }],
    })
    assert (
        "Evidence: Study 2: /work/worker_reviewer2/worker-response.json, "
        "/work/worker_reviewer2/review.json; Experiment 1: "
        "/work/worker_reviewer1/worker-response.json, /work/worker_reviewer1/review.json, "
        "/work/worker_reviewer1/evaluation.json."
    ) in plugin.finish_text(request)


@pytest.mark.integration
@pytest.mark.parametrize("scenario", ["accepted", "crash", "malformed"])
def test_real_scorer_sandbox_and_failed_assessment_preserves_delivery(
    tmp_path, task_path, scenario
):
    enable(task_path, declaration())
    task = Task.load(task_path)
    body = {
        "accepted": 'result.write_text(json.dumps({"verdicts": ['
        '{"index": 0, "verdict": "accepted", "reason": "Real sandbox"}]}))',
        "crash": "raise SystemExit(7)",
        "malformed": 'result.write_text("not json")',
    }[scenario]
    (task.evaluator.directory / "assess.py").write_text(
        """import json, sys
from pathlib import Path
request, result = map(Path, sys.argv[1:])
payload = json.loads(request.read_text())
assert Path.cwd() == Path('/inputs/evaluator')
assert not Path('/work/worker_reviewer1').exists()
assert not Path('/pi').exists()
assert Path(payload['private_inputs']['expected']).is_file()
assert payload['selection'] == 0 and payload['baseline']['valid'] is True
assert payload['experiments'][0]['evaluation']['score'] > payload['baseline']['score']
"""
        + body
    )
    evaluator = EvaluatorRunner(
        task,
        tmp_path / "run/evaluations",
        runtime_env=Path(__file__).parents[1] / ".venv",
        cpus=1,
        deadline=time.monotonic() + 30,
    )
    agents = ClaimAgents([claim(kind="improvement", versus=0)], [])
    result, _, _, root = run(tmp_path, task=task, evaluator=evaluator, agents=agents)
    assert result["status"] == "completed" and result["selection"]["number"] == 0, result
    assert (root / "delivery/answer.txt").read_text().strip() == "41"
    records = json.loads((root / "result.json").read_text())["contributions"]
    status = "accepted" if scenario == "accepted" else "not_assessed"
    assert records[0]["status"] == status, records
    (event,) = [
        event
        for _, event in read_jsonl(root / "events.jsonl")
        if event["type"] == "contribution_assessment_end"
    ]
    if scenario == "accepted":
        assert event["status"] == "ok" and "contributions_error" not in result
        assert records[0]["checked_attempts"] == {
            str(event["experiment"]): event["execution"]
            for _, event in read_jsonl(root / "events.jsonl")
            if event["type"] == "scoring_end"
        }
    else:
        assert event["status"] == "error" and event["error"] == result["contributions_error"]
        assert (
            "exit=7" if scenario == "crash" else "Invalid contribution assessment result"
        ) in event["error"]
