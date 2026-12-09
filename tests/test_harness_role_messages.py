"""Examples of the text each role actually receives."""

from pathlib import Path

import pytest

from researchrelay.harness.role_messages import _metrics, planner_stop_ack, role_message
from researchrelay.harness.task import Evaluator, Task

EVALUATION = {"valid": True, "passed": True, "score": 0.9616802575, "metrics": {"private": []}}
PATH = "/work/worker_reviewer2/evaluation.json"
LIMITS = {"seconds": 2700, "experiments": 2, "calls": 200}


def test_first_planning_message():
    message = role_message(
        "planner",
        {
            "task": {
                "instructions": "Fit a curve.\nKeep the inputs fixed.",
                "role_instruction": "# Planning guidance\n\nChoose a useful comparison.\n",
                "inputs": {"train": "/inputs/data/train", "query": "/inputs/data/query"},
                "outputs": ["predict.py"],
                "delivery_outputs": ["predict.py"],
            },
            "baseline": {
                "evaluation": {
                    "valid": True, "passed": False, "score": 0.579593,
                    "feedback": "Held-out score below target.",
                },
                "evaluation_path": "/work/baseline-evaluation.json",
            },
            "run_limits": LIMITS,
            "remaining_wall_seconds": 2699,
            "remaining_candidates": 2,
            "remaining_model_calls": 200,
            "available_model_calls": 200,
            "free_worker_slots": 2,
        },
        {},
        initial=True,
    )
    assert (
        message
        == """Task: Fit a curve.
Keep the inputs fixed.

# Planning guidance

Choose a useful comparison.

Inputs: train at /inputs/data/train, query at /inputs/data/query
Required outputs: predict.py

Baseline: Score 0.5796 (valid; goal not met). Held-out score below target. \
Evaluation file: /work/baseline-evaluation.json
Run limits: 45 min, 2 experiments, 200 model calls.
The run ends when the time is up; delivery requires a selection that has passed \
finish review.

While work is running or queued, you can end your turn with a plain message to wait.
Free worker slots: 2.

Decide what to try or investigate next, or make your final selection."""
    )


@pytest.mark.parametrize(("parent", "label"), [(0, "baseline"), (1, "Experiment 1")])
def test_planner_receives_results_and_active_numbers(parent, label):
    message = role_message(
        "planner",
        {
            "completed_experiments": [
                {
                    "number": 2,
                    "evaluation_path": PATH,
                    "review": {"verdict": "approve", "feedback": "Checks passed."},
                }
            ],
            "history": [{"number": 2, "evaluation": {
                **EVALUATION, "reported_metrics": {"r2": 0.9616802575, "rmse": 0.12345},
                "parent": parent, "parent_metrics": {"r2": 0.58, "rmse": 0.42},
            }}],
            "running_experiments": [{"number": 1, "instruction": "Do not repeat this assignment"}],
            "free_worker_slots": 1,
            "remaining_candidates": 0,
            "remaining_wall_seconds": 2423.68,
            "remaining_model_calls": 158,
            "available_model_calls": 158,
            "task": {"instructions": "Already known"},
        },
        {},
        initial=False,
    )
    assert message == (
        "Experiment 2 finished. Score 0.9617 (valid; goal met). "
        "Review: approve. Checks passed.\n"
        f"r2: 0.9617 ({label}: 0.58)\n"
        f"rmse: 0.1235 ({label}: 0.42)\n"
        "Evaluation file: /work/worker_reviewer2/evaluation.json\n"
        "Still running: Experiment 1. Free worker slots: 1. Experiments left: 0. "
        "Time left: 40 min. Model calls left: 158.\n"
        "No experiment slots remain. Decide whether to wait for the remaining results "
        "or record a provisional selection."
    )


def test_metrics_parent_comparison_only_for_scalars():
    evaluation = {
        "parent": 1,
        "reported_metrics": {
            "score": 0.85,
            "count": 4,
            "improved": True,
            "missing": None,
            "verdict": "better",
            "summary": "mean 0.85 (+0.05 vs base)",
            "compact": "0.85",
        },
        "parent_metrics": {
            "score": 0.8,
            "count": 3,
            "improved": False,
            "missing": 0.1,
            "verdict": "worse",
            "summary": "mean 0.80",
            "compact": "mean 0.80",
        },
    }
    assert _metrics(evaluation) == (
        "score: 0.85 (Experiment 1: 0.8)\n"
        "count: 4 (Experiment 1: 3)\n"
        "improved: True (Experiment 1: False)\n"
        "missing: unavailable (Experiment 1: 0.1)\n"
        "verdict: better (Experiment 1: worse)\n"
        "summary: mean 0.85 (+0.05 vs base)\n"
        "compact: 0.85"
    )


def test_scored_candidate_is_reported_before_review():
    result = {"number": 2, "kind": "candidate", "status": "scored", "evaluation_path": PATH}
    request = {
        "completed_experiments": [result], "history": [{**result, "evaluation": EVALUATION}],
    }
    assert role_message("planner", request, {}, initial=False) == (
        "Experiment 2 finished. Score 0.9617 (valid; goal met). "
        "Not reviewed yet.\n"
        f"Evaluation file: {PATH}"
    )
    opening = role_message("planner", request, {}, initial=True)
    assert "Decide what to try or investigate next" not in opening


def test_deferred_stop_ack_names_running_and_queued_experiments():
    response = {"stop": True, "selection": 3}
    request = {
        "running_experiments": [{"number": 2}, {"number": 4, "kind": "study"}],
        "queued_experiments": [{"number": 5, "kind": "study"}],
    }
    assert planner_stop_ack(request, response) == (
        "Recorded Experiment 3 as your provisional selection. Still running: Experiment 2, "
        "Study 4. Queued: Study 5. "
        "The host stops waiting when all admitted experiments finish or when 10% of the run time "
        "remains, whichever comes first. If they finish first, make your final decision then. "
        "Otherwise, the host cancels the remaining experiments and proceeds with this selection."
    )
    assert planner_stop_ack({}, response) == ""
    assert planner_stop_ack(request, {"stop": False}) == ""


@pytest.mark.parametrize("enabled", [False, True])
def test_drained_stop_asks_for_final_decision_even_with_slots_left(enabled):
    task = {"contribution_kinds": {"finding": "Evidence"}} if enabled else {}
    request = {
        "task": task, "remaining_candidates": 1, "planner_deferred_stop": True,
        "running_experiments": [], "queued_experiments": [],
    }
    suffix = " and contribution claims" if enabled else ""
    assert role_message("planner", request, {}, initial=False).endswith(
        "All admitted experiments have finished. Make your final decision: "
        f"confirm or change your selection{suffix}."
    )


def test_no_slots_left_asks_for_selection():
    assert role_message("planner", {"remaining_candidates": 0}, {}, initial=False).endswith(
        "No experiment slots remain. Make your final decision: submit your selection."
    )


def test_deferred_review_outcome_and_blocked_child():
    request = {
        "review_updates": [
            {"number": 1, "status": "accepted", "score_changed": True, "selection": False},
            {
                "number": 2, "status": "not_accepted", "selection": False,
                "feedback": "Check failed.",
            },
            {"number": 4, "status": "not_accepted", "selection": True},
        ],
        "completed_experiments": [{"number": 3, "blocked_by": 2}],
        "history": [{"number": 1, "evaluation": EVALUATION}],
    }
    assert role_message("planner", request, {}, initial=False) == (
        "Experiment 1 was accepted after review. "
        "Updated score 0.9617 (valid; goal met).\n"
        "Experiment 2 could not be accepted after review.\nCheck failed.\n"
        "Experiment 4 could not be accepted after review.\nChoose another candidate for delivery.\n"
        "Experiment 3 did not start because its parent, Experiment 2, could not be accepted."
    )


def test_deferred_review_first_message():
    request = {"number": 2, "deferred": True, "evaluation": EVALUATION, "evaluation_path": PATH}
    assert role_message("experiment_reviewer", request, {}, initial=True) == (
        "Experiment 2 was scored earlier and is now ready for review. "
        "The files are unchanged since scoring.\n"
        f"Score 0.9617 (valid; goal met). Evaluation file: {PATH}\n\n"
        "Review the implementation and saved evidence."
    )


def test_study_messages():
    study = {
        "number": 5, "kind": "study", "question": "Does it work?",
        "instruction": "Run the small check.", "conclusion": "refuted",
        "statement": "The check failed.", "review": {"verdict": "approve", "feedback": "Agreed."},
        "summary_path": "/work/worker_reviewer5/worker-response.json",
        "output_listing": "/work/worker_reviewer5/output: STUDY.md, checks/",
        "workspace": "/work/worker_reviewer5",
        "output_directory": "/work/worker_reviewer5/output",
        "summary": "Saved checks/result.json.",
    }
    assert role_message("planner", {"completed_experiments": [study]}, {}, initial=False) == (
        "Study 5 finished. Question: Does it work?\n"
        "Conclusion: refuted. The check failed.\n"
        "Review: approve. Agreed.\n"
        "Worker summary and evidence paths: /work/worker_reviewer5/worker-response.json\n"
        "Output files: /work/worker_reviewer5/output: STUDY.md, checks/"
    )
    planner = {"completed_experiments": [study]}
    assert role_message("planner", planner, planner, initial=False) == (
        "Study 5 finished; see the earlier result."
    )
    child = {
        "number": 6,
        "parent": 5,
        "parent_kind": "study",
        "parent_output_directory": study["output_directory"],
    }
    assert "Starting source: Study 5 at /work/worker_reviewer5/output" in role_message(
        "worker", child, {}, initial=True
    )
    assert role_message("worker", study, {}, initial=True) == (
        "Study 5.\nQuestion: Does it work?\nHow: Run the small check.\n"
        "Your output directory: /work/worker_reviewer5/output\n"
        "Save evidence others can read. Save any files meant for a follow-up in your output "
        "directory. The task outputs are optional for a study. Saving the full set of "
        "declared output files triggers a locked evaluation on submission."
        "\n\nAnswer the question and submit your conclusion."
    )
    assert role_message("worker", {**study, "repair": {"feedback": "Add the control."}},
                        study, initial=False) == (
        "Study 5 needs a revision.\nReview findings: Add the control.\n"
        "Address the findings and update your conclusion if the evidence warrants it."
    )
    assert role_message("experiment_reviewer", study, {}, initial=True) == (
        "Study 5 is ready for review.\n"
        "This study has no evaluator score. It is judged on whether the evidence answers "
        "the question.\n"
        "Question: Does it work?\nHow: Run the small check.\n"
        "Study workspace: /work/worker_reviewer5\n"
        "Conclusion: refuted. The check failed.\n"
        "Worker summary: Saved checks/result.json.\n"
        "Worker response with evidence paths: /work/worker_reviewer5/worker-response.json\n\n"
        "Check whether the saved evidence supports the stated conclusion."
    )


def test_planner_question():
    message = role_message(
        "planner",
        {
            "mode": "answer_question",
            "experiment": 2,
            "kind": "study",
            "question": "Can I use ridge?\nWhat about the intercept?",
            "instruction": "Already known",
        },
        {},
        initial=False,
    )
    assert (
        message
        == """The worker on Study 2 asks:
Can I use ridge?
What about the intercept?
Answer with the respond tool; your answer is returned to that worker. \
The assignment stays unchanged."""
    )


@pytest.mark.parametrize(
    "generate,finalize,timing,phase",
    [
        (True, False, "before scoring", "development"),
        (False, True, "at delivery if your submission is selected", "delivery"),
        (
            True, True, "before scoring and again at delivery if your submission is selected",
            "development before scoring and delivery when producing the delivery outputs",
        ),
    ],
    ids=["before-scoring", "delivery", "both"],
)
def test_first_worker_message(generate, finalize, timing, phase):
    task = Task(
        "curve", "Fit a curve.", {}, ("predict.py",),
        Evaluator(
            Path("."), ("score.py",),
            generate=("predict.py",) if generate else None,
            finalize=("predict.py",) if finalize else None,
            delivery_inputs={"query": Path("query.csv")},
            parameters={"threshold": 0.95, "center": True},
        ),
        role_instructions={"worker": "# Worker guidance\n\nKeep the row order.\n"},
    )
    delivery_inputs = (
        "\nAt delivery, these inputs are added or replaced: query at /inputs/data/query."
        if finalize else ""
    )
    message = role_message(
        "worker",
        {
            "task": task.public_view("worker"),
            "run_limits": LIMITS,
            "number": 2,
            "instruction": "Fit a polynomial.\nKeep the public interface.",
            "output_directory": "/work/worker_reviewer2/output",
            "parent": 0,
            "parent_output_directory": "/materials/baseline",
            "evaluation": None,
        },
        {},
        initial=True,
        resources="CPUs assigned to this experiment: 2.",
    )
    assert (
        message
        == f"""Task: Fit a curve.

# Worker guidance

Keep the row order.

Required outputs: predict.py

The host runs the task's configured command to produce outputs {timing}.
Your submitted files are read-only at /inputs/candidate, and new outputs go to /work/output.
In the JSON passed to the command, request.phase is {phase}.
The command receives request.parameters = {{"threshold": 0.95, "center": true}}.{delivery_inputs}

CPUs assigned to this experiment: 2.

Experiment 2.
Assignment: Fit a polynomial.
Keep the public interface.
Starting source: baseline at /materials/baseline
Your output directory: /work/worker_reviewer2/output

The host scores your output after submission, and you see that score only if the review sends \
the work back.
Implement the assignment and save the required files."""
    )


def test_worker_repair_message():
    message = role_message(
        "worker",
        {
            "number": 2,
            "instruction": "Fit a polynomial.",
            "evaluation": {**EVALUATION, "feedback": "The score used the public split."},
            "evaluation_path": PATH,
            "repair": {"feedback": "Fix the CSV header.\nKeep the row order."},
        },
        {"instruction": "Fit a polynomial."},
        initial=False,
    )
    assert (
        message
        == """Experiment 2 needs an implementation repair.
Review findings: Fix the CSV header.
Keep the row order.
Score 0.9617 (valid; goal met). The score used the public split. \
Evaluation file: /work/worker_reviewer2/evaluation.json
Repair the implementation in place without changing the hypothesis."""
    )


def test_first_experiment_review_message():
    message = role_message(
        "experiment_reviewer",
        {
            "run_limits": LIMITS,
            "number": 2,
            "instruction": "Fit a polynomial.",
            "parent": 1,
            "parent_output_directory": "/work/worker_reviewer1/output",
            "summary": (
                "Experiment 3 is the matched training source/control; Experiment 1 was replay-only."
            ),
            "workspace": "/work/worker_reviewer2",
            "current_candidate": "/work/worker_reviewer2/output",
            "evaluation": EVALUATION,
            "evaluation_path": PATH,
        },
        {},
        initial=True,
    )
    assert (
        message
        == """Experiment 2 is ready for review.
Assignment: Fit a polynomial.
Parent (starting point of the work): Experiment 1 at /work/worker_reviewer1/output
Candidate: /work/worker_reviewer2/output
Worker response: /work/worker_reviewer2/worker-response.json
Worker summary: Experiment 3 is the matched training source/control; Experiment 1 was replay-only.
Score 0.9617 (valid; goal met). \
Evaluation file: /work/worker_reviewer2/evaluation.json

Review the implementation and saved evidence."""
    )


def test_incremental_experiment_review_message():
    request = {
        "number": 2,
        "incremental": True,
        "summary": "Fixed the header.\nRe-ran the fixture.",
        "instruction": "Fit a polynomial.",
        "prior_findings": {"feedback": "Old reviewer text"},
        "evaluation": {**EVALUATION, "reported_metrics": {"r2": 0.9617}},
        "evaluation_path": PATH,
    }
    changed = role_message(
        "experiment_reviewer",
        request,
        {
            "summary": "Saved predict.py.",
            "evaluation": {**EVALUATION, "score": 0.91, "reported_metrics": {"r2": 0.91}},
        },
        initial=False,
    )
    assert (
        changed
        == """Experiment 2 has been repaired.
Worker summary: Fixed the header.
Re-ran the fixture.
Score 0.9617 (valid; goal met). \
Evaluation file: /work/worker_reviewer2/evaluation.json
r2: 0.9617
Re-check the earlier findings against the repaired files."""
    )
    unchanged = role_message(
        "experiment_reviewer",
        request,
        {"summary": "Saved predict.py.", "evaluation": request["evaluation"]},
        initial=False,
    )
    assert (
        unchanged
        == """Experiment 2 has been repaired.
Worker summary: Fixed the header.
Re-ran the fixture.
Evaluation unchanged.
Re-check the earlier findings against the repaired files."""
    )


def test_finish_review_message():
    message = role_message(
        "finish_reviewer",
        {
            "run_limits": LIMITS,
            "selection": {
                "number": 2,
                "candidate": "/work/worker_reviewer2/output",
                "instruction": "Fit a polynomial.",
                "evaluation": EVALUATION,
            },
            "evaluation_path": PATH,
            "delivery_execution": {
                "kind": "generated",
                "request": "/materials/generation_request/request.json",
            },
        },
        {},
        initial=True,
    )
    assert (
        message
        == """The selected delivery is ready.
Selection: Experiment 2 at /work/worker_reviewer2/output
Assignment: Fit a polynomial.
Score 0.9617 (valid; goal met). \
Evaluation file: /work/worker_reviewer2/evaluation.json
The host generated the delivery to /materials/delivery.
Generation request: /materials/generation_request/request.json

Review the delivery and assess whether it meets the task goal."""
    )


def test_finish_review_message_after_repair():
    execution = {"kind": "generated", "request": "/materials/generation_request/request.json"}
    selected = {
        "number": 2,
        "candidate": "/work/worker_reviewer2/output",
        "instruction": "Fit a polynomial.",
        "evaluation": {**EVALUATION, "reported_metrics": {"r2": 0.9617}},
    }
    request = {
        "selection": selected,
        "evaluation_path": PATH,
        "delivery_execution": execution,
        "repair_round": 1,
        "prior_findings": {"feedback": "Earlier delivery findings"},
    }
    unchanged = role_message(
        "finish_reviewer",
        request,
        {"selection": selected, "delivery_execution": execution},
        initial=False,
    )
    assert (
        unchanged
        == """The repaired delivery is ready.
Evaluation unchanged.
The host generated the delivery to /materials/delivery.
Re-check your earlier findings against the repaired delivery."""
    )
    changed = role_message(
        "finish_reviewer",
        request,
        {
            "selection": {
                **selected,
                "evaluation": {**EVALUATION, "score": 0.91, "reported_metrics": {"r2": 0.91}},
            },
            "delivery_execution": execution,
        },
        initial=False,
    )
    assert (
        changed
        == """The repaired delivery is ready.
Score 0.9617 (valid; goal met). \
Evaluation file: /work/worker_reviewer2/evaluation.json
r2: 0.9617
The host generated the delivery to /materials/delivery.
Re-check your earlier findings against the repaired delivery."""
    )


def test_finish_review_message_lists_evidence_paths():
    request = {
        "selection": {"number": 0, "candidate": "/work/baseline"},
        "rationale_path": "/work/planner/selection-rationale.md",
        "history": [
            {
                "number": 1, "kind": "study", "review": {"verdict": "approve"},
                "claim_evidence": [
                    "/work/worker_reviewer1/worker-response.json",
                    "/work/worker_reviewer1/review.json",
                ],
            },
            {"number": 2, "kind": "candidate", "claim_evidence": ["/work/x.json"]},
        ],
    }
    message = role_message("finish_reviewer", request, {}, initial=True)
    assert (
        "Planner's selection rationale: /work/planner/selection-rationale.md\n"
        "Records of the reviewed experiments:\n"
        "Study 1: /work/worker_reviewer1/worker-response.json, "
        "/work/worker_reviewer1/review.json\n"
    ) in message
    assert "/work/x.json" not in message
    assert "selection-rationale" not in role_message(
        "finish_reviewer", request, request, initial=False
    )
