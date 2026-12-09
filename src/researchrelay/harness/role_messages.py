"""Plain-text messages for the engine's role turns."""

from __future__ import annotations

import json

from .plugins import contributions
from .requests import experiment_label

PLANNER_DEADLINE_FRACTION = 0.10
_DEADLINE_NOTICE = (
    "The run ends when the time is up; delivery requires a selection that has passed "
    "finish review."
)


def _label(label: str, value) -> str:
    return f"{label}: {value}" if value else ""


def _score(evaluation: dict) -> str:
    if not evaluation:
        return ""
    score = evaluation.get("score")
    if not evaluation.get("valid"):
        status = "invalid"
    elif evaluation.get("passed"):
        status = "valid; goal met"
    else:
        status = "valid; goal not met"
    verdict = f"Score {score:.4g} ({status})." if score is not None else f"Evaluation {status}."
    if feedback := evaluation.get("feedback"):
        return f"{verdict} {feedback}"
    return verdict


def _metrics(evaluation: dict) -> str:
    def readable(value) -> str:
        if type(value) in (int, float):
            return f"{value:.4g}"
        return "unavailable" if value is None else str(value)

    def scalar(value) -> bool:
        if value is None or isinstance(value, (bool, int, float)):
            return True
        return isinstance(value, str) and bool(value) and not any(ch.isspace() for ch in value)

    parent = evaluation.get("parent")
    source = experiment_label(parent, evaluation.get("parent_kind")) if parent else "baseline"
    parent_metrics = evaluation.get("parent_metrics", {})
    return _lines(*(
        f"{key}: {readable(value)}"
        + (
            f" ({source}: {readable(parent_metrics[key])})"
            if key in parent_metrics and scalar(value) and scalar(parent_metrics[key])
            else ""
        )
        for key, value in evaluation.get("reported_metrics", {}).items()
    ))


def _evaluation(evaluation: dict | None, path: str | None) -> str:
    evaluation = evaluation or {}
    return _lines(
        " ".join(filter(None, (_score(evaluation), _label("Evaluation file", path)))),
        _metrics(evaluation),
    )


def _review_evaluation(
    evaluation: dict | None,
    previous_evaluation: dict | None,
    path: str | None,
    *,
    initial: bool,
) -> str:
    if not initial and evaluation and evaluation == previous_evaluation:
        return "Evaluation unchanged."
    return _evaluation(evaluation, path)


def _study_evaluation(evaluation: dict | None, path: str | None) -> str:
    if not evaluation:
        return ""
    status = "valid" if evaluation["valid"] else "invalid"
    metrics = _metrics({"reported_metrics": evaluation.get("reported_metrics", {})})
    return _lines(
        f"Locked study evaluation ({status})." + (f" Evaluation file: {path}" if path else ""),
        "Task-reported evidence (including any matched-control comparison):" if metrics else "",
        metrics,
    )


def _study_conclusion(result: dict, *, evaluated: bool) -> str:
    label = (
        "Worker conclusion (written before the locked evaluation)" if evaluated else "Conclusion"
    )
    return f"{label}: {result['conclusion']}. {result['statement']}"


def _source(request: dict) -> str:
    number, path = request.get("parent"), request.get("parent_output_directory")
    if number is None or not path:
        return ""
    label = "baseline" if number == 0 else experiment_label(number, request.get("parent_kind"))
    return f"Starting source: {label} at {path}"


def _lines(*parts: str) -> str:
    return "\n".join(filter(None, parts))


def _input_locations(inputs: dict[str, str]) -> str:
    return ", ".join(f"{key} at {path}" for key, path in inputs.items())


def _generator_context(contract: dict, *, study: bool = False) -> str:
    if not contract:
        return ""
    request = contract["request"]
    before_scoring = "development" in contract["phases"]
    if study and not before_scoring:
        return ""
    at_delivery = not study and "delivery" in contract["phases"]
    if before_scoring and at_delivery:
        timing = "before scoring and again at delivery if your submission is selected"
        phase = "development before scoring and delivery when producing the delivery outputs"
    elif before_scoring:
        timing = "before scoring"
        phase = "development"
    else:
        timing = "at delivery if your submission is selected"
        phase = "delivery"
    lines = [
        f"The host runs the task's configured command to produce outputs {timing}.",
        f"Your submitted files are read-only at {request['candidate']}, "
        "and new outputs go to /work/output.",
        f"In the JSON passed to the command, request.phase is {phase}.",
    ]
    if parameters := request["parameters"]:
        parameters_json = json.dumps(parameters, ensure_ascii=False)
        lines.append(f"The command receives request.parameters = {parameters_json}.")
    if at_delivery and (inputs := contract.get("delivery_inputs")):
        lines.append(
            f"At delivery, these inputs are added or replaced: {_input_locations(inputs)}."
        )
    return _lines(*lines)


def _task_blocks(role: str, request: dict) -> list[str]:
    task = request.get("task", {})
    study = request.get("kind") == "study"
    outputs = task.get("outputs", []) if not study or role == "worker" else []
    delivery = outputs if study else task.get("delivery_outputs", outputs)
    baseline = request.get("baseline") or {}
    limits = request.get("run_limits", {}) if role == "planner" else {}
    inputs = _input_locations(task.get("inputs", {}))
    return [
        _label("Task", task.get("instructions")),
        (task.get("role_instruction") or "").strip(),
        _lines(
            _label("Inputs", inputs),
            _label(
                "Files for optional locked evaluation" if study else "Required outputs",
                ", ".join(outputs),
            ),
            _label("Delivery outputs", ", ".join(delivery)) if delivery != outputs else "",
            _label("Documentation", ", ".join(task.get("documentation_files", []))),
        ),
        _generator_context(task.get("execution_contract", {}), study=study)
        if not study or role == "worker" else "",
        _lines(
            _label(
                "Baseline", _evaluation(baseline.get("evaluation"), baseline.get("evaluation_path"))
            ) if not (study and role == "experiment_reviewer") else "",
            (
                f"Run limits: {limits['seconds'] / 60:.0f} min, "
                f"{limits['experiments']} experiments, {limits['calls']} model calls."
            )
            if limits
            else "",
            _DEADLINE_NOTICE if limits else "",
        ),
    ]


def _pending_experiments(request: dict) -> list[str]:
    labels = (("running_experiments", "Still running"), ("queued_experiments", "Queued"))
    return [
        f"{label}: "
        + ", ".join(experiment_label(item["number"], item.get("kind")) for item in request[key])
        + "."
        for key, label in labels
        if request.get(key)
    ]


def planner_stop_ack(request: dict, response: dict) -> str:
    if response.get("stop") is True and (pending := _pending_experiments(request)):
        number = response["selection"]
        choice = experiment_label(number) if number else "baseline"
        return " ".join((
            f"Recorded {choice} as your provisional selection.",
            *pending,
            "The host stops waiting when all admitted experiments finish or when "
            f"{PLANNER_DEADLINE_FRACTION:.0%} of the run time remains, whichever comes first. "
            "If they finish first, make your final decision then. Otherwise, the host cancels "
            "the remaining experiments and proceeds with this selection.",
        ))
    return ""


def _planning(request: dict, previous: dict, initial: bool) -> list[str]:
    history = {item["number"]: item for item in request.get("history", [])}
    lines = [
        _review_update(item, history.get(item["number"], {}))
        for item in request.get("review_updates", [])
        if item not in previous.get("review_updates", [])
    ]
    reported = {item["number"]: item for item in previous.get("completed_experiments", [])}
    for result in request.get("completed_experiments", []):
        number = result["number"]
        if result == reported.get(number):
            label = experiment_label(number, result.get("kind"))
            lines.append(f"{label} finished; see the earlier result.")
            continue
        if result.get("status") == "cancelled":
            label = experiment_label(number, result.get("kind"))
            lines.append(f"{label} was cancelled by the host for your deferred stop.")
        elif (parent := result.get("blocked_by")) is not None:
            lines.append(_blocked(result, history.get(parent, {}).get("kind")))
        elif result.get("kind") == "study":
            lines.append(_finding(result, history.get(number, {}).get("evaluation")))
        else:
            lines.append(_candidate_result(result, history.get(number, {}).get("evaluation")))
    pending = _pending_experiments(request)
    status = list(pending)
    limits = request.get("run_limits", {}) if initial else {}
    if "free_worker_slots" in request:
        status.append(f"Free worker slots: {request['free_worker_slots']}.")
    if (
        request.get("remaining_candidates") != limits.get("experiments")
        and "remaining_candidates" in request
    ):
        status.append(f"Experiments left: {request['remaining_candidates']}.")
    deadline_notice = request.get("deadline_notice")
    if "remaining_wall_seconds" in request and (
        deadline_notice
        or round(request["remaining_wall_seconds"] / 60) != round(limits.get("seconds", -60) / 60)
    ):
        status.append(f"Time left: {request['remaining_wall_seconds'] / 60:.0f} min.")
        if deadline_notice and not limits:
            status.append(_DEADLINE_NOTICE)
    if "remaining_model_calls" in request:
        if request["remaining_model_calls"] != limits.get("calls"):
            status.append(f"Model calls left: {request['remaining_model_calls']}.")
        available = request.get("available_model_calls", request["remaining_model_calls"])
        if available != request["remaining_model_calls"]:
            status.append(f"Calls available now: {available}.")
    claims = " and contribution claims" if request.get("task", {}).get("contribution_kinds") else ""
    if request.get("planner_deferred_stop") and not pending:
        ask = (
            "All admitted experiments have finished. Make your final decision: "
            f"confirm or change your selection{claims}."
        )
    elif request.get("remaining_candidates") == 0:
        ask = (
            "No experiment slots remain. Decide whether to wait for the remaining results "
            "or record a provisional selection."
            if pending else
            f"No experiment slots remain. Make your final decision: submit your selection{claims}."
        )
    elif initial and not history:
        ask = "Decide what to try or investigate next, or make your final selection."
    else:
        ask = ""
    if initial:
        lines.append(
            "While work is running or queued, you can end your turn with a plain message to wait."
        )
    return [*lines, contributions.planner_text(request, initial=initial), " ".join(status), ask]


def _candidate_result(result: dict, evaluation: dict | None) -> str:
    review = result.get("review", {})
    score = _score(evaluation) if evaluation else (
        f"Score {result['score']:.4g}." if result.get("score") is not None else ""
    )
    verdict = f"Review: {review['verdict']}." if review.get("verdict") else ""
    implementation = result.get("implementation")
    return _lines(
        " ".join(
            filter(
                None,
                (
                    f"{experiment_label(result['number'], result.get('kind'))} finished.",
                    score,
                    "Not reviewed yet." if result.get("status") == "scored" else "",
                    verdict,
                    f"Implementation: {implementation}." if implementation else "",
                    review.get("feedback"),
                ),
            )
        ),
        _metrics(evaluation or {}),
        _label("Evaluation file", result.get("evaluation_path")),
    )


def _review_update(update: dict, result: dict) -> str:
    evaluation = result.get("evaluation")
    label = experiment_label(update["number"], result.get("kind"))
    if update["status"] == "accepted":
        return _lines(
            f"{label} was accepted after review."
            + (
                " Updated " + _score(evaluation or {}).replace("Score ", "score ", 1)
                if update["score_changed"] else ""
            ),
            _metrics(evaluation or {}) if update["score_changed"] else "",
            update.get("feedback") or "",
        )
    return _lines(
        f"{label} could not be accepted after review.",
        update.get("feedback") or "",
        "Choose another candidate for delivery." if update["selection"] else "",
    )


def _blocked(result: dict, parent_kind: str | None) -> str:
    label = experiment_label(result["number"], result.get("kind"))
    parent = experiment_label(result["blocked_by"], parent_kind)
    return f"{label} did not start because its parent, {parent}, could not be accepted."


def _finding(result: dict, evaluation: dict | None) -> str:
    review = result["review"]
    return _lines(
        f"{experiment_label(result['number'], result.get('kind'))} finished. "
        f"Question: {result['question']}",
        _study_conclusion(result, evaluated=bool(evaluation)),
        f"Review: {review['verdict']}. {review['feedback']}".rstrip(),
        _label("Worker summary and evidence paths", result.get("summary_path")),
        _label("Output files", result.get("output_listing")),
        _study_evaluation(evaluation, result.get("evaluation_path")),
    )


def _question(request: dict, previous: dict, initial: bool) -> list[str]:
    return [
        f"The worker on {experiment_label(request['experiment'], request.get('kind'))} asks:",
        request["question"],
        "Answer with the respond tool; your answer is returned to that worker. "
        "The assignment stays unchanged.",
    ]


def _assignment(request: dict) -> list[str]:
    label = "How" if request.get("kind") == "study" else "Assignment"
    return [
        _label(label, request.get("instruction")),
        _source(request),
        _label("Your output directory", request.get("output_directory")),
    ]


def _worker(request: dict, previous: dict, initial: bool) -> list[str]:
    number = request.get("number")
    new_assignment = initial or request.get("instruction") != previous.get("instruction")
    return [
        f"{experiment_label(number, request.get('kind'))}." if number is not None else "",
        *(_assignment(request) if new_assignment else []),
        "Implement the assignment and save the required files.",
    ]


def _study_worker(request: dict, previous: dict, initial: bool) -> list[str]:
    return [
        f"{experiment_label(request['number'], request.get('kind'))}.",
        _label("Question", request["question"]),
        *_assignment(request),
        "Save evidence others can read. Save any files meant for a follow-up in your output "
        "directory. The task outputs are optional for a study. Saving the full set of "
        "declared output files triggers a locked evaluation on submission.",
        "Answer the question and submit your conclusion.",
    ]


def _study_repair(request: dict, previous: dict, initial: bool) -> list[str]:
    feedback = request["repair"].get("feedback")
    return [
        f"{experiment_label(request['number'], request.get('kind'))} needs a revision.",
        *([_label("Question", request["question"]), *_assignment(request)] if initial else []),
        _label("Review findings", feedback)
        if feedback != (previous.get("repair") or {}).get("feedback")
        else "The review findings still apply.",
        "Address the findings and update your conclusion if the evidence warrants it.",
    ]


def _repair(request: dict, previous: dict, initial: bool) -> list[str]:
    feedback = request["repair"].get("feedback")
    already_sent = (previous.get("repair") or {}).get("feedback")
    evaluation = request.get("evaluation") or {}
    return [
        f"{experiment_label(request.get('number', 0), request.get('kind'))} "
        "needs an implementation repair.",
        *(_assignment(request) if initial else []),
        _label("Review findings", feedback)
        if feedback != already_sent
        else "The review findings still apply.",
        _evaluation(evaluation, request.get("evaluation_path")),
        "Repair the implementation in place without changing the hypothesis.",
    ]


def _review_parent(request: dict) -> str:
    number = request.get("parent")
    if number is None:
        return ""
    parent = "baseline" if number == 0 else experiment_label(number, request.get("parent_kind"))
    if path := request.get("parent_output_directory"):
        parent += f" at {path}"
    return f"Parent (starting point of the work): {parent}"


def _review_worker_facts(request: dict, previous: dict) -> str:
    summary = request.get("summary")
    if not summary or summary == previous.get("summary"):
        return ""
    return _label("Worker summary", summary)


def _review(request: dict, previous: dict, initial: bool) -> list[str]:
    incremental = request.get("incremental")
    subject = (
        experiment_label(request["number"], request.get("kind"))
        if "number" in request
        else "The experiment"
    )
    stage = "has been repaired" if incremental else "is ready for review"
    return [
        f"{subject} {stage}.",
        *(
            [
                _label("Assignment", request.get("instruction")),
                _review_parent(request),
                _label("Candidate", request.get("current_candidate")),
                f"Worker response: {workspace}/worker-response.json"
                if (workspace := request.get("workspace"))
                else "",
                _label("Earlier findings", (request.get("prior_findings") or {}).get("feedback")),
            ]
            if initial
            else []
        ),
        _review_worker_facts(request, previous),
        _review_evaluation(
            request.get("evaluation"),
            previous.get("evaluation"),
            request.get("evaluation_path"),
            initial=initial,
        ),
        "Re-check the earlier findings against the repaired files."
        if incremental
        else "Review the implementation and saved evidence.",
    ]


def _deferred_review(request: dict, previous: dict, initial: bool) -> list[str]:
    lines = _review(request, previous, initial)
    if not request.get("incremental"):
        lines[0] = (
            f"{experiment_label(request['number'], request.get('kind'))} "
            "was scored earlier and is now ready for review. "
            "The files are unchanged since scoring."
        )
    return lines


def _study_review(request: dict, previous: dict, initial: bool) -> list[str]:
    incremental = request.get("incremental")
    evaluation = request.get("evaluation")
    return [
        f"{experiment_label(request['number'], request.get('kind'))} "
        + ("has been revised." if incremental else "is ready for review."),
        "" if evaluation else
        "This study has no evaluator score. It is judged on whether the evidence answers "
        "the question.",
        *(
            [
                _label("Question", request["question"]),
                _label("How", request.get("instruction")),
                _review_parent(request),
                _label("Study workspace", request.get("workspace")),
                _label("Earlier findings", (request.get("prior_findings") or {}).get("feedback")),
            ]
            if initial
            else []
        ),
        _study_conclusion(request, evaluated=bool(evaluation)) if (
            evaluation or initial or any(
                request[key] != previous.get(key) for key in ("conclusion", "statement")
            )
        ) else "The conclusion is unchanged.",
        _review_worker_facts(request, previous),
        _label("Worker response with evidence paths", request.get("summary_path")),
        _study_evaluation(evaluation, request.get("evaluation_path")),
        "Check whether the saved evidence supports the stated conclusion.",
    ]


def _finish_evidence(request: dict) -> str:
    reviewed = [
        f"{experiment_label(item['number'], item.get('kind'))}: "
        + ", ".join(item["claim_evidence"])
        for item in request.get("history") or []
        if item and item.get("review") and item.get("claim_evidence")
    ]
    return _lines(
        _label("Planner's selection rationale", request.get("rationale_path")),
        "Records of the reviewed experiments:" if reviewed else "",
        *reviewed,
    )


def _finish(request: dict, previous: dict, initial: bool) -> list[str]:
    if request.get("contribution_correction"):
        review = request["prior_findings"]
        return [
            "The delivery verdict is settled. Review only the corrected contribution claims. "
            f"Keep the delivery verdict ({review['verdict']}) and goal_met "
            f"({str(review['goal_met']).lower()}) unchanged.",
            contributions.finish_text(request),
        ]
    selected = request.get("selection") or {}
    before = previous.get("selection") or {}
    updated = bool(request.get("repair_round"))
    execution = request.get("delivery_execution") or {}
    number = selected.get("number")
    label = experiment_label(number, selected.get("kind")) if number else "Baseline"
    return [
        "The repaired delivery is ready." if updated else "The selected delivery is ready.",
        f"Selection: {label} at {selected['candidate']}"
        if selected.get("candidate")
        and (initial or selected.get("candidate") != before.get("candidate"))
        else "",
        _label("Assignment", selected.get("instruction"))
        if initial and selected.get("number")
        else "",
        _source(selected) if initial else "",
        _review_evaluation(
            selected.get("evaluation"),
            before.get("evaluation"),
            request.get("evaluation_path"),
            initial=initial,
        ),
        _label("Experiment review", (selected.get("review") or {}).get("feedback"))
        if selected.get("review") != before.get("review")
        else "",
        _label("Earlier delivery findings", (request.get("prior_findings") or {}).get("feedback"))
        if initial
        else "",
        (
            "The host generated the delivery"
            if execution.get("kind") == "generated"
            else "The host copied the declared outputs"
        )
        + " to /materials/delivery."
        if execution
        else "",
        _label("Generation request", execution.get("request"))
        if initial
        or execution.get("request") != (previous.get("delivery_execution") or {}).get("request")
        else "",
        _finish_evidence(request) if initial else "",
        _lines(
            "Re-check your earlier findings against the repaired delivery."
            if updated and not initial
            else "Review the delivery and assess whether it meets the task goal.",
            contributions.finish_text(request),
        ),
    ]


def role_message(
    role: str,
    request: dict,
    previous: dict,
    *,
    initial: bool,
    interrupted: bool = False,
    resources: str = "",
    resume_note: str = "",
) -> str:
    """Render the turn without exposing the journal's field names or serialization."""
    if role == "planner" and request.get("mode") == "correct_contributions":
        return contributions.correction_text(request)
    if initial:
        previous = {}
    if role == "planner":
        builder = _question if request.get("mode") == "answer_question" else _planning
    elif role == "worker":
        if request.get("kind") == "study":
            builder = _study_repair if request.get("repair") else _study_worker
        else:
            builder = _repair if request.get("repair") else _worker
    elif role == "experiment_reviewer":
        if request.get("kind") == "study":
            builder = _study_review
        else:
            builder = _deferred_review if request.get("deferred") else _review
    else:
        builder = _finish
    notice = (
        (
            "The run was interrupted; background shell commands stopped. "
            + resume_note
            + "Check existing files for completeness."
        )
        if interrupted
        else ""
    )
    *context, ask = builder(request, previous, initial)
    if role == "worker" or builder is _question:
        if (seconds := request.get("remaining_wall_seconds")) is not None:
            remaining = f"{seconds / 60:.0f} min" if seconds >= 60 else f"{seconds:.0f} s"
            context.append(f"Run time left when this message was sent: {remaining}.")
    if not initial:
        return _lines(notice, *context, ask)
    blocks = _task_blocks(role, request) if builder is not _question else []
    if role == "worker" and request.get("kind") != "study":
        ask = _lines(
            "The host scores your output after submission, and you see that score only if "
            "the review sends the work back.",
            ask,
        )
    return "\n\n".join(filter(None, (notice, *blocks, resources, _lines(*context), ask)))
