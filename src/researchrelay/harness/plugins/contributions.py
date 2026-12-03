"""Optional, task-owned assessment of claims about completed experiments."""

from __future__ import annotations

from collections import Counter, defaultdict, deque
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from ...common import RelayError
from ..events import seconds, span
from ..runfiles import UsageCollector, lineage_runs, read_json, read_jsonl


@dataclass(frozen=True)
class Contributions:
    command: tuple[str, ...]
    kinds: dict[str, str]

    @classmethod
    def parse(cls, value: object, directory: Path) -> Contributions:
        if not isinstance(value, dict) or set(value) != {"command", "kinds"}:
            raise RelayError("contributions must contain command and kinds")
        argv = value["command"]
        if (
            not isinstance(argv, list)
            or not argv
            or any(not isinstance(arg, str) or not arg.strip() or "\0" in arg for arg in argv)
        ):
            raise RelayError("contributions.command must be a nonempty argv list")
        kinds = {}
        if not isinstance(value["kinds"], list) or not value["kinds"]:
            raise RelayError("contributions.kinds must be a nonempty list")
        for kind in value["kinds"]:
            if (
                not isinstance(kind, dict)
                or set(kind) != {"name", "description"}
                or any(not isinstance(text, str) or not text.strip() for text in kind.values())
            ):
                raise RelayError("Each contribution kind needs a nonempty name and description")
            name = kind["name"]
            if name in kinds:
                raise RelayError(f"Duplicate contribution kind: {name}")
            kinds[name] = kind["description"]
        # An executable in the evaluator directory, or an interpreter followed by a script.
        executable = _evaluator_file(directory, argv[0])
        if executable is None:
            script = next((arg for arg in argv[1:] if not arg.startswith("-")), argv[0])
            if _evaluator_file(directory, script) is None:
                raise RelayError(f"Missing contributions command file in {directory}: {script}")
        return cls(tuple(argv), kinds)

    def declaration(self) -> dict:
        return {
            "command": list(self.command),
            "kinds": [{"name": name, "description": text} for name, text in self.kinds.items()],
        }


def _evaluator_file(directory: Path, name: str) -> Path | None:
    relative = Path(name.removeprefix("/inputs/evaluator/"))
    file = directory / relative
    if not relative.is_absolute() and file.resolve().is_relative_to(directory) and file.is_file():
        return file
    return None


def sandbox_command(command: tuple[str, ...], directory: Path) -> tuple[str, ...]:
    local = _evaluator_file(directory, command[0])
    executable = (
        "/inputs/evaluator/" + local.relative_to(directory).as_posix() if local else command[0]
    )
    # The scorer's sandbox requires an absolute executable. Use its existing PATH for
    # interpreter names, and change cwd without interpolating any argv into the shell.
    return (
        "/bin/sh",
        "-c",
        'cd /inputs/evaluator && exec "$@"',
        "assessment",
        executable,
        *command[1:],
    )


def planner_text(request: dict, *, initial: bool) -> str:
    if initial and (kinds := request.get("task", {}).get("contribution_kinds")):
        return (
            "Contribution kinds for this task (claims can be about any experiment in the run, "
            "regardless of the selection):\n"
            + "\n".join(f"- {name}: {description}" for name, description in kinds.items())
        )
    return ""


def validate_plan(response: dict, request: dict, *, correction: bool = False) -> None:
    kinds = request.get("task", {}).get("contribution_kinds")
    if not kinds or not (correction or response.get("stop") is True):
        if "contributions" in response:
            raise RelayError("Submit contributions only when stopping on a task that declares them")
        return
    validate_claims(
        response.get("contributions"), kinds, request.get("history", []), request.get("baseline")
    )


def validate_claims(
    claims: object, kinds: dict, history: list[dict], baseline: dict | None
) -> None:
    if not isinstance(claims, list):
        raise RelayError("contributions must be a list (use [] for no claims)")
    numbers = {record["number"] for record in history}
    comparisons = numbers | ({0} if baseline is not None else set())
    for i, claim in enumerate(claims):
        if not isinstance(claim, dict) or not (
            {"experiment", "kind", "statement"}
            <= claim.keys()
            <= {"experiment", "kind", "statement", "versus"}
        ):
            raise RelayError(f"Claim {i} needs experiment, kind, statement and optional versus")
        number = claim["experiment"]
        if type(number) is not int or number not in numbers:
            raise RelayError(f"Claim {i} refers to a missing experiment: {number}")
        if not isinstance(claim["kind"], str) or claim["kind"] not in kinds:
            raise RelayError(f"Claim {i} has an undeclared kind; choose from {', '.join(kinds)}")
        if not isinstance(claim["statement"], str) or not claim["statement"].strip():
            raise RelayError(f"Claim {i} needs a nonempty statement")
        if "versus" in claim and (
            type(claim["versus"]) is not int or claim["versus"] not in comparisons
        ):
            raise RelayError(
                f"Claim {i} refers to a missing comparison experiment: {claim['versus']}"
            )


def correction_text(request: dict) -> str:
    return (
        "The selection is settled. Claims not listed below stand as they are. "
        "This is the only correction round. Submit only the rejected claims you want to keep, "
        "with any revisions. Omit any rejected claim you want to withdraw.\n\n"
        + _claim_text(request["rejected_contributions"])
    )


def _claim_text(records: list[dict], directories: dict[int, str] | None = None) -> str:
    directories = directories or {}
    lines = []
    for claim in records:
        versus = claim.get("versus")
        comparison = (
            ""
            if versus is None
            else " vs. baseline"
            if versus == 0
            else f" vs. experiment {versus}"
        )
        lines.append(
            f"- [{claim['index']}] {claim['kind']}, experiment {claim['experiment']}{comparison}: "
            f"{claim['statement']}\n  {claim['decided_by'] or 'Host'}: "
            f"{claim['status']} — {claim['reason']}"
        )
        locations = [
            f"experiment {number} at {directories[number]}"
            for number in (claim["experiment"], claim.get("versus"))
            if number is not None and number in directories
        ]
        if locations:
            lines.append("  Evidence: " + "; ".join(locations) + ".")
    return "\n".join(lines)


def _pending_indices(records: list[dict]) -> set[int]:
    return {record["index"] for record in records if record["status"] == "needs_review"}


def finish_text(request: dict) -> str:
    if "contributions" not in request:
        return ""
    records = request["contributions"]
    directories = {
        item["number"]: str(PurePosixPath(item["candidate"]).parent)
        for item in request.get("history", [])
        if item.get("candidate")
    }
    indices = sorted(_pending_indices(records))
    if indices:
        ask = (
            f"Give a verdict for claim [{indices[0]}]"
            if len(indices) == 1
            else ("Give verdicts for claims " + ", ".join(f"[{index}]" for index in indices))
        )
        ask += "; the others are already decided." if len(indices) < len(records) else "."
    else:
        ask = "No claim needs your verdict."
    return (
        "Contribution claims and assessment:\n" + _claim_text(records, directories) + "\n" + ask
        if records
        else ask
    )


def _verdicts(
    value: object, indices: set[int], *, allowed: tuple[str, ...], text_key: str
) -> dict[int, dict]:
    if not isinstance(value, list):
        raise RelayError("Expected a list of per-claim verdicts")
    results = {}
    for item in value:
        if not isinstance(item, dict) or set(item) != {"index", "verdict", text_key}:
            raise RelayError(f"Each verdict needs index, verdict and {text_key}")
        index = item["index"]
        if type(index) is not int or index not in indices or index in results:
            raise RelayError(f"Unexpected or repeated claim index: {index}")
        if (
            item["verdict"] not in allowed
            or not isinstance(item[text_key], str)
            or not item[text_key].strip()
        ):
            raise RelayError(
                f"Claim {index}: expected {' / '.join(allowed)} and nonempty {text_key}"
            )
        results[index] = item
    if results.keys() != indices:
        raise RelayError(f"Missing verdicts for claims: {sorted(indices - results.keys())}")
    return results


def validate_finish(response: dict, request: dict) -> None:
    indices = _pending_indices(request.get("contributions", []))
    if not indices and "contribution_verdicts" in response:
        raise RelayError("No claim needs your verdict. Omit contribution_verdicts.")
    if indices:
        try:
            _verdicts(
                response.get("contribution_verdicts"),
                indices,
                allowed=("accepted", "rejected"),
                text_key="feedback",
            )
        except RelayError as error:
            raise RelayError(
                f"Give verdicts only for the claims marked needs_review: {sorted(indices)}. {error}"
            ) from error


def finish_fields(state: dict) -> dict:
    if "contributions" in state and not state.get("contributions_reviewed"):
        return {
            "contributions": [
                {**claim, "reason": "The assessment command returned no verdict."}
                if claim["status"] == "not_assessed"
                else claim
                for claim in state["contributions"]
            ]
        }
    return {}


def apply_finish(state: dict, response: dict) -> None:
    if verdicts := response.get("contribution_verdicts"):
        by_index = {verdict["index"]: verdict for verdict in verdicts}
        state["contributions"] = [
            {
                **claim,
                "status": verdict["verdict"],
                "decided_by": "reviewer",
                "reason": verdict["feedback"],
            }
            if (verdict := by_index.get(claim["index"]))
            else claim
            for claim in state["contributions"]
        ]
    if "contributions" in state:
        state["contributions_reviewed"] = True


def restore_fields(state: dict) -> dict:
    return {
        key: state[key]
        for key in (
            "contribution_claims",
            "contributions",
            "contributions_error",
            "contributions_reviewed",
        )
        if key in state
    }


def result_fields(state: dict) -> dict:
    # An interrupted run can still resume its pending finish review.
    if state.get("status") == "interrupted":
        return {}
    return (
        {
            "contributions": [
                {
                    **claim,
                    "status": "not_assessed",
                    "decided_by": None,
                    "reason": "Finish review did not decide this claim. "
                    f"Command: {claim['reason']}",
                }
                if claim["status"] == "needs_review"
                else claim
                for claim in state["contributions"]
            ]
        }
        if "contributions" in state
        else {}
    )


def _costs(run: Path) -> dict[int, dict]:
    costs: dict[int, dict] = defaultdict(
        lambda: {
            "gpu_seconds": 0.0,
            "gpu_job_count": 0,
            "worker_wall_seconds": 0.0,
        }
    )
    # GPU records from a continuation are already merged by the job manager.
    for file in (run / "gpu-jobs").glob("*/record.json"):
        job = read_json(file)
        if "experiment" not in job:
            continue
        cost = costs[job["experiment"]]
        cost["gpu_job_count"] += 1
        start, end = job.get("started"), job.get("ended")
        if start is not None and end is not None and cost["gpu_seconds"] is not None:
            cost["gpu_seconds"] += job["gpus"] * max(0, end - start)
        elif not job.get("never_started"):
            cost["gpu_seconds"] = None

    totals: dict[int, list] = defaultdict(list)
    for segment in [run, *lineage_runs(run)]:
        events = [event for _, event in read_jsonl(segment / "events.jsonl")]
        starts = {}
        calls = {}
        for event in events:
            number = event.get("experiment")
            if number is None:
                continue
            kind = event["type"]
            worker = (number, event.get("attempt"))
            if kind == "worker_start":
                starts[worker] = seconds(event["timestamp"])
            elif kind == "worker_end" and worker in starts:
                elapsed = seconds(event["timestamp"]) - starts.pop(worker)
                costs[number]["worker_wall_seconds"] += max(0, elapsed)
            elif kind == "model_request" and event["data"].get("phase") == "start":
                data = event["data"]
                calls[(data.get("instance_id", event["instance"]), data["call_id"])] = number
        measured = UsageCollector(segment, events).calls
        for key, number in calls.items():
            totals[number].append((measured.get(key, {}).get("cost") or {}).get("total"))
    for number, values in totals.items():
        costs[number]["model_calls"] = len(values)
        if all(isinstance(cost, (float, int)) for cost in values):
            costs[number]["model_cost_usd"] = sum(values)
    return costs


def assessment_request(
    run: Path,
    claims: list[dict],
    history: list[dict],
    baseline: dict | None,
    selection: dict,
) -> dict:
    costs = _costs(run)
    return {
        "claims": claims,
        "experiments": [
            {
                **{
                    key: item.get(key)
                    for key in ("number", "parent", "kind", "status", "conclusion", "evaluation")
                },
                "cost": costs[item["number"]],
            }
            for item in history
        ],
        "baseline": baseline.get("evaluation") if baseline is not None else None,
        "selection": selection["number"],
    }


def assess(
    run: Path,
    declaration: Contributions,
    claims: list[dict],
    *,
    history: Callable[[], list[dict]],
    baseline: dict | None,
    selection: dict,
    execute: Callable[[dict, dict], dict],
    review: Callable[[dict], dict],
    correct: Callable[..., dict],
    can_correct: Callable[[], bool],
) -> dict:
    """Settle evidence first, then ask task policy; at most one planner correction."""
    error = None

    def batch(submitted: list[dict], round_number: int) -> list[dict]:
        nonlocal error
        by_number = {item["number"]: item for item in history()}
        blocked = {}
        with span(run, "contribution_assessment", round=round_number, claims=len(submitted)) as end:
            for index, claim in enumerate(submitted):
                number = claim["experiment"]
                record = by_number[number]
                if record["kind"] == "candidate" and record["status"] in {"scored", "under_review"}:
                    record = by_number[number] = review(record)
                if record["status"] != "accepted":
                    evidence = record.get("review") or {}
                    reason = (
                        record.get("delivery_error") or evidence.get("feedback") or record["status"]
                    )
                    blocked[index] = dict(
                        status="rejected",
                        decided_by="reviewer" if evidence else None,
                        reason=f"Experiment {number} was not accepted: {reason}",
                    )
            outcomes = {}
            try:
                raw = execute(
                    assessment_request(run, submitted, history(), baseline, selection), selection
                )
                outcomes = _verdicts(
                    raw.get("verdicts"),
                    set(range(len(submitted))),
                    allowed=("accepted", "rejected", "needs_review"),
                    text_key="reason",
                )
            except (OSError, ValueError) as failure:
                error = str(failure)
                end.update(status="error", error=error, error_type=type(failure).__name__)
            records = []
            for index, claim in enumerate(submitted):
                if index in blocked:
                    decision = blocked[index]
                elif index in outcomes:
                    verdict = outcomes[index]
                    decision = dict(
                        status=verdict["verdict"], decided_by="command", reason=verdict["reason"]
                    )
                else:
                    decision = dict(status="not_assessed", decided_by=None, reason=error)
                records.append({**claim, "index": index, **decision})
            return records

    records = batch(claims, 0)
    if (
        rejected := [record for record in records if record["status"] == "rejected"]
    ) and can_correct():

        def validate(response: dict) -> None:
            if set(response) != {"contributions"}:
                raise RelayError(
                    "Submit only the corrected contributions list; selection is settled"
                )
            validate_claims(response["contributions"], declaration.kinds, history(), baseline)

        try:
            response = correct(
                "planner",
                {"mode": "correct_contributions", "rejected_contributions": rejected},
                validate_plan=validate,
            )
        except (RelayError, TimeoutError):
            pass  # No replacement accepted; keep the already assessed list.
        else:

            def key(claim: dict) -> tuple:
                return tuple(
                    claim.get(field) for field in ("experiment", "kind", "statement", "versus")
                )

            decided = defaultdict(deque)
            for record in records:
                decided[key(record)].append(record)
            standing = [record for record in records if record["status"] != "rejected"]
            corrected = []
            for claim in response["contributions"]:
                matches = decided[key(claim)]
                verdict = matches.popleft() if matches else None
                if verdict is None or verdict["status"] == "rejected":
                    corrected.append((claim, verdict))
            new = [claim for claim, verdict in corrected if verdict is None]
            assessed = iter(batch(new, 1) if new else [])
            standing.extend(
                verdict if verdict is not None else next(assessed) for _, verdict in corrected
            )
            records = [{**record, "index": index} for index, record in enumerate(standing)]
    return {
        "contributions": records,
        **({"contributions_error": error} if error is not None else {}),
    }


def counts(records: list[dict]) -> dict:
    by_kind: dict[str, Counter] = defaultdict(Counter)
    for record in records:
        by_kind[record["kind"]][record["status"]] += 1
    return {kind: dict(statuses) for kind, statuses in by_kind.items()}
