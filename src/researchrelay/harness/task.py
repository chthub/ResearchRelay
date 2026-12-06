"""Small, domain-independent task and evaluator contract."""

from __future__ import annotations

import json
import math
import os
import re
from collections.abc import Collection, Iterator
from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path
from typing import Any

from ..agentbox import validate_role_mount_name, validate_sandbox_argv
from ..common import RelayError
from .plugins.contributions import Contributions

RESPONSE_FIELDS = {
    "planner": ["stop", "experiments"],
    "worker": ["summary"],
    "experiment_reviewer": ["verdict", "feedback", "implementation"],
    "finish_reviewer": ["verdict", "feedback", "goal_met"],
}


IMPLEMENTATION_STATES = ("as_planned", "deviated", "incomplete", "error")
INPUT_NAME = re.compile(r"[A-Za-z0-9_-]+")


def validate_implementation(value: Any) -> None:
    if not isinstance(value, str) or value not in IMPLEMENTATION_STATES:
        raise RelayError(
            "Reviewer implementation must be one of: " + ", ".join(IMPLEMENTATION_STATES)
        )


def validate_worker_response(response: dict, *, kind: str = "candidate") -> None:
    if not isinstance(response.get("summary"), str):
        raise RelayError("Worker response must contain a text summary")
    if kind == "study":
        if response.get("conclusion") not in ("supported", "refuted", "inconclusive"):
            raise RelayError("Study conclusion must be supported, refuted or inconclusive")
        if not isinstance(response.get("statement"), str) or not response["statement"].strip():
            raise RelayError("Study response must contain a nonempty statement")


def validate_review(response: dict, *, finish: bool) -> None:
    if response.get("verdict") not in ("approve", "revise") or not isinstance(
        response.get("feedback"), str
    ):
        raise RelayError("Reviewer must return verdict=approve/revise and text feedback")
    if not finish:
        validate_implementation(response.get("implementation"))
    elif "goal_met" in response and type(response["goal_met"]) is not bool:
        raise RelayError("Final review goal_met must be a boolean")


def read_json(path: Path) -> dict:
    def reject_constant(value: str) -> None:
        raise RelayError(f"Non-finite JSON number: {value}")

    value = json.loads(path.read_text(), parse_constant=reject_constant)
    if not isinstance(value, dict):
        raise RelayError(f"Expected a JSON object: {path.name}")
    return value


def write_json(path: Path, value: dict) -> None:
    """Small status files only. Large candidate data stays in files."""
    write_text(path, json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def write_text(path: Path, value: str) -> None:
    """Atomically publish a host record."""
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(value, encoding="utf-8", errors="replace")
    temporary.replace(path)


def relative_file(value: Any) -> str:
    if (
        not isinstance(value, str)
        or not value
        or value.startswith("/")
        or "\\" in value
        or any(part in {"", ".", ".."} for part in value.split("/"))
    ):
        raise RelayError("Output names must be relative file paths without '..'")
    return value


def _files(value: Any, base: Path) -> dict[str, Path]:
    if not isinstance(value, dict):
        raise RelayError("Input files must map names to local paths")
    result = {}
    for name, raw in value.items():
        if not isinstance(name, str) or not INPUT_NAME.fullmatch(name):
            raise RelayError("Input names must use letters, numbers, '_' or '-'")
        if not isinstance(raw, str) or not raw:
            raise RelayError("Each input needs a local path")
        path = Path(raw).expanduser()
        result[name] = (path if path.is_absolute() else base / path).resolve(strict=True)
    return result


def check_evaluator_inputs(
    source: Path, private_inputs: Collection[Path], directory: Path, label: str
) -> None:
    if any(
        source.is_relative_to(private) or private.is_relative_to(source)
        for private in private_inputs
    ):
        raise RelayError(f"{label} must not overlap private evaluator inputs: {source}")
    if source.is_relative_to(directory) or directory.is_relative_to(source):
        raise RelayError(f"{label} must not overlap the evaluator directory: {source}")


def _command(value: Any) -> tuple[str, ...]:
    if (
        not isinstance(value, list)
        or not value
        or any(not isinstance(arg, str) or not arg for arg in value)
    ):
        raise RelayError("Evaluator commands must be nonempty argv lists, not shell strings")
    command = tuple(value)
    validate_sandbox_argv(command)
    return command


def parse_experiments(
    proposal: dict,
    remaining: int | None = None,
    *,
    submitted: Collection[int] = (),
    allow_empty: bool = False,
) -> list[dict]:
    """One planner response parser, used for correction and owner-side admission."""
    if type(proposal.get("stop")) is not bool:
        raise RelayError("Planner must return a boolean stop")
    values = proposal.get("experiments")
    if not isinstance(values, list):
        raise RelayError("Planner must return an experiments list")
    if proposal["stop"]:
        if values:
            raise RelayError("A stopped planner cannot also submit experiments")
        if type(proposal.get("selection")) is not int or proposal["selection"] < 0:
            raise RelayError(
                "A stopped planner must select an experiment number; 0 selects baseline"
            )
        return []
    if "selection" in proposal:
        raise RelayError("Select a delivery only when stop is true")
    if not values and not allow_empty:
        raise RelayError("Planner must submit a nonempty experiments list")
    if remaining is not None and len(values) > remaining:
        raise RelayError("Planner batch exceeds the remaining candidate budget")
    result = []
    for item in values:
        if (
            not isinstance(item, dict)
            or not isinstance(item.get("instruction"), str)
            or not item["instruction"].strip()
        ):
            raise RelayError("Each experiment needs a nonempty instruction")
        parent = item.get("parent")
        if type(parent) is not int or (parent != 0 and parent not in submitted):
            raise RelayError(
                "Each experiment parent must be an integer: "
                "0 or an already submitted experiment number"
            )
        kind = item.get("kind")
        if kind not in ("candidate", "study"):
            raise RelayError("Each experiment kind must be candidate or study")
        experiment = {"instruction": item["instruction"], "parent": parent, "kind": kind}
        if kind == "study":
            question = item.get("question")
            if not isinstance(question, str) or not question.strip():
                raise RelayError("Each study needs a nonempty question")
            experiment["question"] = question
        result.append(experiment)
    return result


def selected_result(
    proposal: dict, baseline: dict | None, history: list[dict], *,
    allow_scored: bool = False, allow_under_review: bool = False,
) -> dict:
    """Resolve a selection; only planning can name a still unchecked candidate."""
    number = proposal.get("selection")
    result = (
        baseline
        if number == 0
        else next((item for item in history if item.get("number") == number), None)
    )
    if result is not None and result.get("kind") == "study":
        raise RelayError(f"Study {number} cannot be selected for delivery")
    if result is not None and result.get("delivery_error"):
        raise RelayError(f"Selection {number} is not deliverable: {result['delivery_error']}")
    eligible = {"accepted", "scored"} if allow_scored else {"accepted"}
    if allow_under_review:
        eligible.add("under_review")
    if result is None or result.get("status") not in eligible:
        choices = sorted(
            item["number"] for item in history
            if item.get("status") in eligible and item.get("kind") != "study"
        )
        raise RelayError(
            f"Selection {number} is not deliverable; select 0 for the baseline "
            f"or one of these candidates: {choices}"
        )
    return result


@dataclass(frozen=True)
class Limits:
    seconds: float = 3600
    candidates: int = 10
    model_calls: int = 200
    max_workers: int = 1
    max_worker_retries: int = 1
    planner_mode: str = "batch"


@dataclass(frozen=True)
class Evaluator:
    directory: Path
    command: tuple[str, ...]
    private_inputs: dict[str, Path] = field(default_factory=dict)
    generate: tuple[str, ...] | None = None
    finalize: tuple[str, ...] | None = None
    delivery_inputs: dict[str, Path] = field(default_factory=dict)
    parameters: dict = field(default_factory=dict)


def _evaluator_sha256(directory: Path, data_inputs: set[Path]) -> str:
    def files(root: Path) -> Iterator[Path]:
        for path in root.iterdir():
            if path in data_inputs or path.name == "__pycache__":
                continue
            if path.is_dir() and not path.is_symlink():
                yield from files(path)
            elif path.suffix != ".pyc" and path.is_file():
                yield path

    digest = sha256()
    for path in sorted(files(directory)):
        content = path.read_bytes()
        digest.update(os.fsencode(path.relative_to(directory)) + b"\0")
        digest.update(len(content).to_bytes(8, "big"))
        digest.update(content)
    return digest.hexdigest()


@dataclass(frozen=True)
class Task:
    name: str
    instructions: str
    inputs: dict[str, Path]
    outputs: tuple[str, ...]
    evaluator: Evaluator
    delivery_outputs: tuple[str, ...] = ()
    baseline: Path | None = None
    role_instructions: dict[str, str] = field(default_factory=dict)
    documentation_files: tuple[str, ...] = ()
    _contract_root: Path | None = field(default=None, repr=False, compare=False)
    report_metrics: tuple[str, ...] = ()
    contributions: Contributions | None = None

    @classmethod
    def load(cls, path: Path, *, contract_root: Path | None = None) -> Task:
        path = path.resolve(strict=True)
        value = read_json(path)
        base = path.parent
        allowed = {
            "name",
            "instructions",
            "inputs",
            "outputs",
            "evaluator",
            "delivery_outputs",
            "baseline",
            "role_instructions",
            "documentation_files",
            "report_metrics",
            "contributions",
        }
        if set(value) - allowed:
            raise RelayError(f"Unknown task fields: {sorted(set(value) - allowed)}")
        name, instructions = value.get("name"), value.get("instructions")
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", name):
            raise RelayError("Task name must use letters, numbers, '_' or '-'")
        if not isinstance(instructions, str) or not instructions.strip():
            raise RelayError(
                "Task instructions must describe the objective and output requirements"
            )
        role_instructions = value.get("role_instructions", {})
        if not isinstance(role_instructions, dict) or any(
            role not in RESPONSE_FIELDS or not isinstance(text, str)
            for role, text in role_instructions.items()
        ):
            raise RelayError("Task role_instructions must map known roles to text")
        documentation_files = cls._output_files(
            value.get("documentation_files", []), required=False
        )
        report_metrics = value.get("report_metrics", [])
        if not isinstance(report_metrics, list) or any(
            not isinstance(key, str) or not all(key.split(".")) for key in report_metrics
        ):
            raise RelayError("report_metrics must be a list of metric keys")
        outputs = cls._output_files(value.get("outputs"))
        delivery_outputs = cls._output_files(value.get("delivery_outputs", []), required=False)
        raw = value.get("evaluator")
        if not isinstance(raw, dict) or set(raw) - {
            "directory",
            "command",
            "private_inputs",
            "generate",
            "finalize",
            "delivery_inputs",
            "parameters",
        }:
            raise RelayError("Invalid evaluator configuration")
        directory = _files({"evaluator": raw.get("directory")}, base)["evaluator"]
        if not directory.is_dir():
            raise RelayError("Evaluator directory must be a directory")
        parameters = raw.get("parameters", {})
        if not isinstance(parameters, dict):
            raise RelayError("Evaluator parameters must be an object")
        inputs = _files(value.get("inputs", {}), base)
        for input_name in inputs:
            validate_role_mount_name(input_name)
        private_inputs = _files(raw.get("private_inputs", {}), base)
        delivery_inputs = _files(raw.get("delivery_inputs", {}), base)
        for key, public in inputs.items():
            check_evaluator_inputs(
                public, private_inputs.values(), directory, f"Public inputs.{key}"
            )
        # Finalization may reuse a development reference that was private during scoring.
        for key, delivery in delivery_inputs.items():
            check_evaluator_inputs(delivery, (), directory, f"Delivery inputs.{key}")
        evaluator = Evaluator(
            directory,
            _command(raw.get("command")),
            private_inputs,
            _command(raw["generate"]) if "generate" in raw else None,
            _command(raw["finalize"]) if "finalize" in raw else None,
            delivery_inputs,
            parameters,
        )
        if evaluator.finalize is None:
            if delivery_outputs:
                raise RelayError("Separate delivery outputs require a finalize command")
            if evaluator.delivery_inputs:
                raise RelayError("Separate delivery inputs require a finalize command")
        baseline = (
            _files({"baseline": value["baseline"]}, base)["baseline"]
            if value.get("baseline")
            else None
        )
        if baseline is not None:
            check_evaluator_inputs(baseline, private_inputs.values(), directory, "Baseline")
        return cls(
            name,
            instructions,
            inputs,
            outputs,
            evaluator,
            delivery_outputs,
            baseline,
            role_instructions,
            documentation_files,
            contract_root or base,
            tuple(dict.fromkeys(report_metrics)),
            Contributions.parse(value["contributions"], directory)
            if "contributions" in value else None,
        )

    def reported_metrics(self, metrics: dict, *, baseline: bool = False) -> dict:
        reported = {}
        for key in self.report_metrics:
            value = metrics
            for part in key.split("."):
                if not isinstance(value, dict) or part not in value:
                    if baseline:
                        raise RelayError(f"Baseline evaluation is missing reported metric: {key}")
                    break
                value = value[part]
            else:
                if isinstance(value, dict):
                    reported.update({
                        f"{key}.{name}": entry for name, entry in value.items()
                        if not isinstance(entry, (dict, list))
                    })
                elif not isinstance(value, list):
                    reported[key] = value
        if baseline and self.report_metrics and len(reported) < 2:
            raise RelayError("Declare at least two reported metrics in task.json (report_metrics)")
        return reported

    @staticmethod
    def _output_files(value: Any, *, required: bool = True) -> tuple[str, ...]:
        if not isinstance(value, list) or (required and not value):
            raise RelayError("Outputs must be a nonempty list of relative filenames")
        result = tuple(relative_file(name) for name in value)
        if len(result) != len(set(result)):
            raise RelayError("Output filenames must be unique")
        return result

    def evaluation_contract(self) -> dict:
        """Host-only resume check for evaluator code, input locations and baseline presence."""
        root = self._contract_root

        def location(path: Path) -> str:
            return str(
                path.relative_to(root) if root is not None and path.is_relative_to(root) else path
            )

        def locations(paths: dict[str, Path]) -> dict[str, str]:
            return {name: location(path) for name, path in paths.items()}

        evaluator = self.evaluator
        data_inputs = {
            *self.inputs.values(),
            *evaluator.private_inputs.values(),
            *evaluator.delivery_inputs.values(),
        }
        return {
            "directory": location(evaluator.directory),
            "directory_sha256": _evaluator_sha256(evaluator.directory, data_inputs),
            "command": list(evaluator.command),
            "generate": list(evaluator.generate) if evaluator.generate is not None else None,
            "finalize": list(evaluator.finalize) if evaluator.finalize is not None else None,
            "parameters": evaluator.parameters,
            "inputs": locations(self.inputs),
            "private_inputs": locations(evaluator.private_inputs),
            "delivery_inputs": locations(evaluator.delivery_inputs),
            "has_baseline": self.baseline is not None,
            **({"contributions": self.contributions.declaration()} if self.contributions else {}),
        }

    def public_view(self, role: str | None = None) -> dict:
        """Public paths, shared instructions and only the requested role's guidance."""
        view = {
            "name": self.name,
            "instructions": self.instructions,
            "inputs": {name: "/inputs/data/" + name for name in self.inputs},
            "outputs": list(self.outputs),
            "delivery_outputs": list(self.delivery_outputs or self.outputs),
        }
        if self.contributions is not None and role == "planner":
            view["contribution_kinds"] = self.contributions.kinds
        if self.report_metrics:
            view["report_metrics"] = list(self.report_metrics)
        if self.documentation_files:
            view["documentation_files"] = list(self.documentation_files)
        if role is not None:
            view["role_instruction"] = self.role_instructions.get(role, "")
        if role == "worker" and (
            self.evaluator.generate is not None or self.evaluator.finalize is not None
        ):
            view["execution_contract"] = {
                "request": {
                    "candidate": "/inputs/candidate",
                    "inputs": {name: "/inputs/data/" + name for name in self.inputs},
                    "parameters": self.evaluator.parameters,
                },
                "phases": [
                    phase for phase, command in (
                        ("development", self.evaluator.generate),
                        ("delivery", self.evaluator.finalize),
                    ) if command is not None
                ],
                "delivery_inputs": {
                    name: "/inputs/data/" + name for name in self.evaluator.delivery_inputs
                },
            }
        return view


@dataclass(frozen=True)
class Evaluation:
    valid: bool
    score: float | None
    passed: bool = False
    metrics: dict = field(default_factory=dict)
    feedback: str = ""
    # Host execution metadata is not part of the scorer's JSON contract.
    execution: str | None = field(default=None, compare=False)

    @classmethod
    def parse(cls, value: dict) -> Evaluation:
        if not isinstance(value, dict) or set(value) - {
            "valid",
            "score",
            "passed",
            "metrics",
            "feedback",
        }:
            raise RelayError(
                "Evaluator result must contain valid, score, passed, metrics and feedback"
            )
        valid, score = value.get("valid"), value.get("score")
        passed, metrics, feedback = (
            value.get("passed", False),
            value.get("metrics", {}),
            value.get("feedback", ""),
        )
        if type(valid) is not bool or type(passed) is not bool:
            raise RelayError("Evaluator valid/passed must be booleans")
        numeric_score = None
        if valid:
            if isinstance(score, bool) or not isinstance(score, (int, float)):
                raise RelayError("Valid candidates need a finite score; larger is better")
            numeric_score = float(score)
            if not math.isfinite(numeric_score):
                raise RelayError("Valid candidates need a finite score; larger is better")
        if not valid and (score is not None or passed):
            raise RelayError("Invalid candidates must have score=null and cannot pass")
        if not isinstance(metrics, dict) or not isinstance(feedback, str):
            raise RelayError("Evaluator metrics must be an object and feedback must be text")
        return cls(valid, numeric_score, passed, metrics, feedback)

    def to_dict(self) -> dict:
        return {
            "valid": self.valid,
            "score": self.score,
            "passed": self.passed,
            "metrics": self.metrics,
            "feedback": self.feedback,
        }
