r"""Package reviewed VEC candidates without executing code or reading matrices.

For an existing package (including T3), use --from-package DIR --out NEW_DIR.
--rewritten-source DIR overlays model-rewritten files of the same name under
source/. Every replaced Python file must have the same AST after removing
module/class/function docstrings; executable code changes are rejected before writing.
Original provenance and the documentation rewrite are recorded in the manifest/README.

Usage (dry-run by default; append --write to create a NEW, read-only package)::

    PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src .venv/bin/python \
      examples/vec/build_baseline.py \
      --run outputs/harness-runs/t1-8304630/run --experiment 40 --task t1 \
      --name oof-weakest-link --development-execution 49 \
      --out /tmp/t1-oof-weakest-link-8304630

--name defaults to the first METHOD.md heading, slugified; job ID is appended.
--previous-package overrides the current prepare default (use the historical
predecessor when reproducing an old package). --legacy-root locates vec-agent.
Successful generation_end/scoring_end events identify executions automatically.
If scoring_end is missing, --scoring-execution supplies the ID explicitly; the tool
still requires a candidate-linked development generation and an identical saved score result.
Execution IDs are never inferred from adjacent directories.
--source-file RELATIVE_PATH includes additional runtime sidecars; Python files
are discovered recursively, METHOD.md/sources.json are required. Frozen .npz supports
are copied as opaque bytes; expression/data matrix suffixes remain rejected. No matrix is
copied, hashed or opened. Only declared prediction paths are checked for existence.

Optional --public-dir NEW_DIRECTORY copies sources.json and creates a METHOD.md
TEMPLATE with TODOs and an origin-METHOD.md copy for editing. --public-method FILE
instead supplies caller-authored finished prose. This never invents scientific
conclusions. It does not change the task README or notes. Parent directory modes
are temporarily made owner-writable and restored; existing files are not replaced.
Optional --switch-default updates this checkout's prepare_t1/prepare_t2/prepare_t3 and its
matching test fixture ONLY (also requires --write to apply). Inspect the dry-run
file list first. Authorize a baseline scientifically before switching; --approved
records that external decision, not a decision made by this tool.

T1 keeps its cached-score manifest layout; T2/T3 keep source/ and evaluation.json,
adding a manifest and evidence/ for provenance. No layout runs an evaluator.
--allow-unfinished explicitly permits interrupted/unclosed sources, falling back to
state.json when result.json is absent. No delivery or final-review evidence is attached.
validation.json describes ONLY mechanical packaging checks, not old replays,
runtime closure, scientific acceptance or a new default prepare/check run.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import itertools
import json
import math
import re
import stat
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
UNFINISHED_NOTICE = "Source run was interrupted; no delivery or finish review"
DEFAULT_LEGACY_ROOT = PROJECT.parents[1] / "vec-agent"
MATRIX_SUFFIXES = {".h5ad", ".h5", ".hdf5", ".npy", ".mtx", ".loom", ".zarr"}


def read_json(path: Path) -> Any:
    return json.loads(path.read_text())


def json_bytes(value: Any) -> bytes:
    return (json.dumps(value, indent=2, ensure_ascii=True, allow_nan=False) + "\n").encode()


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def default_package(task: str, legacy_root: Path, project: Path = PROJECT) -> Path:
    """Read literal defaults with AST; do not import/execute preparation code."""
    tree = ast.parse((project / f"examples/vec/prepare_{task}.py").read_text())
    if task == "t1":
        paths = [
            node.value
            for node in ast.walk(tree)
            if isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and node.value.startswith("outputs/baselines/")
            and node.value.endswith("/baseline-package.json")
        ]
        require(len(paths) == 1, "Cannot identify T1 default package")
        return legacy_root / paths[0]
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "DEFAULT_BASELINE_SOURCE"
            for target in node.targets
        ):
            if not isinstance(node.value, ast.Call):
                raise ValueError(f"{task.upper()} default must be a literal Path")
            value = ast.literal_eval(node.value.args[0])
            return (legacy_root.parent / value).parent
    raise ValueError(f"Cannot identify {task.upper()} default package")


def package_conditions(previous: Path, task: str) -> dict:
    manifest = previous if previous.is_file() else previous / "baseline-package.json"
    metadata = read_json(manifest) if manifest.is_file() else {}
    if metadata.get("conditions") is not None:
        return metadata["conditions"]
    require(task in {"t2", "t3"}, "T1 predecessor must contain baseline-package.json")
    # Older packages omit conditions. Recover the recorded run's development protocol.
    validation = read_json(previous / "validation.json")
    previous_run = Path(
        validation.get("source_run")
        or Path(
            metadata.get("origin", {}).get("run_result_path") or validation["origin_run"]
        ).parent
    )
    protocols = [
        protocol(read_json(path), task)
        for path in sorted((previous_run / "evaluations").glob("*/request/request.json"))
        if read_json(path).get("phase") == "development"
    ]
    require(
        bool(protocols) and all(p == protocols[0] for p in protocols),
        "Predecessor run has missing or mixed development protocols",
    )
    return protocols[0]


def protocol(request: dict, task: str) -> dict:
    parameters = request["parameters"]
    if task in {"t2", "t3"}:
        return {key: parameters[key] for key in ("cases", "sampling")}
    return {"replications": parameters["replications"]}


def validate_rows(evaluation: dict, task: str, request: dict, conditions: dict) -> dict:
    rows = evaluation["metrics"]["rows"]
    require(bool(rows) and evaluation["valid"] is True, "No valid score rows")
    if task == "t1":
        fields = ("replicate_id", "training_seed", "generation_seed", "scorer_seed")
        expected = {
            (rep["replicate_id"], rep["training_seed"], rep["generation_seed"], seed)
            for rep in conditions["replications"]
            for seed in rep["scorer_seeds"]
        }
        declared = [{key: rep[key] for key in fields[:3]} for rep in conditions["replications"]]
        require(
            request["parameters"]["replications"] == declared,
            "Request replication seeds differ from inherited conditions",
        )
        scores = [row["metric"] for row in rows]
        weights = [1.0] * len(rows)
        mean = evaluation["metrics"]["headline"]
    else:
        fields = ("board", "seed")
        require(protocol(request, task) == conditions, "Conditions changed from predecessor")
        expected = set(
            itertools.product(
                [case["board"] for case in conditions["cases"]], conditions["sampling"]["seeds"]
            )
        )
        predictions = {case["board"]: case["prediction"] for case in conditions["cases"]}
        require(
            all(row["prediction"] == predictions[row["board"]] for row in rows),
            "Row prediction names differ from request",
        )
        scores = [row["score"] for row in rows]
        weights = [row["weight"] for row in rows]
        mean = evaluation["score"]
        for board, summary in evaluation["metrics"]["board_summary"].items():
            values = [r["score"] for r in rows if r["board"] == board]
            require(len(values) == summary["rows"] and bool(values), "Board row count mismatch")
            require(
                math.isclose(
                    math.fsum(values) / len(values), summary["score_mean"], rel_tol=0, abs_tol=1e-12
                ),
                "Board mean mismatch",
            )
    keys = [tuple(row[key] for key in fields) for row in rows]
    require(len(set(keys)) == len(keys) and set(keys) == expected, "Missing/duplicate seed keys")
    require(all(math.isfinite(s) for s in scores) and math.isfinite(mean), "Nonfinite score")
    require(all(math.isfinite(w) and w > 0 for w in weights), "Invalid score weights")
    recomputed = math.fsum(s * w for s, w in zip(scores, weights, strict=True)) / math.fsum(weights)
    require(math.isclose(recomputed, mean, rel_tol=0, abs_tol=1e-12), "Score mean mismatch")
    return {
        "rows": len(rows),
        "mean": mean,
        "recomputed_mean": recomputed,
        "seed_key_fields": list(fields),
        "seed_keys_verified": True,
    }


def executions(run: Path, source: Path | None, phase: str, scoring: bool) -> list[Path]:
    """Read successful host spans, optionally for a specific candidate."""
    event_file = run / "events.jsonl"
    found = []
    if event_file.is_file():
        for line in event_file.read_text().splitlines():
            event = json.loads(line)
            if (
                event.get("type") == ("scoring_end" if scoring else "generation_end")
                and event.get("status") == "ok"
                and event.get("phase") == phase
                and (source is None or event.get("candidate") == str(source))
                and event.get("execution")
            ):
                found.append(run / "evaluations" / event["execution"])
    return found


def choose(paths: list[Path], override: int | None, run: Path, label: str) -> Path:
    if override is not None:
        return run / "evaluations" / f"execution_{override}"
    require(len(paths) == 1, f"Specify --{label}-execution: found {len(paths)} explicit matches")
    return paths[0]


def prediction_paths(execution: Path, task: str, delivery: bool = False) -> dict[str, str]:
    request = read_json(execution / "request/request.json")
    if task == "t1":
        predictor = read_json(execution / "work/predict-request.json")
        reps = predictor["replications"]
        declared = request["parameters"]["replications"][: 1 if delivery else None]
        require(
            [(r["replicate_id"], r["training_seed"], r["generation_seed"]) for r in reps]
            == [(r["replicate_id"], r["training_seed"], r["generation_seed"]) for r in declared],
            "Predict request seed mismatch",
        )
        phase_config = request["parameters"]["delivery" if delivery else "development"]
        require(
            predictor["horizon"] == phase_config["horizon"]
            and predictor["target_stage"] == phase_config["target_stage"],
            "Predict request horizon/target mismatch",
        )
        names = {rep["replicate_id"]: rep["filename"] for rep in reps}
    else:
        names = {
            case["board"]: case["prediction"]
            for case in request["parameters"]["cases"]
            if not delivery or case.get("delivery_board")
        }
    return {key: str(execution / "work/output" / name) for key, name in names.items()}


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def switch_edits(
    task: str, package: Path, previous: Path, experiment: int, job: str, project: Path = PROJECT
) -> dict[Path, tuple[bytes, bytes]]:
    """Narrow literal substitutions in prepare and its existing default fixture."""
    paths = [
        project / f"examples/vec/prepare_{task}.py",
        project / f"tests/test_harness_{task}.py",
    ]
    old_slug = previous.parent.name if previous.is_file() else previous.name
    new_slug = package.name
    edits = {}
    if task in {"t2", "t3"}:
        directory = previous.parent if previous.is_file() else previous
        manifest = directory / "baseline-package.json"
        metadata = read_json(manifest) if manifest.is_file() else {}
        validation = directory / "validation.json"
        fallback = read_json(validation) if validation.is_file() else {}
        origin = metadata.get("origin", {})
        old_experiment = origin.get("experiment", fallback.get("experiment"))
        old_job = origin.get("slurm_job_id") or Path(
            fallback["source_run"]
        ).parent.name.removeprefix(f"{task}-")
        old_mean = metadata.get("mean", fallback.get("mean"))
    for path in paths:
        before = path.read_bytes()
        text = before.decode()
        require(old_slug in text, f"Default fixture missing {old_slug}: {path}")
        text = text.replace(old_slug, new_slug)
        if task == "t1" and path == paths[0]:
            text = re.sub(
                r"default: [^\"\n]+ experiment \d+",
                f"default: {job} {new_slug} experiment {experiment}",
                text,
            )
        if task in {"t2", "t3"}:
            old_description = re.search(r"experiment (\d+) from prior run (\d+)", text)
            require(
                old_description is not None, f"{task.upper()} default description missing: {path}"
            )
            if old_description:
                old_number = old_description.group(1)
                text = text.replace(
                    old_description.group(), f"experiment {experiment} from prior run {job}"
                )
                text = text.replace(
                    f"experiment-{old_number} baseline", f"experiment-{experiment} baseline"
                )
                text = text.replace(
                    f"frozen experiment-{old_number} entry fixture",
                    f"frozen experiment-{experiment} entry fixture",
                )
                text = re.sub(
                    r"default: \d+ experiment \d+ package",
                    f"default: {job} experiment {experiment} package",
                    text,
                )
            text = re.sub(
                r"\(experiment \d+ from prior run \d+\) scored [\d.]+",
                f"(experiment {old_experiment} from prior run {old_job}) scored {old_mean:.2f}",
                text,
            )
        edits[path] = (before, text.encode())
    return edits


def executable_ast(data: bytes) -> str:
    """Compare syntax without module/class/function docstrings or source locations."""
    tree = ast.parse(data)
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if (
                node.body
                and isinstance(node.body[0], ast.Expr)
                and isinstance(node.body[0].value, ast.Constant)
                and isinstance(node.body[0].value.value, str)
            ):
                node.body.pop(0)
    return ast.dump(tree, include_attributes=False)


def rewritten_build(build: dict, directory: Path | None, original_source: Path) -> dict:
    if directory is None:
        return build
    content, copies = build["content"], build["copies"]
    replaced, checked = [], []
    for name in list(content):
        if not name.startswith("source/"):
            continue
        relative = name.removeprefix("source/")
        replacement = directory / relative
        if not replacement.is_file():
            continue
        if replacement.suffix != ".py" and relative not in {"METHOD.md", "README.md"}:
            continue
        data = replacement.read_bytes()
        if replacement.suffix == ".py":
            require(
                executable_ast(content[name]) == executable_ast(data),
                f"Executable AST differs: {relative}; only comments/docstrings may change",
            )
            checked.append(relative)
        content[name] = data
        copies.pop(name, None)
        replaced.append(relative)
    rewrite = {
        "documentation_rewritten": True,
        "original_source_dir": str(original_source),
        "rewritten_source_dir": str(directory.resolve()),
        "replaced_files": replaced,
        "python_ast_verified": checked,
    }
    manifest = build["manifest"]
    manifest["documentation_rewrite"] = rewrite
    if "source/METHOD.md" in content:
        manifest["method"] = next(
            line.removeprefix("# ")
            for line in content["source/METHOD.md"].decode().splitlines()
            if line.startswith("# ")
        )
    manifest["description"] = (
        "Reviewed algorithm with model-rewritten documentation; existing scores, no execution."
    )
    manifest["source_files"] = {
        name.removeprefix("source/"): hashlib.sha256(data).hexdigest()
        for name, data in content.items()
        if name.startswith("source/")
    }
    content["baseline-package.json"] = json_bytes(manifest)
    validation = json.loads(content["validation.json"])
    validation.update(rewrite)
    validation["source_files"] = manifest["source_files"]
    validation["source_and_evidence_byte_identical"] = list(copies)
    content["validation.json"] = json_bytes(validation)
    content["README.md"] += (
        "\n## Documentation rewrite\n\n"
        f"Original source: {original_source}. Documentation has been rewritten by a model "
        "for readers without the development history. Python ASTs, with docstrings removed, "
        "match the originals; comments/docstrings only, no algorithm change. "
        "Existing evaluations are retained without generation or scoring.\n"
    ).encode()
    return build


def plan_package(args: argparse.Namespace) -> dict:
    """Repackage existing small source/evidence files, including older T3 layouts."""
    original = args.from_package.resolve(strict=True)
    require(args.out is not None, "--from-package requires --out")
    package = args.out.resolve()
    require(not package.exists(), f"Output already exists: {package}")
    copies = {str(p.relative_to(original)): p for p in original.rglob("*") if p.is_file()}
    content = {name: path.read_bytes() for name, path in copies.items()}
    validation = json.loads(content["validation.json"])
    if "baseline-package.json" in content:
        manifest = json.loads(content["baseline-package.json"])
    else:
        evaluation = json.loads(content["evaluation.json"])
        manifest = {
            "schema_version": 1,
            "kind": "t3_baseline_package",
            "name": original.name,
            "mean": evaluation["score"],
            "rows": evaluation["metrics"]["rows"],
            "entrypoint": "predict.py",
            "origin": {
                "run_result_path": validation["origin_run"],
                "candidate_path": validation["origin_candidate"],
                "experiment": validation["experiment"],
            },
        }
    manifest["source_dir"] = str(package / "source")
    manifest["origin_package"] = str(original)
    content["baseline-package.json"] = json_bytes(manifest)
    content["evidence/origin-package-validation.json"] = content["validation.json"]
    content["validation.json"] = json_bytes({"original_package": str(original)})
    content["README.md"] = (
        f"# {package.name}\n\nRepackaged from {original}. "
        "Original reviews, scores and source provenance remain in that package.\n"
        + (
            "\n" + UNFINISHED_NOTICE + ".\n"
            if manifest["origin"].get("run_unfinished")
            else ""
        )
    ).encode()
    for name in ("baseline-package.json", "validation.json", "README.md"):
        copies.pop(name, None)
    build = {
        "package": package,
        "manifest": manifest,
        "content": content,
        "copies": copies,
        "predictions": [],
        "public": {},
        "public_dir": None,
        "switches": {},
    }
    return rewritten_build(build, args.rewritten_source, original / "source")


def plan(args: argparse.Namespace) -> dict:
    if args.from_package:
        return plan_package(args)
    require(args.experiment is not None, "--run requires --experiment")
    run = args.run.resolve(strict=True)
    history_path = run / "result.json"
    if args.allow_unfinished and not history_path.is_file():
        history_path = run / "state.json"
    result = read_json(history_path)
    unfinished = (
        history_path.name == "state.json"
        or result["status"] != "completed"
        or not result.get("shutdown_confirmed", False)
    )
    item = next(row for row in result["history"] if row["number"] == args.experiment)
    require(
        item.get("kind") != "study"
        and item.get("status", "accepted" if item.get("accepted") else None) == "accepted"
        and item["review"]["verdict"] == "approve",
        "Candidate must have an accepted original review",
    )
    require(
        args.allow_unfinished or not unfinished,
        "Package a closed completed run",
    )
    source = Path(item["candidate"])
    if not source.is_absolute():
        source = run / source
    evaluation = read_json(source.parent / "evaluation.json")
    require(evaluation == item["evaluation"], "History and pair evaluation differ")
    require(read_json(source.parent / "review.json") == item["review"], "Review differs")
    rows = evaluation["metrics"]["rows"]
    require(bool(rows), "No score rows")
    task = args.task or (
        "t1" if "replicate_id" in rows[0] else "t3" if rows[0]["board"].startswith("T3:") else "t2"
    )
    require(("replicate_id" in rows[0]) == (task == "t1"), "Task/score row mismatch")
    if task != "t1":
        require(
            all(row["board"].startswith(f"{task.upper()}:") for row in rows), "Task/board mismatch"
        )
    previous = (args.previous_package or default_package(task, args.legacy_root)).resolve(
        strict=True
    )
    conditions = package_conditions(previous, task)
    # Equal scores from other candidates do not identify the segment that did the scoring.
    # With a missing event, an explicit ID can fill in the score execution only in a
    # segment with development generation evidence for this candidate.
    evaluated_in = run
    while True:
        evaluated = evaluated_in / source.relative_to(run)
        matches = executions(evaluated_in, evaluated, "development", True)
        if args.scoring_execution is not None:
            explicit = evaluated_in / "evaluations" / f"execution_{args.scoring_execution}"
            if (
                explicit in matches
                or (
                    (explicit / "work/result.json").is_file()
                    and explicit not in executions(evaluated_in, None, "development", True)
                    and executions(evaluated_in, evaluated, "development", False)
                )
            ):
                matches = [explicit]
            else:
                matches = []
        matches = [
            path
            for path in matches
            if (path / "work/result.json").is_file()
            and read_json(path / "work/result.json") == evaluation
        ]
        if matches:
            break
        evaluated_result = evaluated_in / "result.json"
        continuation = (
            read_json(evaluated_result).get("continuation") if evaluated_result.is_file() else None
        )
        if not continuation:
            raise ValueError("No matching scoring execution linked to this candidate")
        evaluated_in = Path(continuation["source"])
    scoring = choose(matches, None, evaluated_in, "scoring")
    require(read_json(scoring / "work/result.json") == evaluation, "Scoring result differs")
    dev = choose(
        executions(evaluated_in, evaluated, "development", False),
        args.development_execution,
        evaluated_in,
        "development",
    )
    request = read_json(dev / "request/request.json")
    scoring_request = read_json(scoring / "request/request.json")
    require(
        request["phase"] == scoring_request["phase"] == "development",
        "Development execution has wrong phase",
    )
    require(request["parameters"] == scoring_request["parameters"], "Phase protocols differ")
    stats = validate_rows(evaluation, task, scoring_request, conditions)
    dev_paths = prediction_paths(dev, task)
    selected = (result.get("selection") or {}).get("number") == args.experiment
    delivery = None
    delivery_paths = {}
    if not unfinished and selected and result.get("delivered"):
        require(result["finish_review"]["verdict"] == "approve", "Delivery not approved")
        paths = executions(run, source, "delivery", False)
        if not paths:
            paths = [
                path.parent.parent
                for path in (run / "evaluations").glob("*/request/request.json")
                if read_json(path).get("phase") == "delivery"
            ]
        delivery = choose(paths, args.delivery_execution, run, "delivery")
        require(
            read_json(delivery / "request/request.json")["phase"] == "delivery",
            "Delivery execution has wrong phase",
        )
        delivery_paths = {
            key: str(run / result["delivery"] / Path(value).name)
            for key, value in prediction_paths(delivery, task, True).items()
        }
    else:
        require(args.delivery_execution is None, "Cannot attach another candidate's delivery")
    for path in [*dev_paths.values(), *delivery_paths.values()]:
        require(Path(path).is_file(), f"Missing prediction: {path}")
    heading = next(
        line.lstrip("# ")
        for line in (source / "METHOD.md").read_text().splitlines()
        if line.startswith("# ")
    )
    job = run.parent.name.removeprefix(f"{task}-")
    name = slug(args.name or heading)
    require(bool(name), "Specify an ASCII --name")
    if not name.endswith(f"-{job}"):
        name += f"-{job}"
    if not name.startswith(f"{task}-"):
        name = f"{task}-{name}"
    package = (args.out or args.legacy_root / "outputs/baselines" / name).resolve()
    require(not package.exists(), f"Output already exists: {package}")
    copies = {}
    source_names = sorted(
        {
            "predict.py",
            "METHOD.md",
            "sources.json",
            *(
                str(p.relative_to(source))
                for p in source.rglob("*" if task == "t3" else "*.py")
                if p.is_file() and "__pycache__" not in p.relative_to(source).parts
            ),
            *args.source_file,
        }
    )
    for filename in source_names:
        path = source / filename
        require(
            not Path(filename).is_absolute() and ".." not in Path(filename).parts,
            "Source file must be relative to candidate",
        )
        require(path.suffix.lower() not in MATRIX_SUFFIXES, "Matrices cannot be source sidecars")
        require(path.is_file(), f"Missing source file: {path}")
        destination = (
            f"evidence/origin-{filename}"
            if task == "t1" and filename in {"METHOD.md", "sources.json"}
            else f"source/{filename}"
        )
        copies[destination] = path
    copies.update(
        {
            "evidence/origin-feedback.json": source.parent / "evaluation.json",
            "evidence/origin-review.json": source.parent / "review.json",
            "evidence/origin-development-request.json": dev / "request/request.json",
        }
    )
    if task == "t1":
        copies["evidence/origin-development-predict-request.json"] = (
            dev / "work/predict-request.json"
        )
    if delivery:
        copies["evidence/origin-delivery-request.json"] = delivery / "request/request.json"
        if task == "t1":
            copies["evidence/origin-delivery-predict-request.json"] = (
                delivery / "work/predict-request.json"
            )
    content = {name: path.read_bytes() for name, path in copies.items()}
    hashes = {
        name.removeprefix("source/"): hashlib.sha256(data).hexdigest()
        for name, data in content.items()
        if name.startswith("source/")
    }
    fingerprint = item.get("evaluation_fingerprint") or {}
    require(
        all(hashes.get(name) == digest for name, digest in fingerprint.items()),
        "Current source differs from evaluated source fingerprint",
    )
    origin = {
        "kind": "generic_reviewed_candidate",
        "slurm_job_id": job,
        "run_dir": str(run),
        "run_result_path": str(run / "result.json") if history_path.name == "result.json" else None,
        "history_path": str(history_path),
        "run_status": result["status"],
        "run_unfinished": unfinished,
        "source_notice": UNFINISHED_NOTICE if unfinished else None,
        "run_delivered": result.get("delivered", False),
        "run_goal_met": result.get("goal_met", False),
        "shutdown_confirmed": result.get("shutdown_confirmed", False),
        "experiment": args.experiment,
        "candidate_id": str(source.relative_to(run / "work")),
        "candidate_path": str(source),
        "source_path": str(source / "predict.py"),
        "source_sha256": hashes["predict.py"],
        "feedback_path": str(source.parent / "evaluation.json"),
        "original_evaluation_path": item["evaluation_path"],
        "result_history_index": result["history"].index(item),
        "review": item["review"],
        "finish_review": result.get("finish_review") if selected and not unfinished else None,
        "accepted": True,
        "repair_round": item.get("repair_round", 0),
        "development_generation_directory": str(dev / "work/output"),
        "development_request_path": str(dev / "request/request.json"),
        "development_scoring_result_path": str(scoring / "work/result.json"),
        "original_delivery_request_path": str(delivery / "request/request.json")
        if delivery
        else None,
        "original_delivery_published": bool(delivery),
        "previous_package": str(previous),
        "conditions_reused_from": str(previous),
        "user_approved_baseline": args.approved,
        "legacy_p3_compatible": False,
    }
    if task == "t1":
        origin["original_delivery_r1_path"] = delivery_paths.get("r1")
    else:
        origin["original_delivery_paths"] = delivery_paths
    manifest = {
        "schema_version": 1,
        "kind": f"{task}_baseline_package",
        "name": name.removeprefix(f"{task}-").replace("-", "_"),
        "mean": stats["mean"],
        "description": "Exact reviewed source and existing score rows; no generation or rescoring.",
        "method": heading,
        "source_dir": str(package / "source"),
        "entrypoint": "predict.py",
        "source_files": hashes,
        "conditions": conditions,
        "rows": rows,
        "origin": origin,
        "development_prediction_paths": dev_paths,
    }
    content["baseline-package.json"] = json_bytes(manifest)
    content["evidence/origin-reviewed-history-entry.json"] = json_bytes(item)
    if not unfinished and result.get("finish_review"):
        filename = "origin-finish-review.json" if selected else "origin-run-finish-review.json"
        content[f"evidence/{filename}"] = json_bytes(result["finish_review"])
    if task in {"t2", "t3"}:
        content["evaluation.json"] = json_bytes(evaluation)
    validation = {
        "status": "passed",
        "task": task,
        "source_run": str(run),
        "experiment": args.experiment,
        **stats,
        "source_files": hashes,
        "evaluation_fingerprint_verified": bool(fingerprint),
        "source_and_evidence_byte_identical": list(copies),
        "conditions_reused_from": str(previous),
        "goal_score": request["parameters"].get("goal_score"),
        "gap_to_goal": (request["parameters"]["goal_score"] - stats["mean"])
        if request["parameters"].get("goal_score") is not None
        else None,
        "development_execution_resolution": "explicit_cli"
        if args.development_execution is not None
        else "host_event",
        "original_review_preserved": True,
        "phase_requests_verified": True,
        "prediction_paths_exist": True,
        "readonly_reverified": True,
        "model_calls": 0,
        "generation_calls": 0,
        "scoring_calls": 0,
        "h5ad_files_read": 0,
        "h5ad_files_copied": 0,
        "h5ad_hashes_computed": 0,
    }
    content["validation.json"] = json_bytes(validation)
    content["README.md"] = (
        f"# {name}\n\nExact source and {stats['rows']} existing score rows; no matrix contents, "
        "generation, scoring or runtime replay.\n\n"
        + (UNFINISHED_NOTICE + ".\n\n" if unfinished else "")
        + f"Source: {run}, experiment {args.experiment}. Original mean: {stats['mean']}.\n"
        f"Predecessor: {previous}. Original reviews and requests are in evidence/.\n\n"
        "## Caller-authored scientific interpretation\n\n"
        "TODO: Record approval, cumulative gain, exact-parent increment, uncertainty, "
        "method provenance and limitations from an independent closeout.\n"
        "This tool establishes mechanical reuse only, not runtime closure or scientific benefit.\n"
    ).encode()
    public = {}
    if args.public_dir:
        require(not args.public_dir.exists(), f"Public directory exists: {args.public_dir}")
        public["sources.json"] = (source / "sources.json").read_bytes()
        if args.public_method:
            public["METHOD.md"] = args.public_method.read_bytes()
        else:
            public["origin-METHOD.md"] = (source / "METHOD.md").read_bytes()
            public["METHOD.md"] = (
                f"# Supplied baseline: {manifest['name']}\n\n"
                "TEMPLATE — fill before publication. Original implementation notes are in "
                "origin-METHOD.md; they may predate host scoring.\n\n"
                "TODO: Complete actual method composition and source disclosure.\n"
                "TODO: Fixed-baseline cumulative gain and its uncertainty.\n"
                "TODO: Exact-parent increment, uncertain components and negative controls.\n"
                "TODO: Approved selection, score target/gap and development limitations.\n"
                "Do not add final-delivery diagnostics or protected target information.\n"
            ).encode()
    require(not args.public_method or args.public_dir, "--public-method requires --public-dir")
    switches = (
        switch_edits(task, package, default_package(task, args.legacy_root), args.experiment, job)
        if args.switch_default
        else {}
    )
    if switches:
        require(args.approved, "--switch-default requires --approved (external user decision)")
        expected_parent = (args.legacy_root / "outputs/baselines").resolve()
        require(
            package.parent == expected_parent, "Default switch requires a permanent package path"
        )
    build = {
        "package": package,
        "manifest": manifest,
        "content": content,
        "copies": copies,
        "predictions": [*dev_paths.values(), *delivery_paths.values()],
        "public": public,
        "public_dir": args.public_dir,
        "switches": switches,
    }
    return rewritten_build(build, args.rewritten_source, source)


@contextmanager
def writable_parent(path: Path) -> Generator[None]:
    parent = path.parent
    while not parent.exists():
        parent = parent.parent
    mode = stat.S_IMODE(parent.stat().st_mode)
    changed = not bool(mode & stat.S_IWUSR)
    try:
        if changed:
            parent.chmod(mode | stat.S_IWUSR)
        yield
    finally:
        if changed:
            parent.chmod(mode)


def verify(build: dict, readonly: bool = False) -> None:
    package = build["package"]
    for name, data in build["content"].items():
        path = package / name
        require(path.read_bytes() == data, f"Written bytes differ: {name}")
        if name in build["copies"]:
            require(
                path.read_bytes() == build["copies"][name].read_bytes(), f"Source changed: {name}"
            )
    for path in build["predictions"]:
        require(Path(path).is_file(), f"Prediction disappeared: {path}")
    if readonly:
        for path in [package, *package.rglob("*")]:
            require(
                stat.S_IMODE(path.stat().st_mode) == (0o500 if path.is_dir() else 0o400),
                f"Incorrect sealed mode: {path}",
            )


def write_build(build: dict) -> None:
    package = build["package"]
    with writable_parent(package):
        package.mkdir(parents=True, exist_ok=False)
    for name, data in build["content"].items():
        path = package / name
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as stream:
            stream.write(data)
    verify(build)
    for path in package.rglob("*"):
        if path.is_file():
            path.chmod(0o400)
    for path in sorted(package.rglob("*"), reverse=True):
        if path.is_dir():
            path.chmod(0o500)
    package.chmod(0o500)
    verify(build, readonly=True)
    if build["public"]:
        public = build["public_dir"]
        with writable_parent(public):
            public.mkdir(parents=True, exist_ok=False)
        for name, data in build["public"].items():
            path = public / name
            with path.open("xb") as stream:
                stream.write(data)
            require(
                path.stat().st_nlink == 1 and path.read_bytes() == data,
                f"Public file mismatch: {path}",
            )
        # A template remains editable; caller-authored prose is not auto-published.
    for path, (before, after) in build["switches"].items():
        require(
            path.stat().st_nlink == 1 and path.read_bytes() == before,
            f"Default entry changed since planning: {path}",
        )
        mode = stat.S_IMODE(path.stat().st_mode)
        try:
            path.chmod(mode | stat.S_IWUSR)
            path.write_bytes(after)
        finally:
            path.chmod(mode)


def parser() -> argparse.ArgumentParser:
    cli = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    origin = cli.add_mutually_exclusive_group(required=True)
    origin.add_argument("--run", type=Path)
    origin.add_argument(
        "--from-package", type=Path, help="Existing package to copy without execution"
    )
    cli.add_argument("--experiment", type=int)
    cli.add_argument("--task", choices=("t1", "t2", "t3"))
    cli.add_argument(
        "--allow-unfinished",
        action="store_true",
        help="Permit unfinished run; fall back to state.json; omit delivery evidence",
    )
    cli.add_argument(
        "--rewritten-source", type=Path, help="Model-rewritten source files; Python AST must match"
    )
    cli.add_argument("--name", help="English kebab-case method name (default: METHOD.md heading)")
    cli.add_argument(
        "--out", type=Path, help="New package directory; default: legacy outputs/baselines/name"
    )
    cli.add_argument("--legacy-root", type=Path, default=DEFAULT_LEGACY_ROOT)
    cli.add_argument("--previous-package", type=Path)
    for phase in ("development", "scoring", "delivery"):
        cli.add_argument(f"--{phase}-execution", type=int)
    cli.add_argument("--source-file", action="append", default=[])
    cli.add_argument("--public-dir", type=Path)
    cli.add_argument("--public-method", type=Path)
    cli.add_argument("--switch-default", action="store_true")
    cli.add_argument(
        "--approved", action="store_true", help="Record an existing external user approval"
    )
    cli.add_argument(
        "--write", action="store_true", help="Create files; otherwise only print the plan"
    )
    return cli


def main() -> None:
    cli = parser()
    args = cli.parse_args()
    try:
        build = plan(args)
        summary = {
            "mode": "write" if args.write else "dry-run",
            "package": str(build["package"]),
            "name": build["manifest"]["name"],
            "mean": build["manifest"]["mean"],
            "rows": len(build["manifest"]["rows"]),
            "will_write": [str(build["package"] / name) for name in build["content"]],
            "public_files": [str(build["public_dir"] / name) for name in build["public"]],
            "switch_files": [str(path) for path in build["switches"]],
        }
        if args.write:
            write_build(build)
            summary["readonly_reverified"] = True
        print(json.dumps(summary, indent=2))
    except (ValueError, OSError, KeyError, StopIteration, SyntaxError) as error:
        cli.exit(2, f"build_baseline: {error}\n")


if __name__ == "__main__":
    main()
