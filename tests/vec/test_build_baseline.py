"""Mechanical baseline packaging using synthetic runs; no candidate/matrix execution."""

from __future__ import annotations

import hashlib
import importlib
import json
import shutil
import stat
import sys
from pathlib import Path

import pytest

EXAMPLES = Path(__file__).resolve().parents[2] / "examples/vec"


@pytest.fixture
def module(monkeypatch):
    monkeypatch.syspath_prepend(str(EXAMPLES))
    return importlib.import_module("build_baseline")


def put(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n")


@pytest.fixture(params=["t1", "t2", "t3"])
def fixture(request, tmp_path, module):
    task = request.param
    run = tmp_path / f"{task}-123/run"
    source = run / "work/worker_reviewer1/output"
    source.mkdir(parents=True)
    (source / "predict.py").write_bytes(
        b"# exact source\r\nraise RuntimeError('never execute')\r\n"
    )
    (source / "METHOD.md").write_text("# Synthetic method\nOriginal unscored prose.\n")
    (source / "sources.json").write_text('{"sources": []}\n')
    (source / "helpers").mkdir()
    (source / "helpers/model.py").write_text("VALUE = 1\n")
    if task == "t1":
        replications = [{"replicate_id": "r1", "training_seed": 101, "generation_seed": 101}]
        conditions = {"replications": [{**replications[0], "scorer_seeds": [1000, 1001]}]}
        parameters: dict = {"replications": replications}
        for phase, stage, days in [("development", "E10.5", 1), ("delivery", "E12.5", 2)]:
            parameters[phase] = {"target_stage": stage, "horizon": {"days": days}}
        rows = [{**replications[0], "scorer_seed": seed, "metric": 70.0} for seed in (1000, 1001)]
        metrics = {"headline": 70.0, "rows": rows}
    else:
        board = f"{task.upper()}:a:val"
        conditions = {
            "cases": [
                {"board": board, "delivery_board": f"{task.upper()}:a:test", "prediction": "a.h5ad"}
            ],
            "sampling": {"seeds": [1000, 1001]},
        }
        parameters = conditions
        rows = [
            {"board": board, "prediction": "a.h5ad", "seed": seed, "score": 70.0, "weight": 1}
            for seed in (1000, 1001)
        ]
        metrics = {"rows": rows, "board_summary": {board: {"rows": 2, "score_mean": 70.0}}}
    evaluation = {"valid": True, "score": 70.0, "passed": False, "metrics": metrics}
    review = {"verdict": "approve", "contribution": "unsupported", "feedback": "Original"}
    item = {
        "number": 1,
        "candidate": str(source),
        "evaluation": evaluation,
        "review": review,
        "evaluation_path": "/work/worker_reviewer1/evaluation.json",
        "accepted": True,
        "repair_round": 0,
        "evaluation_fingerprint": {
            "predict.py": hashlib.sha256((source / "predict.py").read_bytes()).hexdigest()
        },
    }
    result = {
        "history": [item],
        "selection": item,
        "status": "completed",
        "delivered": True,
        "goal_met": False,
        "shutdown_confirmed": True,
        "delivery": "delivery",
        "finish_review": {"verdict": "approve", "goal_met": False},
    }
    put(run / "result.json", result)
    put(source.parent / "evaluation.json", evaluation)
    put(source.parent / "review.json", review)
    for number, phase in [(1, "development"), (2, "development"), (3, "delivery")]:
        execution = run / f"evaluations/execution_{number}"
        put(execution / "request/request.json", {"phase": phase, "parameters": parameters})
        if number == 2:
            put(execution / "work/result.json", evaluation)
        else:
            if task == "t1":
                put(
                    execution / "work/predict-request.json",
                    {
                        "replications": [{**replications[0], "filename": "r1.h5ad"}],
                        **parameters[phase],
                    },
                )
            name = "r1.h5ad" if task == "t1" else "a.h5ad"
            matrix = execution / "work/output" / name if number == 1 else run / "delivery" / name
            matrix.parent.mkdir(parents=True, exist_ok=True)
            matrix.write_bytes(b"NOT A MATRIX: packaging must never open me")
    events = [
        {
            "type": f"{kind}_end",
            "status": "ok",
            "phase": phase,
            "candidate": str(source),
            "execution": f"execution_{number}",
        }
        for number, phase, kind in [
            (1, "development", "generation"),
            (2, "development", "scoring"),
            (3, "delivery", "generation"),
        ]
    ]
    (run / "events.jsonl").write_text("\n".join(json.dumps(event) for event in events) + "\n")
    legacy = tmp_path / "vec-agent"
    previous = module.default_package(task, legacy)
    manifest = previous if task == "t1" else previous / "baseline-package.json"
    put(
        manifest,
        {
            "conditions": conditions,
            "mean": 63.47818194747283,
            "origin": {"experiment": 15, "slurm_job_id": "8370027"},
        },
    )
    out = tmp_path / "package"
    args = module.parser().parse_args(
        ["--run", str(run), "--experiment", "1", "--legacy-root", str(legacy), "--out", str(out)]
    )
    return args, source, result, conditions


def test_dry_run_then_sealed_build(module, fixture, monkeypatch, capsys):
    args, source, _, conditions = fixture
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "build_baseline.py",
            "--run",
            str(args.run),
            "--experiment",
            "1",
            "--legacy-root",
            str(args.legacy_root),
            "--out",
            str(args.out),
        ],
    )
    # Matrix contents and executable candidates are never opened for processing.
    read_bytes, read_text = Path.read_bytes, Path.read_text

    def safe_bytes(path):
        assert path.suffix != ".h5ad"
        return read_bytes(path)

    def safe_text(path, *a, **kw):
        assert path.suffix != ".h5ad"
        return read_text(path, *a, **kw)

    monkeypatch.setattr(Path, "read_bytes", safe_bytes)
    monkeypatch.setattr(Path, "read_text", safe_text)
    module.main()
    summary = json.loads(capsys.readouterr().out)
    assert summary["mode"] == "dry-run" and not args.out.exists()
    build = module.plan(args)
    assert build["manifest"]["conditions"] == conditions
    assert build["manifest"]["name"] == "synthetic_method_123"
    assert build["manifest"]["origin"]["previous_package"] == str(
        module.default_package(build["manifest"]["kind"][:2], args.legacy_root)
    )
    module.write_build(build)
    module.verify(build, readonly=True)
    assert (args.out / "source/predict.py").read_bytes() == (source / "predict.py").read_bytes()
    assert (args.out / "source/helpers/model.py").read_bytes() == b"VALUE = 1\n"
    assert not list(args.out.rglob("*.h5ad"))
    validation = json.loads((args.out / "validation.json").read_text())
    assert validation["rows"] == 2 and validation["mean"] == validation["recomputed_mean"] == 70
    assert validation["evaluation_fingerprint_verified"]
    assert json.loads((args.out / "evidence/origin-review.json").read_text())["contribution"] == (
        "unsupported"
    )
    with pytest.raises(ValueError, match="Output already exists"):
        module.plan(args)


def test_equal_result_from_another_experiment_does_not_hide_source_segment(module, fixture):
    args, source, result, _ = fixture
    original = args.run
    child = original.parent / "continued"
    shutil.copytree(original, child)
    copied = child / source.relative_to(original)
    result["history"][0]["candidate"] = str(copied)
    result.update(continuation={"source": str(original)}, selection=None, delivered=False)
    put(child / "result.json", result)
    events = child / "events.jsonl"
    unrelated = str(child / "work/worker_reviewer2/output")
    events.write_text(events.read_text().replace(str(source), unrelated))
    args.run = child
    args.scoring_execution = 2
    build = module.plan(args)
    generation = build["copies"]["evidence/origin-development-request.json"]
    assert generation.is_relative_to(original)


def test_missing_scoring_link_allows_explicit_id(module, fixture):
    args, source, _, _ = fixture
    events = args.run / "events.jsonl"
    recorded = [json.loads(line) for line in events.read_text().splitlines()]
    scoring = next(event for event in recorded if event["type"] == "scoring_end")
    remaining = [event for event in recorded if event is not scoring]
    events.write_text("".join(json.dumps(event) + "\n" for event in remaining))
    with pytest.raises(ValueError, match="No matching scoring execution linked"):
        module.plan(args)
    args.scoring_execution = 2
    assert module.plan(args)["manifest"]["mean"] == 70

    scoring["candidate"] = str(source.with_name("different-output"))
    with events.open("a") as log:
        log.write(json.dumps(scoring) + "\n")
    with pytest.raises(ValueError, match="No matching scoring execution linked"):
        module.plan(args)


def test_missing_generation_link_requires_explicit_id(module, fixture):
    args, _, _, _ = fixture
    events = args.run / "events.jsonl"
    events.write_text("".join(line + "\n" for line in events.read_text().splitlines()
                              if json.loads(line)["type"] == "scoring_end"))
    with pytest.raises(ValueError, match="--development-execution"):
        module.plan(args)
    args.development_execution = 1
    assert module.plan(args)["manifest"]["mean"] == 70


@pytest.mark.parametrize("damage", ["duplicate", "mean", "source", "matrix", "review"])
def test_reject_inconsistent_inputs_before_writing(module, fixture, damage):
    args, source, result, _ = fixture
    if damage == "source":
        (source / "predict.py").write_text("# edited after scoring\n")
    elif damage == "matrix":
        for matrix in (args.run / "evaluations/execution_1/work/output").iterdir():
            matrix.unlink()
    elif damage == "review":
        result["history"][0]["accepted"] = False
    else:
        evaluation = result["history"][0]["evaluation"]
        if damage == "duplicate":
            evaluation["metrics"]["rows"][1] = evaluation["metrics"]["rows"][0]
        else:
            evaluation["metrics"]["rows"][0][
                "metric" if "headline" in evaluation["metrics"] else "score"
            ] = 60
        put(source.parent / "evaluation.json", evaluation)
        put(args.run / "evaluations/execution_2/work/result.json", evaluation)
    put(args.run / "result.json", result)
    with pytest.raises(ValueError):
        module.plan(args)
    assert not args.out.exists()


@pytest.mark.parametrize("missing_result", [False, True])
def test_unfinished_requires_opt_in_and_omits_delivery(module, fixture, missing_result):
    args, _, result, _ = fixture
    result["status"] = "running" if missing_result else "interrupted"
    result.pop("shutdown_confirmed")
    put(args.run / "state.json", result)
    if missing_result:
        (args.run / "result.json").unlink()
    else:
        put(args.run / "result.json", result)
    with pytest.raises((ValueError, FileNotFoundError)):
        module.plan(args)
    args.allow_unfinished = True
    build = module.plan(args)
    origin = build["manifest"]["origin"]
    assert origin["run_unfinished"] and origin["finish_review"] is None
    assert origin["history_path"].endswith("state.json" if missing_result else "result.json")
    assert origin["source_notice"] == "Source run was interrupted; no delivery or finish review"
    assert origin["source_notice"] in build["content"]["README.md"].decode()
    assert not origin["original_delivery_published"]
    assert not any("delivery" in key or "finish-review" in key for key in build["content"])
    assert len(build["predictions"]) == 1


@pytest.mark.parametrize("damage", ["accepted", "verdict", "valid"])
def test_unfinished_still_requires_valid_approved_candidate(module, fixture, damage):
    args, source, result, _ = fixture
    result["status"] = "interrupted"
    item = result["history"][0]
    if damage == "accepted":
        item["accepted"] = False
    elif damage == "verdict":
        item["review"]["verdict"] = "revise"
    else:
        item["evaluation"]["valid"] = False
        put(source.parent / "evaluation.json", item["evaluation"])
        put(args.run / "evaluations/execution_2/work/result.json", item["evaluation"])
    put(args.run / "result.json", result)
    args.allow_unfinished = True
    with pytest.raises(ValueError):
        module.plan(args)
    assert not args.out.exists()


def test_t3_copies_all_support_files_except_pycache(module, fixture):
    args, source, _, _ = fixture
    if not args.run.parent.name.startswith("t3-"):
        pytest.skip("T3 source layout")
    (source / "helpers/coefficients.json").write_bytes(b'{"factor": 1.20}\r\n')
    (source / "README.txt").write_bytes(b"runtime sidecar\r\n")
    (source / "helpers/__pycache__").mkdir()
    (source / "helpers/__pycache__/cached.py").write_text("INVALID CACHED FILE")
    build = module.plan(args)
    assert build["content"]["source/helpers/coefficients.json"] == b'{"factor": 1.20}\r\n'
    assert build["content"]["source/README.txt"] == b"runtime sidecar\r\n"
    assert not any("__pycache__" in key for key in build["content"])
    assert json.loads(build["content"]["evaluation.json"])["score"] == 70


@pytest.mark.parametrize("fixture", ["t3"], indirect=True)
@pytest.mark.parametrize(
    "suffix", [".npz", ".h5ad", ".h5", ".hdf5", ".mtx", ".loom", ".zarr", ".npy"]
)
def test_frozen_npz_copied_but_data_matrices_rejected(module, fixture, suffix):
    args, source, _, _ = fixture
    sidecar = source / f"frozen{suffix}"
    original = b"PK\x03\x04opaque frozen support\x00\xff\r\n"
    sidecar.write_bytes(original)
    if suffix != ".npz":
        with pytest.raises(ValueError, match="Matrices cannot be source sidecars"):
            module.plan(args)
        assert not args.out.exists()
        return
    build = module.plan(args)
    assert build["copies"]["source/frozen.npz"] == sidecar
    module.write_build(build)
    assert (args.out / "source/frozen.npz").read_bytes() == original


def test_nonselected_has_no_unrelated_delivery(module, fixture):
    args, _, result, _ = fixture
    result["selection"] = {"number": 99}
    put(args.run / "result.json", result)
    build = module.plan(args)
    assert build["manifest"]["origin"]["finish_review"] is None
    assert not build["manifest"]["origin"]["original_delivery_published"]
    assert "evidence/origin-delivery-request.json" not in build["content"]
    assert "evidence/origin-run-finish-review.json" in build["content"]


def test_public_template_and_parent_permissions(module, fixture, tmp_path):
    args, source, _, _ = fixture
    parent = tmp_path / "public"
    parent.mkdir()
    parent.chmod(0o500)
    args.public_dir = parent / "method"
    build = module.plan(args)
    module.write_build(build)
    assert stat.S_IMODE(parent.stat().st_mode) == 0o500
    assert "TODO" in (args.public_dir / "METHOD.md").read_text()
    for name in ("METHOD.md", "sources.json"):
        target = "origin-METHOD.md" if name == "METHOD.md" else name
        assert (args.public_dir / target).read_bytes() == (source / name).read_bytes()
    parent.chmod(0o700)


def test_caller_authored_public_method(module, fixture, tmp_path):
    args, _, _, _ = fixture
    finished = tmp_path / "finished.md"
    finished.write_bytes(b"# Caller-authored approved evidence\n")
    args.public_dir = tmp_path / "finished-public"
    args.public_method = finished
    build = module.plan(args)
    module.write_build(build)
    assert (args.public_dir / "METHOD.md").read_bytes() == finished.read_bytes()
    assert not (args.public_dir / "origin-METHOD.md").exists()


def test_writable_parent_is_not_chmodded(module, tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("Already-writable parents, such as /tmp, need no chmod")

    monkeypatch.setattr(Path, "chmod", forbidden)
    with module.writable_parent(tmp_path / "new-package"):
        (tmp_path / "new-package").mkdir()


def test_t2_legacy_conditions_recovery(module, tmp_path):
    previous = tmp_path / "previous"
    run = tmp_path / "archived-run"
    conditions = {"cases": [{"board": "T2:a:val"}], "sampling": {"seeds": [1000]}}
    put(previous / "validation.json", {"source_run": str(run)})
    put(
        run / "evaluations/execution_1/request/request.json",
        {"phase": "development", "parameters": conditions},
    )
    assert module.package_conditions(previous, "t2") == conditions


@pytest.mark.parametrize("metadata_source", ["manifest", "validation", "mean_fallback"])
def test_switch_only_temporary_checkout(module, fixture, tmp_path, monkeypatch, metadata_source):
    args, _, _, _ = fixture
    task = args.run.parent.name.split("-")[0]
    project = tmp_path / "checkout"
    for relative in (f"examples/vec/prepare_{task}.py", f"tests/test_harness_{task}.py"):
        target = project / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(EXAMPLES.parents[1] / relative, target)
    if task == "t2" and metadata_source != "manifest":
        previous = module.default_package(task, args.legacy_root)
        put(
            previous / "validation.json",
            {
                "experiment": 15,
                "source_run": "/synthetic/t2-8370027/run",
                "mean": 63.47818194747283,
            },
        )
        manifest = previous / "baseline-package.json"
        if metadata_source == "validation":
            manifest.unlink()  # Only removes this test's own synthetic metadata.
            # package_conditions' old-format fallback uses the declared source run.
            validation = module.read_json(previous / "validation.json")
            validation["source_run"] = str(args.run)
            put(previous / "validation.json", validation)
        else:
            metadata = module.read_json(manifest)
            metadata.pop("mean")
            put(manifest, metadata)
    original_switch = module.switch_edits
    monkeypatch.setattr(module, "switch_edits", lambda *a: original_switch(*a, project=project))
    args.out = args.legacy_root / f"outputs/baselines/{task}-synthetic-method-123"
    args.switch_default = True
    args.approved = True
    build = module.plan(args)
    assert len(build["switches"]) == 2
    module.write_build(build)
    for path, (before, after) in build["switches"].items():
        assert before != after == path.read_bytes()
        assert "synthetic-method-123" in path.read_text()
        if task == "t2":
            old_job = "123" if metadata_source == "validation" else "8370027"
            assert f"(experiment 15 from prior run {old_job}) scored 63.48" in path.read_text()
            assert "experiment 1 from prior run 123" in path.read_text()
            assert "(experiment 20 from prior run 8338927) scored 62.84" not in path.read_text()
    assert module.default_package(task, args.legacy_root, project) == (
        args.out / "baseline-package.json" if task == "t1" else args.out
    )


def test_rewritten_run_source_keeps_origin(module, fixture, tmp_path):
    args, source, _, _ = fixture
    rewritten = tmp_path / "rewritten"
    rewritten.mkdir()
    (rewritten / "predict.py").write_text(
        '"""Self-contained description."""\n# comment\nraise RuntimeError(\'never execute\')\n'
    )
    (rewritten / "METHOD.md").write_text("# Standalone method\n")
    args.rewritten_source = rewritten
    build = module.plan(args)
    origin_hash = hashlib.sha256((source / "predict.py").read_bytes()).hexdigest()
    assert build["manifest"]["origin"]["source_sha256"] == origin_hash
    assert build["manifest"]["source_files"]["predict.py"] != origin_hash
    assert build["manifest"]["documentation_rewrite"]["python_ast_verified"] == ["predict.py"]
    module.write_build(build)
    assert (args.out / "source/predict.py").read_bytes() == (rewritten / "predict.py").read_bytes()
    module.verify(build, readonly=True)


@pytest.mark.parametrize("changed", ["predict.py", "helpers/model.py"])
def test_reject_executable_rewrite_before_writing(module, fixture, tmp_path, changed):
    args, _, _, _ = fixture
    rewritten = tmp_path / "rewritten"
    target = rewritten / changed
    target.parent.mkdir(parents=True)
    target.write_text("VALUE = 2\n")
    args.rewritten_source = rewritten
    with pytest.raises(ValueError, match="Executable AST differs"):
        module.plan(args)
    assert not args.out.exists()


def test_docstrings_only_not_arbitrary_string_expressions(module):
    original = b'"""module"""\nclass A:\n """class"""\n def f(self):\n  """method"""\n  return 1\n'
    changed = original.replace(b"module", b"new").replace(b'class"""', b'type"""')
    assert module.executable_ast(original) == module.executable_ast(changed)
    assert module.executable_ast(b'x = "value"\n') != module.executable_ast(b'x = "other"\n')
    assert module.executable_ast(b'x = 1\n"keep"\n') != module.executable_ast(b'x = 1\n"edit"\n')
    assert module.executable_ast(b'async def f():\n """old"""\n return 1\n') == (
        module.executable_ast(b'async def f():\n """new"""\n return 1\n')
    )


@pytest.mark.parametrize("legacy_t3", [False, True])
def test_rewrite_existing_package(module, tmp_path, legacy_t3):
    original = tmp_path / "original"
    put(
        original / "validation.json",
        {
            "origin_run": "/archive/result.json",
            "origin_candidate": "/archive/output",
            "experiment": 27,
        },
    )
    put(original / "evaluation.json", {"score": 70, "metrics": {"rows": [{"score": 70}]}})
    if not legacy_t3:
        put(
            original / "baseline-package.json",
            {
                "name": "method",
                "mean": 70,
                "rows": [{"score": 70}],
                "origin": {"candidate_path": "/archive/output"},
            },
        )
    (original / "source/helpers").mkdir(parents=True)
    (original / "source/predict.py").write_text('"""old"""\nraise RuntimeError("never execute")\n')
    (original / "source/helpers/model.py").write_text('"""old"""\nVALUE = 1\n')
    (original / "source/factors.json").write_bytes(b'{"factor": 1.234}\r\n')
    rewritten = tmp_path / "rewritten"
    (rewritten / "helpers").mkdir(parents=True)
    (rewritten / "predict.py").write_text('"""method"""\nraise RuntimeError("never execute")\n')
    (rewritten / "helpers/model.py").write_text('# new\n"""helper"""\nVALUE = 1\n')
    (rewritten / "factors.json").write_text('{"factor": 7}')
    args = module.parser().parse_args(
        [
            "--from-package",
            str(original),
            "--out",
            str(tmp_path / "new"),
            "--rewritten-source",
            str(rewritten),
        ]
    )
    before = {p: p.read_bytes() for p in original.rglob("*") if p.is_file()}
    build = module.plan(args)
    module.write_build(build)
    assert all(p.read_bytes() == data for p, data in before.items())
    assert (args.out / "source/factors.json").read_bytes() == b'{"factor": 1.234}\r\n'
    assert (args.out / "evaluation.json").read_bytes() == (
        original / "evaluation.json"
    ).read_bytes()
    manifest = module.read_json(args.out / "baseline-package.json")
    assert manifest["origin_package"] == str(original)
    assert manifest["documentation_rewrite"]["original_source_dir"] == str(original / "source")
    assert sorted(manifest["documentation_rewrite"]["python_ast_verified"]) == [
        "helpers/model.py",
        "predict.py",
    ]
