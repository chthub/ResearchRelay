"""Run an unchanged legacy T1 predictor using the generic file I/O contract.

Public helper, mounted as an ordinary input, never given scorer/private inputs.
The predictor receives the same stage/genes/horizon/replication fields as before.
"""

from __future__ import annotations

import json
import runpy
import sys
from pathlib import Path


def unchanged_baseline(candidate: Path, baseline_source: Path) -> bool:
    """Compare source bytes, allowing the task's public method/source companions.

    Older tasks mount only predict.py; new tasks mount the complete source directory.
    Never import candidate code to decide whether an existing evaluation is reusable.
    """
    source = candidate / "predict.py"
    if baseline_source.is_file():
        return (
            source.is_file()
            and not source.is_symlink()
            and source.read_bytes() == baseline_source.read_bytes()
            and not any(
                path.is_dir() or (path.suffix == ".py" and path.name != "predict.py")
                for path in candidate.iterdir()
            )
        )

    def files(directory: Path) -> dict[Path, Path]:
        return {
            path.relative_to(directory): path
            for path in directory.rglob("*")
            if path.is_file()
            and "__pycache__" not in path.relative_to(directory).parts
            and path.relative_to(directory) not in {Path("METHOD.md"), Path("sources.json")}
        }

    expected, actual = files(baseline_source), files(candidate)
    return (
        bool(expected)
        and expected.keys() == actual.keys()
        and all(
            not path.is_symlink() and path.read_bytes() == expected[name].read_bytes()
            for name, path in actual.items()
        )
    )


def main() -> None:
    request = json.loads(Path(sys.argv[1]).read_text())
    output = Path(sys.argv[2])
    parameters = request["parameters"]
    delivery = request["phase"] == "delivery"
    candidate = Path(request["candidate"])
    if not delivery and parameters.get("reuse_baseline"):
        baseline_source = Path(request["inputs"]["baseline_source"])
        if unchanged_baseline(candidate, baseline_source):
            (output / "reuse-baseline.json").write_text('{"reuse_baseline": true}\n')
            return
    phase = parameters["delivery" if delivery else "development"]
    replications = parameters["replications"]
    if delivery:
        replications = [rep for rep in replications if rep["replicate_id"] == "r1"]
    panels = Path(request["inputs"][parameters.get("panel_input", "panels")])
    panel = json.loads((panels / "index.json").read_text())[phase["board"]]
    inputs = [
        {"stage": stage, "path": request["inputs"][name]} for stage, name in phase["inputs"].items()
    ]
    original = {
        "schema_version": 1,
        "kind": "t1_final_source_v1" if delivery else "t1_development_source_v1",
        "objective_board": "T1:test",
        "format_board": phase["board"],
        "data_role": "delivery" if delivery else "development",
        "target_stage": phase["target_stage"],
        "inputs": inputs,
        "genes_path": str(panels / panel["genes_file"]),
        "format_contract": {
            "board": phase["board"],
            "target_stage": phase["target_stage"],
            "min_cells": panel["min_cells"],
            "max_cells": panel["max_cells"],
            "n_genes": panel["n_genes"],
            "genes": {"path": str(panels / panel["genes_file"])},
        },
        "horizon": phase["horizon"],
        "generation_config": parameters["generation_config"],
        "replications": [
            {
                **rep,
                "filename": rep["replicate_id"] + ".h5ad",
                "output_path": str(output / (rep["replicate_id"] + ".h5ad")),
            }
            for rep in replications
        ],
    }
    if "external" in request["inputs"]:
        original["runtime_inputs"] = [{"path": request["inputs"]["external"]}]
    # Keep evaluator /work/output behavior, while supporting role-owned subdirectories.
    path = output.parent / "predict-request.json"
    path.write_text(json.dumps(original))
    entrypoint = candidate / "predict.py"
    sys.path.insert(0, str(candidate))
    sys.argv = [str(entrypoint), str(path)]
    import anndata as ad

    read_h5ad = ad.read_h5ad
    external = request["inputs"].get("external")

    def read_public_h5ad(filename, *args, **kwargs):
        # Legacy T1 sources may name the former public external-data mount.
        prefix = "/inputs/task/external/"
        if external is not None and str(filename).startswith(prefix):
            filename = external.rstrip("/") + "/" + str(filename)[len(prefix) :]
        return read_h5ad(filename, *args, **kwargs)

    ad.read_h5ad = read_public_h5ad
    try:
        runpy.run_path(str(entrypoint), run_name="__main__")
    except SystemExit as error:
        if error.code not in (None, 0):
            raise
    finally:
        ad.read_h5ad = read_h5ad
    if delivery:
        # Only the selected r1 delivery is checked here; development is checked by
        # the isolated scorer. No normalization or content hashing is performed.
        import anndata as ad
        import numpy as np
        from scipy import sparse

        prediction = ad.read_h5ad(output / "r1.h5ad", backed="r")
        try:
            genes = (panels / panel["genes_file"]).read_text().splitlines()
            if (
                list(prediction.var_names) != genes
                or not panel["min_cells"] <= prediction.n_obs <= panel["max_cells"]
            ):
                raise ValueError("Final prediction differs from T1:test format")
            matrix = prediction.X
            if matrix is None:
                raise ValueError("Final prediction has no expression matrix")
            for start in range(0, prediction.n_obs, 256):
                block = matrix[start : start + 256]
                values = np.asarray(
                    block.data
                    if isinstance(block, (sparse.csr_matrix, sparse.csc_matrix))
                    else block
                )
                if not np.isfinite(values).all() or (values < 0).any():
                    raise ValueError("Final prediction contains invalid expression")
        finally:
            prediction.file.close()


if __name__ == "__main__":
    main()
