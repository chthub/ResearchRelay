"""T1 stored replication/scorer pairing and delivered prediction checks only."""

from __future__ import annotations

import ast
import importlib.util
import math
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

from researchrelay.harness.runfiles import mount_snapshots, read_json

KEYS = ("replicate_id", "training_seed", "generation_seed", "scorer_seed")
LOCKED_KEYS = {(f"r{i}", 100 + i, 100 + i, s) for i in range(1, 11) for s in range(1000, 1010)}


def _common():
    spec = importlib.util.spec_from_file_location(
        "vec_t2_audit", Path(__file__).with_name("t2_audit.py")
    )
    assert spec and spec.loader
    common = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(common)
    return common


def parent(instruction: str) -> int | str:
    return _common().exact_parent(instruction)


def keyed(rows: list[dict]) -> tuple[dict, list[str]]:
    result = {}
    problems = []
    for row in rows:
        if not all(k in row for k in KEYS) or not isinstance(row.get("metric"), (int, float)):
            problems.append("Missing replication/scorer key or numeric metric")
            continue
        key = tuple(row[k] for k in KEYS)
        if key in result:
            problems.append(f"Duplicate paired key: {key}")
        if not math.isfinite(row["metric"]):
            problems.append(f"Nonfinite saved metric: {key}")
            continue
        result[key] = row
    return result, problems


def comparison(left: dict, right: dict, *, valid: bool = True) -> dict:
    complete = valid and set(left) == set(right) == LOCKED_KEYS
    if not complete:
        return {
            "complete_pairing": False,
            "mean": None,
            "ci95": None,
            "row_denominator": len(left),
            "seed_denominator": 0,
            "reason": "Missing, duplicate or mismatched locked T1 rows",
        }
    gains = {k: left[k]["metric"] - right[k]["metric"] for k in sorted(left)}
    groups = defaultdict(list)
    for key, value in gains.items():
        groups[key[:3]].append(value)
    seeds = [statistics.mean(v) for _, v in sorted(groups.items())]
    mean = statistics.mean(seeds)
    seed_sd = statistics.stdev(seeds) if len(seeds) > 1 else None
    # Six-decimal t critical retains the existing T1 G10 audit's exact arithmetic.
    critical = None
    if seed_sd is not None:
        if len(seeds) == 10:
            critical = 2.262157
        else:
            from scipy.stats import t

            critical = round(float(t.ppf(0.975, len(seeds) - 1)), 6)
    half = critical * seed_sd / math.sqrt(len(seeds)) if critical and seed_sd is not None else None
    components = {}
    names = sorted({name for row in left.values() for name in row.get("components", {})})
    for name in names:
        fields = sorted(
            {field for row in left.values() for field in row.get("components", {}).get(name, {})}
        )
        components[name] = {
            field + "_delta": statistics.mean(
                left[k]["components"][name][field] - right[k]["components"][name][field]
                for k in left
            )
            for field in fields
            if all(
                isinstance(r.get("components", {}).get(name, {}).get(field), (int, float))
                for r in [*left.values(), *right.values()]
            )
        }
    return {
        "complete_pairing": True,
        "mean": mean,
        "ci95": [mean - half, mean + half] if half is not None else None,
        "seed_sd": seed_sd,
        "seed_range": [min(seeds), max(seeds)],
        "seed_gains": seeds,
        "seed_denominator": len(seeds),
        "seeds_higher": sum(v > 0 for v in seeds),
        "rows_per_seed": [len(v) for _, v in sorted(groups.items())],
        "row_denominator": len(gains),
        "rows_higher": sum(v > 0 for v in gains.values()),
        "row_sd": statistics.stdev(gains.values()) if len(gains) > 1 else None,
        "row_range": [min(gains.values()), max(gains.values())],
        "components": components,
    }


def _delivery(run: Path, parameters: dict) -> list[dict]:
    import h5py
    import numpy as np
    from scipy import sparse

    panel_source = None
    target = "/inputs/data/" + parameters.get("panel_input", "panels")
    for snapshot in mount_snapshots(run):
        for mount in snapshot["paths"]:
            if mount.get("target") == target:
                panel_source = Path(mount["source"])
                break
        if panel_source:
            break
    index = read_json(panel_source / "index.json", strict=True) if panel_source else {}
    board = parameters.get("delivery", {}).get("board", "T1:test")
    panel = index.get(board)
    expected = (
        (panel_source / panel["genes_file"]).read_text().splitlines()
        if panel_source and panel
        else None
    )
    results = []
    files = read_json(run / "task-view.json", strict=True).get("delivery_outputs") or ["r1.h5ad"]
    for filename in files:
        path = run / "delivery" / filename
        if not path.is_file():
            results.append({"file": filename, "exists": False, "passed": False})
            continue
        handle: Any = h5py.File(path, "r")
        with handle as h:
            x = h["X"]
            dense = isinstance(x, h5py.Dataset)
            shape = list(x.shape) if dense else list(map(int, x.attrs["shape"]))
            genes = h["var"][h["var"].attrs.get("_index", "_index")].asstr()[:].tolist()
            finite = True
            positives = []
            encoding = "dense" if dense else x.attrs.get("encoding-type")
            if not dense and encoding == "csc_matrix":
                matrix = sparse.csc_matrix(
                    (x["data"][:], x["indices"][:], x["indptr"][:]), shape=shape
                ).tocsr()
            else:
                matrix = None
            for start in range(0, shape[0], 128):
                stop = min(start + 128, shape[0])
                if dense:
                    values = np.asarray(x[start:stop])
                    positives.extend(np.count_nonzero(values > 0, axis=1).tolist())
                else:
                    if matrix is not None:
                        block = matrix[start:stop].copy()
                        values = block.data
                    elif encoding == "csr_matrix":
                        ptr = x["indptr"][start : stop + 1]
                        a, b = int(ptr[0]), int(ptr[-1])
                        values = np.asarray(x["data"][a:b])
                        block = sparse.csr_matrix(
                            (values, x["indices"][a:b], ptr - a), shape=(stop - start, shape[1])
                        )
                    else:
                        raise ValueError(f"Unsupported delivery encoding: {encoding}")
                    finite = finite and bool(np.isfinite(values).all() and (values >= 0).all())
                    block.sum_duplicates()
                    block.data = (block.data > 0).astype(np.int8)
                    block.eliminate_zeros()
                    positives.extend(np.diff(block.indptr).tolist())
                finite = finite and bool(np.isfinite(values).all() and (values >= 0).all())
            bounds = [panel["min_cells"], panel["max_cells"]] if panel else None
            ordered = genes == expected if expected is not None else None
            in_bounds = bounds[0] <= shape[0] <= bounds[1] if bounds else None
            results.append(
                {
                    "file": path.name,
                    "exists": True,
                    "board": board,
                    "shape": shape,
                    "finite_nonnegative": finite,
                    "ordered_panel": ordered,
                    "gene_count_matches": shape[1] == len(expected) if expected else None,
                    "bounds": bounds,
                    "cells_in_bounds": in_bounds,
                    "positive_genes_per_cell": {
                        "denominator": shape[0],
                        "mean": statistics.mean(positives) if positives else None,
                        "min": min(positives) if positives else None,
                        "quantiles": np.quantile(
                            positives, [0, 0.01, 0.1, 0.5, 0.9, 0.99, 1]
                        ).tolist()
                        if positives
                        else None,
                        "below_100": sum(n < 100 for n in positives),
                        "below_500": sum(n < 500 for n in positives),
                    },
                    "passed": finite
                    and ordered is True
                    and in_bounds is True
                    and expected is not None
                    and shape[1] == len(expected),
                }
            )
    return results


def audit(run: Path, out: Path, options: dict, excerpt) -> dict:
    common = _common()
    result = read_json(run / "result.json", strict=True) or read_json(
        run / "state.json", strict=True
    )
    candidates = ([result["baseline"]] if result.get("baseline") else []) + result.get(
        "history", []
    )
    definitions = {c["number"]: c for c in candidates}
    rows, problems = {}, {}
    for n, c in definitions.items():
        rows[n], problems[n] = keyed(c.get("evaluation", {}).get("metrics", {}).get("rows", []))
        if set(rows[n]) != LOCKED_KEYS:
            problems[n].append("Rows differ from the locked T1 seed protocol")
    parents = {
        n: common.recorded_parent(c, options.get("parents", {}))
        for n, c in definitions.items()
    }
    experiments = []
    for n, c in sorted(definitions.items()):
        metrics = c.get("evaluation", {}).get("metrics", {})
        headline = statistics.mean(r["metric"] for r in rows[n].values()) if rows[n] else None
        comparisons = {}
        for label, p in (("fixed_gain", 0), ("parent_gain", parents[n])):
            value = comparison(
                rows[n], rows.get(p, {}), valid=not problems[n] and not problems.get(p)
            )
            if value["complete_pairing"]:
                for name, component in value["components"].items():
                    left = metrics.get("component_scores", {}).get(name, {}).get("weighted_gain")
                    right = (
                        definitions.get(p, {})
                        .get("evaluation", {})
                        .get("metrics", {})
                        .get("component_scores", {})
                        .get(name, {})
                        .get("weighted_gain")
                        if p
                        else 0
                    )
                    component["weighted_gain"] = (
                        left - right if left is not None and right is not None else None
                    )
            comparisons[label] = value
        experiments.append(
            {
                "number": n,
                "parent": parents[n],
                "implementation": common.implementation(c),
                "headline": headline,
                "stored_headline": metrics.get("headline"),
                "accepted": c.get("status") == "accepted",
                "row_count": len(rows[n]),
                "stored_row_count": len(metrics.get("rows", [])),
                "row_problems": problems[n],
                **comparisons,
            }
        )
    candidates_only = [e for e in experiments if definitions[e["number"]].get("kind") != "study"]
    accepted = [
        e
        for e in candidates_only
        if e["accepted"] and e["headline"] is not None and not e["row_problems"]
    ]
    best = max(accepted, key=lambda e: e["headline"], default=None)
    entries = []
    source_cache = {}

    def source_nodes(n):
        if n in source_cache:
            return source_cache[n]
        candidate = definitions.get(n, {}).get("candidate")
        directory = Path(candidate) if candidate else run / f"work/worker_reviewer{n}/output"
        nodes, files = {}, {}
        parsed = directory.is_dir()
        for path in sorted(directory.rglob("*.py")):
            name = str(path.relative_to(directory))
            files[name] = path.read_bytes()
            try:
                tree = ast.parse(files[name])
            except (SyntaxError, UnicodeError):
                parsed = False
                continue
            # Preserve legacy predict.py symbol names; qualify companion modules.
            prefix = "" if name == "predict.py" else name + ":"
            for node in tree.body:
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    nodes[prefix + node.name] = ast.dump(node, include_attributes=False)
                elif isinstance(node, ast.Assign):
                    for target in node.targets:
                        if isinstance(target, ast.Name):
                            nodes[prefix + target.id] = ast.dump(
                                node.value, include_attributes=False
                            )
        source_cache[n] = (str(directory), nodes if parsed and files else None, files)
        return source_cache[n]

    for e in candidates_only:
        if not e["accepted"]:
            continue
        n = e["number"]
        chain: list[int | str] = [n]
        while chain[-1] != 0:
            p = parents.get(chain[-1], "unknown")
            if p == "unknown" or p in chain or p not in definitions:
                chain.append("unknown")
                break
            chain.append(p)
        text = definitions[n].get("instruction", "")
        summary = excerpt(text) if n else "Fixed baseline"
        source = "instruction" if summary != "unknown" else "unknown"
        method = run / f"work/worker_reviewer{n}/output/METHOD.md"
        if n and summary == "unknown" and method.is_file():
            summary = excerpt(method.read_text())
            source = str(method.relative_to(run)) if summary != "unknown" else "unknown"
        best_n = best["number"] if best else None
        paired = comparison(
            rows[n], rows.get(best_n, {}), valid=not problems[n] and not problems.get(best_n)
        )
        distinguishable = None
        if paired["complete_pairing"] and paired.get("seed_sd") is not None:
            distinguishable = abs(paired["mean"]) <= paired["seed_sd"]
        source_path, after, after_files = source_nodes(n)
        parent_path, before, before_files = source_nodes(parents[n])
        source_change = {
            "source": source_path,
            "parent_source": parent_path,
            "status": "unknown",
            "files": [
                {
                    "file": name,
                    "status": (
                        "unknown"
                        if before is None or after is None
                        else "added"
                        if name not in before_files
                        else "removed"
                        if name not in after_files
                        else "identical"
                        if before_files[name] == after_files[name]
                        else "changed"
                    ),
                }
                for name in sorted(before_files.keys() | after_files.keys())
            ],
        }
        if before is not None and after is not None:
            source_change.update(
                status="parsed",
                changed=[k for k in before if k in after and before[k] != after[k]],
                added=[k for k in after if k not in before],
                removed=[k for k in before if k not in after],
            )
        entries.append(
            {
                "number": n,
                "parent": parents[n],
                "parent_chain": chain,
                "component_change": summary,
                "component_source": source,
                "source_changes": source_change,
                "paired_to_best": paired,
                "indistinguishable": distinguishable,
            }
        )
    size = int(options.get("half_size", 20))
    if size < 1:
        raise ValueError("half_size must be positive")
    numbered = [e for e in candidates_only if e["number"]]
    halves = {}
    for label, group in (("first", numbered[:size]), ("last", numbered[-size:])):
        winner = max((e for e in group if e in accepted), key=lambda e: e["headline"], default=None)
        halves[label] = (
            {"number": winner["number"], "headline": winner["headline"]} if winner else None
        )
    parameters = {}
    for path in sorted((run / "evaluations").glob("*/request/request.json")):
        parameters = read_json(path, strict=True).get("parameters", {})
        if parameters.get("development"):
            break
    report = {
        "applicable": True,
        "task": "T1",
        "experiments": experiments,
        "implementation_counts": common.implementation_counts(candidates_only),
        "protocol": {
            "expected_g10_rows": 100,
            "rows_valid": not any(problems.values()),
            "all_candidates_have_100_rows": all(e["row_count"] == 100 for e in candidates_only),
            "all_candidates_have_10_by_10_seeds": all(
                len({k[:3] for k in r}) == 10
                and all(sum(key[:3] == seed for key in r) == 10 for seed in {k[:3] for k in r})
                for r in (rows[e["number"]] for e in candidates_only)
            ),
        },
        "pairing_note": "Identical replicate_id/training_seed/generation_seed/scorer_seed keys; "
        "10 scorer differences averaged within each generation seed. "
        "95% t interval uses six-decimal critical value (G10: 2.262157). "
        "Sampling uncertainty only; no adaptive-selection correction.",
        "component_note": "Metric names/fields come from saved rows. Weighted gains use saved "
        "component_scores.weighted_gain, differenced for the exact parent.",
        "candidate_lineage": {
            "best_number": best["number"] if best else None,
            "criterion": "Same descriptive criterion as T2: complete matching rows, >=2 paired "
            "generation-seed means, abs(mean) <= sample SD (ddof=1). "
            "The legacy indistinguishable field records only this descriptive SD rule. "
            "Not a significance test or equivalence conclusion; distinct from the 95% t interval. "
            "Change excerpts are declarations, not code verification.",
            "indistinguishable": [e["number"] for e in entries if e["indistinguishable"] is True],
            "candidates": entries,
        },
        "best_by_window": {
            "size": size,
            "candidate_denominator": len(numbered),
            "overlap": len(numbered) < 2 * size,
            **halves,
        },
        "deliveries": _delivery(run, parameters),
    }
    lines = [
        "# VEC T1 audit",
        "",
        common.implementation_summary(report["implementation_counts"]),
        "",
        report["pairing_note"],
        report["component_note"],
        "",
        "| Experiment | Parent | Implementation | Mean | Fixed gain / seed SD / 95% CI | "
        "Parent gain / 95% CI |",
        "|---|---|---|---:|---|---|",
    ]
    for e in experiments:
        b, p = e["fixed_gain"], e["parent_gain"]
        lines.append(
            f"| {e['number']} | {e['parent']} | {e['implementation']} | {e['headline']} | "
            f"{b['mean']} / {b.get('seed_sd')} / {b['ci95']} | {p['mean']} / {p['ci95']} |"
        )
    lines += [
        "",
        report["candidate_lineage"]["criterion"],
        "Mean +/- sample SD includes 0 (descriptive only): "
        f"{report['candidate_lineage']['indistinguishable']}",
        f"Best windows: {report['best_by_window']}",
        "",
        "## Accepted lineage",
    ]
    lines += [
        f"- {e['number']}: {e['parent_chain']}; {e['component_change']} ({e['component_source']}); "
        f"candidate minus best paired 95% t interval: {e['paired_to_best']['ci95']}"
        for e in entries
    ]
    lines += ["", "## Python source changes", ""]
    for entry in entries:
        changes = entry["source_changes"]
        files = [
            f"{f['file']} ({f['status']})" for f in changes["files"] if f["status"] != "identical"
        ]
        lines.append(
            f"- {entry['number']}: {', '.join(files) or 'no file changes'}; "
            f"changed={changes.get('changed', [])}; added={changes.get('added', [])}; "
            f"removed={changes.get('removed', [])}"
        )
    lines += ["", "## Delivery", *[str(d) for d in report["deliveries"]]]
    (out / "report.md").write_text("\n".join(lines) + "\n")
    return report
