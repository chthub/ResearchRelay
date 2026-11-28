"""Additive T2 board/draw closeout; common stored-score helpers also serve T3."""

from __future__ import annotations

import ast
import csv
import hashlib
import math
import re
import statistics
from pathlib import Path

from researchrelay.harness.plugins.mechanical import read
from researchrelay.harness.task import IMPLEMENTATION_STATES

WEIGHTS = {
    "T2": dict(
        zip(
            (
                "de_score",
                "de_direction",
                "mmd_u",
                "variogram",
                "d2_shape",
                "occupancy_dice",
                "scale_log_ratio",
                "neighborhood_mmd",
            ),
            (0.125, 0.125, 0.15, 0.10, 1 / 12, 1 / 12, 1 / 12, 0.25),
            strict=True,
        )
    ),
    "T3": {
        "de_score": 0.30,
        "de_direction": 0.25,
        "severity_slope": 0.25,
        "mmd_u": 0.12,
        "variogram": 0.08,
    },
}


def implementation(candidate: dict) -> str:
    """Use the final stored review only; baseline is not a reviewed experiment."""
    if candidate["number"] == 0:
        return "—"
    value = (candidate.get("review") or {}).get("implementation")
    return value if isinstance(value, str) and value in IMPLEMENTATION_STATES else "missing"


def implementation_counts(experiments: list[dict]) -> dict:
    final = {e["number"]: e["implementation"] for e in experiments if e["number"] != 0}
    return {
        **{
            state: sum(value == state for value in final.values())
            for state in IMPLEMENTATION_STATES
        },
        "missing": sum(value == "missing" for value in final.values()),
    }


def implementation_summary(counts: dict) -> str:
    return (
        f"Implementation (final review; {sum(counts.values())} experiments, baseline 0 excluded): "
        + " / ".join(f"{state} {counts[state]}" for state in IMPLEMENTATION_STATES)
        + f" / missing {counts['missing']}."
    )


def parameters(run: Path) -> dict:
    for path in sorted((run / "evaluations").glob("*/request/request.json")):
        value = read(path).get("parameters", {})
        if value.get("cases"):
            return value
    return {}


def recorded_parent(candidate: dict, overrides: dict | None = None) -> int | str:
    """Structured lineage wins; only legacy records use overrides or text."""
    if candidate["number"] == 0:
        return 0
    if "parent" in candidate:
        value = candidate["parent"]
        return value if type(value) is int and value >= 0 else "unknown"
    number = str(candidate["number"])
    if overrides is not None and number in overrides:
        return overrides[number]
    return exact_parent(candidate.get("instruction", ""))


def exact_parent(instruction: str) -> int | str:
    path_pattern = r"/materials/baseline|/work/worker_reviewer\d+/output"

    def references(text):
        values = set()
        for path in re.findall(path_pattern, text):
            number = re.search(r"reviewer(\d+)", path)
            values.add(int(number[1]) if number else 0)
        return values

    # A sentence ends at punctuation followed by whitespace, not at METHOD.md
    # or sources.json. Keep the whole copy clause, including long file lists.
    clauses = re.split(r"[.;](?=\s|$)|\n", instruction)
    unresolved = False
    for declaration in (
        r"(?:exact\s+)?primary\s+(?:parent|source)",
        r"(?:exact\s+)?(?:implementation|deployment|identity|main|starting)\s+(?:parent|source)",
        r"exact\s+(?:accepted\s+)?parent",
        r"exact\b[^.;\n]*\bablation\b[^.;\n]*\bparent",
    ):
        declared = set()
        for clause in clauses:
            for match in re.finditer(r"\b" + declaration + r"(?=\b|\d)", clause, re.I):
                if re.search(r"\b(?:donor|component|auxiliary)\s+$", clause[: match.start()], re.I):
                    continue
                tail = clause[match.end() :]
                number = re.match(
                    r"\s*[:=]?\s*(?:(?:is|accepted|experiment|exp|copy|from|the)\s+)*(\d+)\b",
                    tail,
                    re.I,
                )
                values = references(tail)
                if number:
                    values.add(int(number[1]))
                if re.match(r"\s*[:=]?\s*(?:fixed\s+)?baseline\b", tail, re.I):
                    values.add(0)
                if not values:
                    unresolved |= bool(
                        re.match(
                            r"\s*[:=]?\s*(?:unknown|unspecified|copy|files|to\s+copy)\b", tail, re.I
                        )
                    )
                    continue
                declared.update(values)
        if declared:
            return next(iter(declared)) if len(declared) == 1 else "unknown"
    relative = re.search(r"\brelative\s+to\s+exact\s*(\d+)\b", instruction, re.I)
    if relative:
        return int(relative[1])
    if unresolved:
        return "unknown"
    # Evidence-only copies and exact ablations can name the implementation
    # directly, while mentioning several comparison packages elsewhere.
    for pattern in (
        r"(?:^|:\s*)\s*copy\b(.*)",
        r"\b(?:run|test)\s+the\s+exact\b[^.;\n]*\bablation\b(.*)",
        r"\b(?:on|from)\s+exact\s+(" + path_pattern + r")",
        r"\bindependently\s+from\s+(" + path_pattern + r")",
    ):
        declared = set()
        for clause in clauses:
            for match in re.finditer(pattern, clause, re.I):
                declared.update(references(match[1]))
        if declared:
            return next(iter(declared)) if len(declared) == 1 else "unknown"
    paths = references(instruction)
    return next(iter(paths)) if len(paths) == 1 else "unknown"


def stats(values: list, complete: bool = True) -> dict:
    valid = values and all(isinstance(v, (int, float)) and math.isfinite(v) for v in values)
    values = values if valid and complete else []
    n = len(values)
    mean = statistics.mean(values) if n else None
    sd = statistics.stdev(values) if n > 1 else None
    critical = None
    if n == 10:
        critical = 2.2621571627409915  # Existing T3 closeout's scorer-draw convention.
    elif n > 1:
        from scipy.stats import t

        critical = float(t.ppf(0.975, n - 1))
    half = critical * sd / math.sqrt(n) if critical is not None and sd is not None else None
    return {
        "mean": mean,
        "sample_sd": sd,
        "sd": sd,
        "minimum": min(values) if n else None,
        "maximum": max(values) if n else None,
        "positive": sum(v > 0 for v in values),
        "negative": sum(v < 0 for v in values),
        "zero": sum(v == 0 for v in values),
        "n": n,
        "values": values,
        "ci95": [mean - half, mean + half] if half is not None else None,
        "draw_t95": [mean - half, mean + half] if half is not None else None,
        "complete_pairing": bool(complete and valid),
    }


def _literal(node):
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, (ast.List, ast.Tuple)):
        return [_literal(v) for v in node.elts]
    if isinstance(node, ast.Dict):
        return {_literal(k): _literal(v) for k, v in zip(node.keys, node.values, strict=True)}
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
        return _literal(node.left) / _literal(node.right)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -_literal(node.operand)
    raise ValueError("Nonliteral source binding")


def sources(run: Path, candidates: dict, parents: dict) -> list[dict]:
    cache = {}

    def directory(n):
        candidate = candidates.get(n, {}).get("candidate")
        return Path(candidate) if candidate else run / f"work/worker_reviewer{n}/output"

    def inspect(path):
        if path in cache:
            return cache[path]
        value = {"sha256": None, "symbols": {}, "bindings": {}, "time_constants": {}}
        if path.is_file():
            if path.suffix == ".py":
                data = path.read_bytes()
                value["sha256"] = hashlib.sha256(data).hexdigest()
                try:
                    for node in ast.parse(data).body:
                        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                            value["symbols"][node.name] = ast.dump(node, include_attributes=False)
                        elif isinstance(node, ast.Assign):
                            for target in node.targets:
                                if isinstance(target, ast.Name):
                                    value["bindings"][target.id] = ast.dump(
                                        node.value, include_attributes=False
                                    )
                                    if target.id in {
                                        "INTERPOLATION",
                                        "EXTRAPOLATION",
                                        "EXTRAPOLATION_FIRST",
                                    }:
                                        try:
                                            value["time_constants"][target.id] = _literal(
                                                node.value
                                            )
                                        except (ValueError, TypeError, ZeroDivisionError):
                                            pass
                except (SyntaxError, UnicodeError):
                    value["parse_status"] = "unknown"
            else:
                with path.open("rb") as stream:
                    value["sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
        cache[path] = value
        return value

    reports = []
    for n in sorted(candidates):
        if not n:
            continue
        p = parents[n]
        current, prior = directory(n), directory(p)
        files = sorted(
            {
                str(f.relative_to(d))
                for d in (current, prior)
                if d.is_dir()
                for f in d.rglob("*")
                if f.is_file()
                and (f.suffix == ".py" or (f.parent == d and f.suffix in {".json", ".npz", ".npy"}))
                and f.name != "sources.json"
            }
        )
        entries = []
        for name in files:
            a, b = inspect(prior / name), inspect(current / name)
            if a["sha256"] is None:
                status = "added" if b["sha256"] is not None else "unknown"
            elif b["sha256"] is None:
                status = "removed"
            else:
                status = "identical" if a["sha256"] == b["sha256"] else "changed"
            entries.append(
                {
                    "file": name,
                    "status": status,
                    "candidate_sha256": b["sha256"],
                    "parent_sha256": a["sha256"],
                    "added_functions": [k for k in b["symbols"] if k not in a["symbols"]],
                    "removed_functions": [k for k in a["symbols"] if k not in b["symbols"]],
                    "changed_functions": [
                        k
                        for k in b["symbols"]
                        if k in a["symbols"] and a["symbols"][k] != b["symbols"][k]
                    ],
                    "unchanged_functions": [
                        k
                        for k in b["symbols"]
                        if k in a["symbols"] and a["symbols"][k] == b["symbols"][k]
                    ],
                    "changed_bindings": [
                        k
                        for k in a["bindings"].keys() | b["bindings"].keys()
                        if a["bindings"].get(k) != b["bindings"].get(k)
                    ],
                    "time_constants": b["time_constants"],
                }
            )
        reports.append(
            {
                "number": n,
                "parent": p,
                "status": "compared" if current.is_dir() and prior.is_dir() else "unknown",
                "scope": "All stored Python files plus top-level json/npz/npy; includes evidence, "
                "not all files are runtime dependencies.",
                "files": entries,
            }
        )
    return reports


def analyze(run: Path, task: str, options: dict, excerpt) -> dict:
    result = read(run / "result.json") or read(run / "state.json")
    candidates = {
        c["number"]: c
        for c in ([result["baseline"]] if result.get("baseline") else [])
        + result.get("history", [])
    }
    config = parameters(run)
    cases = config.get("cases", [])
    boards = sorted(
        {
            r["board"]
            for c in candidates.values()
            for r in c.get("evaluation", {}).get("metrics", {}).get("rows", [])
            if "board" in r
        }
    )
    delivery_boards = [c["board"] for c in cases if c.get("delivery_board")]
    parents = {
        n: recorded_parent(c, options.get("parents", {}))
        for n, c in candidates.items()
    }
    rows, issues = {}, {}
    for n, c in candidates.items():
        rows[n], issues[n] = {}, []
        for row in c.get("evaluation", {}).get("metrics", {}).get("rows", []):
            if (
                "board" not in row
                or "seed" not in row
                or not isinstance(row.get("score"), (int, float))
                or not math.isfinite(row["score"])
            ):
                issues[n].append("Missing board/seed or nonfinite score")
                continue
            key = (row["board"], row["seed"])
            if key in rows[n]:
                issues[n].append(f"Duplicate board/seed: {key}")
            rows[n][key] = row
    declared_seeds = config.get("sampling", {}).get("seeds", [])
    declared_boards = [case["board"] for case in cases]
    expected = {(b, s) for b in declared_boards for s in declared_seeds}
    if expected:
        for n, data in rows.items():
            if set(data) != expected:
                issues[n].append("Rows differ from declared board/seed protocol")
    case_weights = {
        b: {**WEIGHTS[task], **next((c.get("weights", {}) for c in cases if c["board"] == b), {})}
        for b in boards
    }

    def compare(n, p, selected):
        a, b = rows[n], rows.get(p, {})
        left = {k for k in a if k[0] in selected}
        right = {k for k in b if k[0] in selected}
        seeds = sorted({k[1] for k in left})
        complete = (
            bool(selected and seeds) and left == right and not issues[n] and not issues.get(p)
        )
        complete = complete and all((board, s) in left for board in selected for s in seeds)
        complete = complete and all(
            a[k].get("weight", 1) == b[k].get("weight", 1) and a[k].get("weight", 1) > 0
            for k in left
            if k in b
        )
        if not complete:
            return {**stats([], False), "components": {}, "compared_rows": len(left & right)}

        def average(seed, field=None, name=None, weighted=False):
            values, weights = [], []
            for board in selected:
                key = (board, seed)
                weight = a[key].get("weight", 1)
                x = a[key]["score"] if field is None else a[key].get(field, {}).get(name)
                y = b[key]["score"] if field is None else b[key].get(field, {}).get(name)
                if x is None or y is None:
                    return None
                value = x - y
                if weighted:
                    coefficient = case_weights[board].get(name)
                    if coefficient is None:
                        return None
                    value *= coefficient
                values.append(weight * value)
                weights.append(weight)
            return sum(values) / sum(weights)

        value = stats([average(s) for s in seeds])
        value["compared_rows"] = len(left)
        value["components"] = {}
        names = sorted({m for k in left for m in a[k].get("skills", {})})
        for name in names:
            raw = stats([average(s, "raw", name) for s in seeds])
            weighted = stats([average(s, "skills", name, weighted=True) for s in seeds])
            skills = stats([average(s, "skills", name) for s in seeds])
            value["components"][name] = {
                "raw": raw,
                "skills": skills,
                "skill": skills,
                "raw_delta": raw["mean"],
                "skill_delta": skills["mean"],
                "weighted_gain": weighted["mean"],
                "weighted_draws": weighted,
            }
        if task == "T3":
            nonseverity = (
                [
                    sum(
                        component["weighted_draws"]["values"][i]
                        for name, component in value["components"].items()
                        if name != "severity_slope"
                    )
                    for i in range(len(seeds))
                ]
                if all(c["weighted_draws"]["n"] == len(seeds) for c in value["components"].values())
                else []
            )
            value["nonseverity"] = stats(nonseverity)
        return value

    experiments = []
    for n, c in sorted(candidates.items()):
        data = {}
        for board in boards:
            matching = [r for (b, _), r in rows[n].items() if b == board]
            p = parents[n]
            ownkeys = {k for k in rows[n] if k[0] == board}
            parentkeys = {k for k in rows.get(p, {}) if k[0] == board}
            equal = sum(rows[n][k] == rows[p][k] for k in ownkeys & parentkeys)
            names = sorted({m for r in matching for m in r.get("skills", {})})

            def mean(field, metric):
                values = [r.get(field, {}).get(metric) for r in matching]
                return (
                    statistics.mean(values)
                    if values and all(v is not None and math.isfinite(v) for v in values)
                    else None
                )

            summary = {
                "rows": len(matching),
                "score_mean": statistics.mean(r["score"] for r in matching) if matching else None,
                "raw_mean": {m: mean("raw", m) for m in names},
                "skill_mean": {m: mean("skills", m) for m in names},
                "weighted_skill": {
                    m: mean("skills", m) * case_weights[board][m]
                    if mean("skills", m) is not None and m in case_weights[board]
                    else None
                    for m in names
                },
            }
            data[board] = {
                "mean": summary["score_mean"],
                "board_summary": summary,
                "fixed_gain": compare(n, 0, [board]),
                "parent_gain": compare(n, p, [board]),
                "compared_rows": len(ownkeys & parentkeys),
                "equal_rows": equal,
                "parent_rows_exact": bool(ownkeys)
                and ownkeys == parentkeys
                and equal == len(ownkeys),
            }
            for label, key in (("fixed", "fixed_gain"), ("parent", "parent_gain")):
                data[board]["weighted_" + label] = {
                    m: v["weighted_gain"] for m, v in data[board][key]["components"].items()
                }
        overall = {
            "mean": c.get("evaluation", {}).get("score"),
            "fixed_gain": compare(n, 0, boards),
            "parent_gain": compare(n, parents[n], boards),
        }
        experiments.append(
            {
                "number": n,
                "parent": parents[n],
                "implementation": implementation(c),
                "score": overall["mean"],
                "accepted": c.get("accepted"),
                "row_count": len(rows[n]),
                "row_problems": issues[n],
                "boards": data,
                "overall": overall,
                "delivery_related": {
                    "mean": statistics.mean(data[b]["mean"] for b in delivery_boards)
                    if delivery_boards and all(data[b]["mean"] is not None for b in delivery_boards)
                    else None,
                    "fixed_gain": compare(n, 0, delivery_boards),
                    "parent_gain": compare(n, parents[n], delivery_boards),
                },
            }
        )
    accepted = [
        e for e in experiments if e["accepted"] and e["score"] is not None and not e["row_problems"]
    ]
    best = max(accepted, key=lambda e: e["score"], default=None)
    lineage = []
    for e in accepted:
        n = e["number"]
        chain = [n]
        while chain[-1] != 0:
            p = parents.get(chain[-1], "unknown")
            if p == "unknown" or p in chain or p not in candidates:
                chain.append("unknown")
                break
            chain.append(p)
        change = excerpt(candidates[n].get("instruction", "")) if n else "Fixed baseline"
        source = "instruction" if change != "unknown" else "unknown"
        method = run / f"work/worker_reviewer{n}/output/METHOD.md"
        if n and change == "unknown" and method.is_file():
            change = excerpt(method.read_text())
            source = str(method.relative_to(run))
        gain = compare(n, best["number"] if best else "unknown", boards)
        same = (
            abs(gain["mean"]) <= gain["sample_sd"]
            if gain["complete_pairing"] and gain["sample_sd"] is not None
            else None
        )
        lineage.append(
            {
                "number": n,
                "parent": parents[n],
                "parent_chain": chain,
                "component_change": change,
                "component_source": source,
                "paired_to_best": gain,
                "indistinguishable": same,
            }
        )
    size = int(options.get("half_size", 20))
    if size < 1:
        raise ValueError("half_size must be positive")
    numbered = [e for e in experiments if e["number"]]
    windows = {
        "size": size,
        "candidate_denominator": len(numbered),
        "overlap": len(numbered) < 2 * size,
    }
    for key, group in (("first", numbered[:size]), ("last", numbered[-size:])):
        best_window = max(
            (e for e in group if e in accepted), key=lambda e: e["score"], default=None
        )
        windows[key] = (
            {
                "number": best_window["number"],
                "score": best_window["score"],
                "headline": best_window["score"],
            }
            if best_window
            else None
        )
    return {
        "experiments": experiments,
        "implementation_counts": implementation_counts(experiments),
        "score_schema": {
            "row_key": ["board", "seed"],
            "boards": boards,
            "declared_seeds": declared_seeds,
            "expected_rows_per_candidate": len(expected) if expected else None,
            "row_problems": issues,
        },
        "selected_number": (result.get("selection") or {}).get("number"),
        "candidate_lineage": {
            "best_number": best["number"] if best else None,
            "criterion": "Complete board/seed pairing; average boards within seed with stored "
            "case weights; abs(mean) <= sample SD (ddof=1), >=2 draws. "
            "The legacy indistinguishable field records only this descriptive SD rule. "
            "Descriptive variation, not a significance test or equivalence conclusion; "
            "distinct from the paired 95% t interval.",
            "indistinguishable": [e["number"] for e in lineage if e["indistinguishable"] is True],
            "candidates": lineage,
        },
        "best_by_window": windows,
        "source_comparisons": sources(run, candidates, parents),
        "pairing_note": "Scorer draws share one prediction per board and the same development "
        "specimens. Intervals are descriptive, unadjusted for adaptive selection; "
        "they do not measure biological replication.",
        "metric_note": "Raw/skills come from saved rows; weights use explicit case weights "
        "or the scorer's published task defaults. "
        "No scoring or raw-to-skill transform is executed.",
    }


def artifacts(out: Path, report: dict):
    experiments = report["experiments"]
    with (out / "metric-deltas.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            ["experiment", "parent", "board", "term", "weighted_fixed", "weighted_parent"]
        )
        for e in experiments:
            for board, value in e["boards"].items():
                for name in value["weighted_fixed"]:
                    writer.writerow(
                        [
                            e["number"],
                            e["parent"],
                            board,
                            name,
                            value["weighted_fixed"][name],
                            value["weighted_parent"].get(name),
                        ]
                    )
    import json

    (out / "metric-summary.json").write_text(
        json.dumps(
            [{"number": e["number"], "boards": e["boards"]} for e in experiments],
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    (out / "source-comparisons.json").write_text(
        json.dumps(report["source_comparisons"], indent=2) + "\n"
    )
    lines = [
        "",
        "## Extended board/draw closeout",
        "",
        report["pairing_note"],
        report["metric_note"],
        f"Selected: {report['selected_number']}; "
        f"best accepted: {report['candidate_lineage']['best_number']}.",
        f"Windows: {report['best_by_window']}",
        "",
        "| Experiment | Parent | Implementation | Score | Fixed mean / SD / CI | "
        "Parent mean / SD / CI |",
        "|---|---|---|---:|---|---|",
    ]
    for e in experiments:
        b, p = e["overall"]["fixed_gain"], e["overall"]["parent_gain"]
        lines.append(
            f"| {e['number']} | {e['parent']} | {e['implementation']} | {e['score']} | "
            f"{b['mean']} / {b['sample_sd']} / {b['ci95']} | "
            f"{p['mean']} / {p['sample_sd']} / {p['ci95']} |"
        )
    with (out / "report.md").open("a") as stream:
        stream.write("\n".join(lines) + "\n")


def enrich(run: Path, out: Path, report: dict, options: dict, excerpt) -> dict:
    analysis = analyze(run, "T2", options, excerpt)
    report["task"] = "T2"
    enhanced = {e["number"]: e for e in analysis["experiments"]}
    for legacy in report["experiments"]:
        new = enhanced[legacy["number"]]
        legacy["resolved_parent"] = new["parent"]
        legacy["implementation"] = new["implementation"]
        for scope in ["overall", *legacy["boards"]]:
            prior = legacy["overall"] if scope == "overall" else legacy["boards"][scope]
            current = new["overall"] if scope == "overall" else new["boards"][scope]
            for tag in ("fixed_gain", "parent_gain"):
                extra = (
                    current[tag]
                    if tag == "fixed_gain" or legacy["parent"] == new["parent"]
                    else stats([], False)
                )
                for key, value in extra.items():
                    prior[tag].setdefault(key, value)
        legacy["delivery_related"] = new["delivery_related"]
        legacy["row_problems"] = new["row_problems"]
    report.update(
        {
            "paired_experiments": analysis["experiments"],
            "resolved_lineage": analysis["candidate_lineage"],
            **{k: v for k, v in analysis.items() if k not in {"experiments", "candidate_lineage"}},
        }
    )
    artifacts(out, analysis)
    return report
