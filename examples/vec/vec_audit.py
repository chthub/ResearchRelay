"""Optional VEC closeout: stored T1/T2/T3 scores and public delivery checks.

No hidden truth is opened and no candidate/scoring code is executed.
T3 transport checks may read the public WT role reference; T2 references stay closed.
Source changes are summarized statically.
The private_paths hook reads frozen task path metadata only, never its private files.
"""

from __future__ import annotations

import re
import statistics
from pathlib import Path
from typing import Any

from researchrelay.harness.plugins.generic import read


def parent(instruction: str) -> int | str:
    return _sibling("t2_audit").exact_parent(instruction)


def stats(values: list[float]) -> dict:
    return {
        "mean": statistics.mean(values) if values else None,
        "sample_sd": statistics.stdev(values) if len(values) > 1 else None,
        "n": len(values),
        "positive": sum(v > 0 for v in values),
    }


def changed_boards(instruction: str, boards: list[str]) -> list[str] | None:
    # Interpret explicit scope, never infer unchanged status from equal scores.
    instruction = " ".join(instruction.replace("**", "").replace("`", "").split())
    if re.search(
        r"\bpredictor[- ]identical\b|\bdo not (?:modify|alter) (?:the )?executable predictor\b|"
        r"\bdo not change (?:the )?predictive method\b",
        instruction,
        re.I,
    ):
        return []
    scope = re.search(
        r"changed boards?(?:/phases?)?(?:\s+relative\s*\d+)?\s*:?\s*([^.;\n]+)",
        instruction,
        re.I,
    )
    if scope:
        text = scope[1]
    else:
        scope = next(
            (
                match
                for match in re.finditer(
                    r"\bchang(?:e[sd]?|ing)\s+(?:only\s+)?([^.;]+)", instruction, re.I
                )
                if re.search(r"\b(?:embryo|heart)\b", match[1], re.I)
                and not re.search(r"\b(?:not|never)\s+$", instruction[: match.start()], re.I)
            ),
            None,
        )
        if scope is None:
            scope = re.search(
                r"\b((?:embryo|heart)\s+(?:interp|extrap)olation\b[^.;]*?"
                r"\b(?:changes|both phases only)\b[^.;]*)",
                instruction,
                re.I,
            )
        text = scope[1] if scope else instruction.split(". ", 1)[0]
    text = re.split(r",\s*(?:leaving|retaining|preserv)|\bnot\b|;", text, flags=re.I)[0]
    tissues = list(re.finditer(r"\b(embryo|heart)\b", text, re.I))
    if not tissues:
        text = instruction.split(". ", 1)[0]
        tissues = list(re.finditer(r"\b(embryo|heart)\b", text, re.I))
    # Multiple tissues require an explicit change declaration, not a vague aim.
    if not tissues or (scope is None and len({m[1].lower() for m in tissues}) > 1):
        return None
    changed = set()
    for index, tissue in enumerate(tissues):
        end = tissues[index + 1].start() if index + 1 < len(tissues) else len(text)
        clause = text[tissue.end() : end]
        name = tissue[1].lower()
        phases = re.findall(r"(?:val_)?(interp|extrap)(?:olation)?\b", clause, re.I)
        if name == "heart" and not phases:
            if re.search(
                r"\bboth interpolations\s+(?:(?:are|remain)\s+)?"
                r"(?:unchanged|identical|byte-identical|parent-identical)\b",
                instruction,
                re.I,
            ):
                phases = ["extrap"]
            else:
                return None
        changed.update(
            b
            for b in boards
            if f":{name}:" in b and (name == "embryo" or any(p.lower() in b for p in phases))
        )
    return [b for b in boards if b in changed]


def _change_excerpt(text: str) -> str:
    sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z])|\n\s*\n", text)
    opening = " ".join(sentences[0].split())
    if not re.match(
        r"^(?:implement|test|combine|transfer|mechanistic ablation|coverage ablation|"
        r"matched .* control|final .* hybrid)\b",
        opening,
        re.I,
    ):
        opening = ""
    for sentence in sentences:
        sentence = " ".join(sentence.split())
        if re.search(r"\b(?:chang(?:e|ing)|replace|transplant|suppress|remove)\b", sentence, re.I):
            if not re.match(r"(?:do not|never)\b", sentence, re.I):
                excerpt = " ".join(dict.fromkeys(s for s in (opening, sentence) if s))
                return excerpt if len(excerpt) <= 320 else excerpt[:317].rsplit(" ", 1)[0] + "..."
    return opening[:320] or "unknown"


def _candidate_lineage(
    run: Path, candidates: list[dict], rows: dict, experiments: list[dict]
) -> dict:
    accepted = [c for c in candidates if c.get("accepted")]
    scored = [
        c
        for c in accepted
        if c.get("evaluation", {}).get("score") is not None and rows[c["number"]]
    ]
    best = max(scored, key=lambda c: c["evaluation"]["score"], default=None)
    best_number = best["number"] if best else None
    reference = rows.get(best_number, {})
    original_parents = {e["number"]: e["parent"] for e in experiments}
    parents = {e["number"]: e.get("resolved_parent", e["parent"]) for e in experiments}
    entries = []
    for c in accepted:
        n = c["number"]
        chain: list[int | str] = [n]
        while chain[-1] != 0:
            p = parents.get(chain[-1], "unknown")
            if p == "unknown" or p in chain:
                chain.append("unknown")
                break
            chain.append(p)
        instruction = c.get("instruction", "")
        summary = _change_excerpt(instruction) if n else "Fixed baseline"
        source = "instruction" if summary != "unknown" else "unknown"
        boards = next(e["changed_boards"] for e in experiments if e["number"] == n)
        if n and (summary == "unknown" or boards is None):
            method = Path(f"work/worker_reviewer{n}/output/METHOD.md")
            if (run / method).is_file():
                text = (run / method).read_text()
                if summary == "unknown":
                    summary = _change_excerpt(text)
                    source = str(method) if summary != "unknown" else "unknown"
                if boards is None:
                    boards = changed_boards(text, sorted({b for b, _ in rows[n]}))
        complete = bool(reference) and set(rows[n]) == set(reference)
        board_names = sorted({b for b, _ in reference})
        seeds = sorted({s for _, s in reference})
        complete = complete and all((b, s) in reference for b in board_names for s in seeds)
        paired = stats(
            [
                statistics.mean(
                    rows[n][b, s]["score"] - reference[b, s]["score"] for b in board_names
                )
                for s in seeds
            ]
            if complete
            else []
        )
        indistinguishable = None
        reason = "Incomplete board/seed pairing or no scored accepted comparator"
        if complete and paired["sample_sd"] is not None:
            indistinguishable = abs(paired["mean"]) <= paired["sample_sd"]
            reason = (
                "Mean +/- sample SD includes 0"
                if indistinguishable
                else "Mean +/- sample SD excludes 0"
            )
        elif complete:
            reason = "Fewer than two paired seeds; sample SD unavailable"
        entries.append(
            {
                "number": n,
                "parent": original_parents[n],
                "resolved_parent": parents[n],
                "parent_chain": chain,
                "changed_boards": boards if boards is not None else "unknown",
                "component_change": summary,
                "component_source": "baseline" if n == 0 else source,
                "source_path": f"/work/worker_reviewer{n}/output/" if n else "/materials/baseline/",
                "paired_to_best": {**paired, "complete_pairing": complete},
                "indistinguishable": indistinguishable,
                "comparison_reason": reason,
            }
        )
    return {
        "best_number": best_number,
        "criterion": (
            "Accepted candidates (including accepted baseline 0); best = highest stored score. "
            "Pair candidate minus best by identical board/seed, average boards within seed, "
            "then require mean +/- sample SD (ddof=1) to include 0, with >=2 seeds and complete "
            "matching board/seed sets. The legacy indistinguishable field records only this "
            "descriptive SD rule, not a significance test or equivalence conclusion. "
            "Unknown scope/components stay unknown; excerpts are declarations, "
            "not code verification."
        ),
        "indistinguishable": [e["number"] for e in entries if e["indistinguishable"] is True],
        "candidates": entries,
    }


def _sibling(name: str):
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "vec_" + name, Path(__file__).with_name(name + ".py")
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _delivery(run: Path, parameters: dict, cases: list[dict]) -> list[dict]:
    return _sibling("spatial_audit").check(run, {**parameters, "cases": cases})


def private_paths(run_dir: Path, options: dict | None = None) -> list[str]:
    from researchrelay.harness.plugins.mechanical import frozen_task, source_runs

    paths = set()
    for source in source_runs(run_dir):
        task_path = frozen_task(source, options)
        task = read(task_path) if task_path else {}
        evaluator = task.get("evaluator", {})
        paths.update(evaluator.get("private_inputs", {}).values())
        public = set(task.get("inputs", {}).values())
        paths.update(p for p in evaluator.get("delivery_inputs", {}).values() if p not in public)
    return sorted(paths)


def _audit(run_dir: Path, out_dir: Path, options: dict | None = None) -> dict:
    result = read(run_dir / "result.json") or read(run_dir / "state.json")
    baseline = result.get("baseline")
    candidates = ([baseline] if baseline else []) + result.get("history", [])
    evaluations = {c["number"]: c.get("evaluation", {}) for c in candidates}
    all_rows = [r for e in evaluations.values() for r in e.get("metrics", {}).get("rows", [])]
    families = {r["board"].split(":")[0] for r in all_rows if isinstance(r.get("board"), str)}
    if any("generation_seed" in r for r in all_rows) and families - {"T1"}:
        report = {"applicable": False, "reason": "Mixed replication and board/seed tasks"}
        (out_dir / "report.md").write_text("# VEC audit\n\n" + report["reason"] + "\n")
        return report
    if any(
        "generation_seed" in row
        for e in evaluations.values()
        for row in e.get("metrics", {}).get("rows", [])
    ):
        import importlib.util

        spec = importlib.util.spec_from_file_location(
            "vec_t1_audit", Path(__file__).with_name("t1_audit.py")
        )
        assert spec and spec.loader
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module.audit(run_dir, out_dir, options or {}, _change_excerpt)
    kinds = {
        row["board"].split(":")[0]
        for e in evaluations.values()
        for row in e.get("metrics", {}).get("rows", [])
        if isinstance(row.get("board"), str)
    }
    task_name = result.get("task", read(run_dir / "task-view.json").get("name", ""))
    if kinds == {"T3"} or (not kinds and re.search(r"(?:^|_)t3(?:_|$)", task_name, re.I)):
        return _sibling("t3_audit").audit(run_dir, out_dir, options or {}, _change_excerpt)
    if not kinds and re.search(r"(?:^|_)t1(?:_|$)", task_name, re.I):
        return _sibling("t1_audit").audit(run_dir, out_dir, options or {}, _change_excerpt)
    rows = {
        n: {
            (r["board"], r["seed"]): r
            for r in e.get("metrics", {}).get("rows", [])
            if "board" in r and "seed" in r
        }
        for n, e in evaluations.items()
    }
    applicable = (
        bool(rows)
        and all(k[0].startswith("T2:") for rr in rows.values() for k in rr)
        and any(rows.values())
    ) or (not kinds and bool(re.search(r"(?:^|_)t2(?:_|$)", task_name, re.I)))
    if not applicable:
        report = {
            "applicable": False,
            "reason": "No recognizable T1 replication or T2/T3 board/seed task found",
        }
        (out_dir / "report.md").write_text("# VEC audit\n\n" + report["reason"] + "\n")
        return report
    parameters = {}
    for request in sorted((run_dir / "evaluations").glob("*/request/request.json")):
        parameters = read(request).get("parameters", {})
        if parameters.get("cases"):
            break
    cases = parameters.get("cases", [])
    resolver = _sibling("t2_audit")
    experiments = []
    equal = total = 0
    for c in candidates:
        n = c["number"]
        p = resolver.recorded_parent(c)
        boards = sorted({b for b, _ in rows[n]})
        changed = changed_boards(c.get("instruction", ""), boards) if n else []
        scope_source = "instruction_scope"
        if n and changed is None:
            method = run_dir / f"work/worker_reviewer{n}/output/METHOD.md"
            if method.is_file():
                changed = changed_boards(method.read_text(), boards)
                if changed is not None:
                    scope_source = str(method.relative_to(run_dir))
        rr: dict[str, Any] = {
            "number": n,
            "parent": p,
            "implementation": resolver.implementation(c),
            "score": evaluations[n].get("score"),
            "changed_boards": changed,
            "scope_source": scope_source,
            "boards": {},
        }
        for b in boards:
            keys = sorted(k for k in rows[n] if k[0] == b)
            data = {"mean": statistics.mean(rows[n][k]["score"] for k in keys)}
            for tag, comparator in (("fixed_gain", 0), ("parent_gain", p)):
                reference = rows.get(comparator, {})
                matched = [k for k in keys if k in reference]
                data[tag] = stats([rows[n][k]["score"] - reference[k]["score"] for k in matched])
                data[tag]["complete_pairing"] = len(matched) == len(keys)
            reference = rows.get(p, {})
            matched = [k for k in keys if k in reference]
            unchanged = n != 0 and changed is not None and b not in changed
            count_equal = sum(rows[n][k] == reference[k] for k in matched)
            data.update(
                parent_rows_exact=len(matched) == len(keys) and count_equal == len(keys),
                declared_unchanged=unchanged,
                compared_rows=len(matched),
                equal_rows=count_equal,
            )
            if unchanged:
                equal += count_equal
                total += len(keys)
            rr["boards"][b] = data
        # Average boards within each matched seed first, then sample SD across seeds.
        seeds = sorted({s for _, s in rows[n]})
        overall = {}
        for tag, comparator in (("fixed_gain", 0), ("parent_gain", p)):
            reference = rows.get(comparator, {})
            matched_seeds = [
                s for s in seeds if all((b, s) in rows[n] and (b, s) in reference for b in boards)
            ]
            overall[tag] = stats(
                [
                    statistics.mean(
                        rows[n][b, s]["score"] - reference[b, s]["score"] for b in boards
                    )
                    for s in matched_seeds
                ]
            )
        rr["overall"] = overall
        experiments.append(rr)
    for experiment, candidate in zip(experiments, candidates, strict=True):
        experiment["resolved_parent"] = resolver.recorded_parent(
            candidate, (options or {}).get("parents", {})
        )
    report = {
        "applicable": True,
        "scope": (
            "Stored scoring draws, paired by board/seed; sample SD ddof=1. "
            "No biological-replicate interpretation; no truth read."
        ),
        "experiments": experiments,
        "implementation_counts": resolver.implementation_counts(experiments),
        "candidate_lineage": _candidate_lineage(run_dir, candidates, rows, experiments),
        "unchanged_rows": {"equal": equal, "total": total},
        "deliveries": _delivery(run_dir, parameters, cases),
        "parent_note": (
            "Stored parent takes priority; legacy records use exact-parent text before donors. "
            "Ambiguous/missing parent is unknown. "
            "Changed-board scope is parsed from instructions, not score equality."
        ),
    }
    lines = [
        "# VEC T2 audit",
        "",
        resolver.implementation_summary(report["implementation_counts"]),
        "",
        report["scope"],
        report["parent_note"],
        "",
        f"Unchanged board rows exactly equal to parent: {equal}/{total}.",
        "",
        "| Experiment | Parent | Resolved parent | Implementation | Score | "
        "Baseline paired gain (sample SD; n seeds) |",
        "|---|---|---|---|---:|---|",
    ]
    for e in experiments:
        gain = e["overall"]["fixed_gain"]
        lines.append(
            f"| {e['number']} | {e['parent']} | {e['resolved_parent']} | "
            f"{e['implementation']} | {e['score']} | "
            f"{gain['mean']} ({gain['sample_sd']}; {gain['n']}) |"
        )
    lineage = report["candidate_lineage"]
    lines += [
        "",
        "## Accepted candidate lineage",
        "",
        lineage["criterion"],
        f"Best: {lineage['best_number']}; mean +/- sample SD includes 0 "
        f"(descriptive only): {lineage['indistinguishable']}.",
        "Parent chains run from candidate to baseline; unknown means unresolved ancestry.",
        "",
        "| Candidate | Parent chain | Changed boards | Declared component change (source) | "
        "Paired to best: mean / SD / n | Mean +/- sample SD includes 0 / reason |",
        "|---|---|---|---|---|---|",
    ]
    for e in lineage["candidates"]:
        gain = e["paired_to_best"]
        cells = [
            str(e["number"]),
            " -> ".join(str(n) for n in e["parent_chain"]),
            str(e["changed_boards"]),
            f"{e['component_change']} ({e['component_source']}); {e['source_path']}",
            f"{gain['mean']} / {gain['sample_sd']} / {gain['n']}",
            f"{e['indistinguishable']} / {e['comparison_reason']}",
        ]
        lines.append("| " + " | ".join(cell.replace("|", "\\|") for cell in cells) + " |")
    legacy_fields = (
        "file",
        "board",
        "exists",
        "shape",
        "finite_nonnegative",
        "unique_ids",
        "unique_genes",
        "ordered_panel",
        "bounds",
        "cells_in_bounds",
        "coordinates",
        "coordinates_finite",
        "coordinate_shape",
        "passed",
    )
    legacy_deliveries = [{k: d[k] for k in legacy_fields if k in d} for d in report["deliveries"]]
    lines += ["", "Delivery checks:", *[f"- {d['file']}: {d}" for d in legacy_deliveries]]
    (out_dir / "report.md").write_text("\n".join(lines) + "\n")
    return resolver.enrich(run_dir, out_dir, report, options or {}, _change_excerpt)


def audit(run_dir: Path, out_dir: Path, options: dict | None = None) -> dict:
    report = _audit(run_dir, out_dir, options)
    if report.get("applicable"):
        return _sibling("role_evidence").attach(run_dir, out_dir, report, options or {})
    return report
