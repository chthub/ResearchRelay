"""Optional VEC closeout: stored T1/T2/T3 scores and public delivery checks.

No hidden truth is opened and no candidate/scoring code is executed.
T3 transport checks may read the public WT role reference; T2 references stay closed.
Source changes are summarized statically.
The private_paths hook reads frozen task path metadata only, never its private files.
"""

from __future__ import annotations

import re
from pathlib import Path

from researchrelay.harness.runfiles import frozen_task, lineage_runs, read_json


def parent(instruction: str) -> int | str:
    return _sibling("t2_audit").exact_parent(instruction)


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
    paths = set()
    for source in [*reversed(lineage_runs(run_dir)), run_dir]:
        task_path = frozen_task(source)
        task = read_json(task_path, strict=True) if task_path else {}
        evaluator = task.get("evaluator", {})
        paths.update(evaluator.get("private_inputs", {}).values())
        public = set(task.get("inputs", {}).values())
        paths.update(p for p in evaluator.get("delivery_inputs", {}).values() if p not in public)
    return sorted(paths)


def _audit(run_dir: Path, out_dir: Path, options: dict | None = None) -> dict:
    result = read_json(run_dir / "result.json", strict=True) or read_json(
        run_dir / "state.json", strict=True
    )
    baseline = result.get("baseline")
    candidates = ([baseline] if baseline else []) + result.get("history", [])
    evaluations = {c["number"]: c.get("evaluation", {}) for c in candidates}
    all_rows = [r for e in evaluations.values() for r in e.get("metrics", {}).get("rows", [])]
    families = {r["board"].split(":")[0] for r in all_rows if isinstance(r.get("board"), str)}
    if any("generation_seed" in r for r in all_rows) and families - {"T1"}:
        report = {"applicable": False, "reason": "Mixed replication and board/seed tasks"}
        (out_dir / "report.md").write_text("# VEC audit\n\n" + report["reason"] + "\n")
        return report
    if any("generation_seed" in row for row in all_rows):
        return _sibling("t1_audit").audit(run_dir, out_dir, options or {}, _change_excerpt)
    kinds = families
    task_name = result.get(
        "task", read_json(run_dir / "task-view.json", strict=True).get("name", "")
    )
    if kinds == {"T3"} or (not kinds and re.search(r"(?:^|_)t3(?:_|$)", task_name, re.I)):
        return _sibling("t3_audit").audit(run_dir, out_dir, options or {}, _change_excerpt)
    if not kinds and re.search(r"(?:^|_)t1(?:_|$)", task_name, re.I):
        return _sibling("t1_audit").audit(run_dir, out_dir, options or {}, _change_excerpt)
    applicable = kinds == {"T2"} or (
        not kinds and bool(re.search(r"(?:^|_)t2(?:_|$)", task_name, re.I))
    )
    if not applicable:
        report = {
            "applicable": False,
            "reason": "No recognizable T1 replication or T2/T3 board/seed task found",
        }
        (out_dir / "report.md").write_text("# VEC audit\n\n" + report["reason"] + "\n")
        return report
    resolver = _sibling("t2_audit")
    analysis = resolver.analyze(run_dir, "T2", options or {}, _change_excerpt)
    parameters = resolver.parameters(run_dir)
    definitions = {c["number"]: c for c in candidates}
    equal = total = unavailable = 0
    experiments = []
    for e in analysis["experiments"]:
        n = e["number"]
        candidate = definitions[n]
        boards = list(e["boards"])
        changed = changed_boards(candidate.get("instruction", ""), boards) if n else []
        scope_source = "instruction_scope"
        if n and changed is None:
            method = run_dir / f"work/worker_reviewer{n}/output/METHOD.md"
            if method.is_file():
                changed = changed_boards(method.read_text(), boards)
                if changed is not None:
                    scope_source = str(method.relative_to(run_dir))
        for board, data in e["boards"].items():
            unchanged = n != 0 and changed is not None and board not in changed
            data["declared_unchanged"] = unchanged
            if unchanged:
                equal += data["equal_rows"]
                total += data["expected_rows"]
                unavailable += data["unavailable_rows"]
        experiments.append(
            {**e, "resolved_parent": e["parent"], "changed_boards": changed,
             "scope_source": scope_source}
        )
    scopes = {e["number"]: e["changed_boards"] for e in experiments}
    lineage = analysis["candidate_lineage"]
    entries = []
    for e in lineage["candidates"]:
        n = e["number"]
        gain = e["paired_to_best"]
        reason = "Incomplete board/seed pairing or no scored accepted comparator"
        if gain["complete_pairing"]:
            if gain["sample_sd"] is None:
                reason = "Fewer than two paired seeds; sample SD unavailable"
            else:
                relation = "includes" if e["indistinguishable"] else "excludes"
                reason = f"Mean +/- sample SD {relation} 0"
        entries.append(
            {**e, "resolved_parent": e["parent"],
             "changed_boards": scopes[n] if scopes[n] is not None else "unknown",
             "source_path": f"/work/worker_reviewer{n}/output/" if n else "/materials/baseline/",
             "comparison_reason": reason}
        )
    report = {
        **analysis,
        "applicable": True,
        "task": "T2",
        "scope": (
            "Stored scoring draws, paired by board/seed; sample SD ddof=1. "
            "No biological-replicate interpretation; no truth read."
        ),
        "experiments": experiments,
        "paired_experiments": experiments,
        "candidate_lineage": {**lineage, "candidates": entries},
        "resolved_lineage": lineage,
        "unchanged_rows": {"equal": equal, "total": total, "unavailable": unavailable},
        "deliveries": _delivery(run_dir, parameters, parameters.get("cases", [])),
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
        f"Declared unchanged board rows equal to parent / expected rows: {equal}/{total} "
        f"({unavailable} unavailable for comparison).",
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
    resolver.artifacts(out_dir, analysis)
    return report


def audit(run_dir: Path, out_dir: Path, options: dict | None = None) -> dict:
    report = _audit(run_dir, out_dir, options)
    if report.get("applicable"):
        return _sibling("role_evidence").attach(run_dir, out_dir, report, options or {})
    return report
