"""Task-side outcome labels and static predictor-execution patterns."""

from __future__ import annotations

import ast
import posixpath
import re
import shlex
from collections import Counter
from pathlib import Path

from researchrelay.harness.plugins.closeout import tool_calls
from researchrelay.harness.plugins.mechanical import read


def outcomes(run: Path, report: dict) -> dict:
    state = read(run / "result.json") or read(run / "state.json")
    candidates = {
        c["number"]: c
        for c in ([state["baseline"]] if state.get("baseline") else [])
        + state.get("history", [])
        + state.get("pending_experiments", [])
    }
    experiments = report.get("paired_experiments", report.get("experiments", []))
    parents = {
        e["number"]: e.get("resolved_parent", e.get("parent", "unknown")) for e in experiments
    }
    problems = {e["number"]: bool(e.get("row_problems")) for e in experiments}
    fields = (
        ("replicate_id", "training_seed", "generation_seed", "scorer_seed")
        if report.get("task") == "T1"
        else ("board", "seed")
    )

    def keyed(candidate):
        rows = candidate.get("evaluation", {}).get("metrics", {}).get("rows", [])
        keys = [tuple(r.get(k) for k in fields) for r in rows]
        valid = bool(rows) and len(set(keys)) == len(keys) and all(None not in k for k in keys)
        return dict(zip(keys, rows, strict=True)), valid

    entries = []
    for n, c in sorted(candidates.items()):
        if n == 0:
            continue
        p = parents.get(n, "unknown")
        own, valid = keyed(c)
        reference, reference_valid = keyed(candidates.get(p, {}))
        label, reason = None, "Exact parent or complete score-row pairing unavailable"
        if not own or c.get("evaluation", {}).get("score") is None:
            label, reason = "unscored", "No stored scored evaluation"
        elif (
            valid
            and reference_valid
            and set(own) == set(reference)
            and not problems.get(n)
            and not problems.get(p)
            and candidates.get(p, {}).get("evaluation", {}).get("score") is not None
        ):
            label = "same_as_parent" if own == reference else "scored_change"
            reason = "All paired score-row fields compared exactly, without tolerance"
        entries.append(
            {
                "number": n,
                "parent": p,
                "label": label,
                "reason": reason,
                "rows": len(own),
                "parent_rows": len(reference),
                "declared": {k: c[k] for k in ("instruction", "summary") if k in c},
            }
        )
    counts = Counter(e["label"] or "unavailable" for e in entries)
    return {
        "experiment_denominator": len(entries),
        "counts": {
            k: counts[k] for k in ("same_as_parent", "scored_change", "unscored", "unavailable")
        },
        "experiments": entries,
        "note": "Baseline excluded. Equality covers every saved field of every keyed score row; "
        "equal aggregate scores alone do not qualify. Text only appears in declared; "
        "no experiment-budget or repair classification is inferred from declarations.",
    }


# Match execution syntax, not commands that merely read/diff/compile a predictor.
COMMAND_PREFIX = r"(?:^|[;&|\n({])\s*(?:(?:\w+=[^\s;&|]+|timeout\s+\d+|time)\s+)*"
SHELL_SCRIPT = re.compile(
    COMMAND_PREFIX + r"(?:python[\d.]*|bash|sh)\s+([\"']?)([^\s\"';|&()]+\.(?:py|sh))\1"
)


def _subprocess_scripts(source: str) -> list[str]:
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []
    scripts = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not node.args:
            continue
        if ast.unparse(node.func) not in {
            "subprocess.run",
            "subprocess.Popen",
            "subprocess.call",
            "subprocess.check_call",
            "subprocess.check_output",
        }:
            continue
        args = node.args[0]
        if isinstance(args, (ast.List, ast.Tuple)) and len(args.elts) > 1:
            interpreter, script = args.elts[:2]
            if (
                (
                    ast.unparse(interpreter) == "sys.executable"
                    or (
                        isinstance(interpreter, ast.Constant)
                        and isinstance(interpreter.value, str)
                        and re.fullmatch(r"python[\d.]*", interpreter.value)
                    )
                )
                and isinstance(script, ast.Constant)
                and isinstance(script.value, str)
            ):
                scripts.append(script.value)
    return scripts


def _target_kind(target: str, number: int | None) -> str:
    if number is not None and re.search(rf"^/work/worker_reviewer{number}/output(?:/|$)", target):
        return "candidate"
    if re.search(r"^/materials/baseline(?:/|$)|/baseline\w*/", target):
        return "baseline"
    if re.search(
        r"/(?:worker_reviewer\d+/output|parent[^/]*|reference_exp\d+)(?:/|$)", target
    ) or re.search(r"/parent\d+_predict\.py$", target):
        return "parent"
    return "unknown"


def _python_blocks(code: str) -> tuple[str, list[tuple[int, str]]]:
    """Separate executed Python from shell text, including non-executed cat heredocs."""
    blocks = []
    masked = list(code)
    for m in re.finditer(r"<<-?\s*(['\"]?)(\w+)\1[^\n]*\n(.*?)^\2\s*$", code, re.M | re.S):
        header = code[code.rfind("\n", 0, m.start()) + 1 : m.start()]
        if re.search(COMMAND_PREFIX + r"python[\d.]*\s+-\s*$", header):
            blocks.append((m.start(), m[3]))
        masked[m.start(3) : m.end()] = " " * (m.end() - m.start(3))
    shell = "".join(masked)
    for m in re.finditer(
        COMMAND_PREFIX + r"python[\d.]*\s+-c\s+(\"(?:\\.|[^\"\\])*\"|'[^']*')", shell, re.S
    ):
        blocks.append((m.start(), shlex.split(m[1])[0]))
        masked[m.start() : m.end()] = " " * (m.end() - m.start())
    return "".join(masked), blocks


def _python_imports(source: str, cwd: str, script: str | None = None) -> list[str]:
    """Resolve literal imports and small importlib loader helpers without importing code."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []
    bindings = {"__file__": script} if script else {}
    search = [posixpath.dirname(script) if script else cwd]

    def value(node):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            return node.value
        if isinstance(node, ast.Name):
            return bindings.get(node.id)
        if isinstance(node, ast.Attribute) and node.attr == "parent":
            base = value(node.value)
            return posixpath.dirname(base) if base else None
        if isinstance(node, ast.BinOp):
            left, right = value(node.left), value(node.right)
            if left is not None and right is not None:
                if isinstance(node.op, ast.Div):
                    return posixpath.join(left, right)
                if isinstance(node.op, ast.Add):
                    return left + right
        if isinstance(node, ast.Call):
            name = ast.unparse(node.func)
            if name in {"str", "Path", "pathlib.Path"} and node.args:
                return value(node.args[0])
            if isinstance(node.func, ast.Attribute) and node.func.attr in {"resolve", "absolute"}:
                return value(node.func.value)
        return None

    # Helpers count only when they both construct and execute a module.
    loaders = {}
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            calls = [n for n in ast.walk(node) if isinstance(n, ast.Call)]
            if any(ast.unparse(c.func).endswith(".exec_module") for c in calls):
                for c in calls:
                    if ast.unparse(c.func).endswith(".spec_from_file_location") and len(c.args) > 1:
                        for i, arg in enumerate(node.args.args):
                            if isinstance(c.args[1], ast.Name) and c.args[1].id == arg.arg:
                                loaders[node.name] = i
    targets = []
    executes_module = any(
        isinstance(n, ast.Call) and ast.unparse(n.func).endswith(".exec_module")
        for n in ast.walk(tree)
    )
    for node in sorted(
        ast.walk(tree), key=lambda n: (getattr(n, "lineno", 0), getattr(n, "col_offset", 0))
    ):
        if isinstance(node, ast.Assign):
            resolved = value(node.value)
            if resolved is not None:
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        bindings[target.id] = resolved
        if isinstance(node, ast.ImportFrom) and node.module == "predict":
            targets.append(posixpath.join(search[-1], "predict.py"))
        if isinstance(node, ast.Import) and any(n.name == "predict" for n in node.names):
            targets.append(posixpath.join(search[-1], "predict.py"))
        if not isinstance(node, ast.Call):
            continue
        name = ast.unparse(node.func)
        if name in {"sys.path.insert", "sys.path.append"} and node.args:
            directory = value(node.args[-1])
            if directory:
                search.append(posixpath.normpath(posixpath.join(cwd, directory)))
        index = loaders.get(name)
        if name.endswith(".spec_from_file_location") and executes_module:
            index = 1
        if index is not None and len(node.args) > index:
            path = value(node.args[index])
            if path:
                targets.append(posixpath.normpath(posixpath.join(cwd, path)))
        if name in {"importlib.import_module", "__import__"} and node.args:
            if value(node.args[0]) == "predict":
                targets.append(posixpath.join(search[-1], "predict.py"))
    return sorted(set(targets))


def executions(run: Path, options: dict) -> dict:
    """Find reviewer predictor invocations recorded in RPC tool logs."""
    patterns = options.get("prediction_script_patterns", [r"(?:^|/)(?:parent\d+_)?predict\.py$"])
    calls = tool_calls(run)
    reviewers = [c for c in calls if c["role"] in {"experiment_reviewer", "finish_reviewer"}]
    sessions = {(c["role"], c["instance"]) for c in reviewers}
    evidence = []
    for call in reviewers:
        if call["tool"] not in {"bash", "codemode"}:
            continue
        args = call["arguments"]
        code = args.get("command", args.get("code", ""))
        shell, blocks = _python_blocks(code)
        matches = [(m.start(), m[2]) for m in SHELL_SCRIPT.finditer(shell)]
        matches += [
            (pos, script) for pos, source in blocks for script in _subprocess_scripts(source)
        ]
        if re.search(r"run\s*\(\s*\)\s*\{[^}]*python", shell):
            matches += [(m.start(), m[1]) for m in re.finditer(r"(?m)^run\s+([^\s]+\.py)\b", shell)]
        for position, script in matches:
            cwd = call.get("cwd")
            for cd in re.finditer(r"\bcd\s+['\"]?([^\s'\";&|]+)", shell[:position]):
                cwd = posixpath.normpath(posixpath.join(cwd or "", cd[1]))
            path = posixpath.normpath(posixpath.join(cwd or "", script))
            targets = []
            mode = "direct"
            if any(re.search(p, path) for p in patterns):
                targets.append(path)
            elif path.startswith("/work/") and path.endswith(".py"):
                # Inspect only the invoked script within this run's saved workspace.
                # No imports or execution, no following arbitrary external input paths.
                local = run / path.lstrip("/")
                if local.is_file() and local.resolve().is_relative_to((run / "work").resolve()):
                    text = local.read_text()
                    targets = [
                        t
                        for t in _python_imports(text, cwd or "", path)
                        if any(re.search(p, t) for p in patterns)
                    ]
                    if targets:
                        mode = "indirect_import"
                    elif (
                        re.search(
                            r"subprocess\.(?:run|Popen|call|check_call|check_output)\s*\(", text
                        )
                        and any(re.search(p, "predict.py") for p in patterns)
                        and "predict.py" in text
                    ):
                        mode = "indirect_static"
                        targets += re.findall(
                            r"(?:/materials/baseline|/work/worker_reviewer\d+/output)(?:/predict\.py)?",
                            text,
                        )
                        # Common script-relative candidate/parent bindings, not free-text claims.
                        if re.search(
                            r"(?m)^\w+\s*=\s*(?:HERE\.parent|W\d+)\s*/\s*['\"]output['\"]", text
                        ):
                            targets.append(
                                f"/work/worker_reviewer{call['experiment']}/output/predict.py"
                            )
                        if re.search(r"(?m)^\w+\s*=\s*HERE\s*/\s*['\"]parent_snapshot['\"]", text):
                            targets.append(
                                posixpath.join(
                                    posixpath.dirname(path), "parent_snapshot/predict.py"
                                )
                            )
                        if not targets:
                            targets.append("unknown")
            for target in sorted(set(targets)):
                n = call.get("experiment")
                kind = _target_kind(target, n)
                evidence.append(
                    {**call, "script": path, "target": target, "target_kind": kind, "match": mode}
                )
        for position, source in blocks:
            cwd = call.get("cwd") or ""
            for cd in re.finditer(r"\bcd\s+['\"]?([^\s'\";&|]+)", shell[:position]):
                cwd = posixpath.normpath(posixpath.join(cwd, cd[1]))
            for target in _python_imports(source, cwd):
                if not any(re.search(p, target) for p in patterns):
                    continue
                evidence.append(
                    {
                        **call,
                        "script": None,
                        "target": target,
                        "target_kind": _target_kind(target, call.get("experiment")),
                        "match": "python_import",
                    }
                )
    experiments = sorted(
        {
            e["experiment"]
            for e in evidence
            if e["role"] == "experiment_reviewer" and e["experiment"] is not None
        }
    )
    return {
        "status": "available" if reviewers else "unavailable",
        "prediction_script_patterns": patterns,
        "reviewer_session_denominator": len(sessions),
        "experiment_reviewer_denominator": len(
            {s for s in sessions if s[0] == "experiment_reviewer"}
        ),
        "executing_session_count": len({(e["role"], e["instance"]) for e in evidence}),
        "executing_experiment_reviewer_sessions": len(
            {(e["role"], e["instance"]) for e in evidence if e["role"] == "experiment_reviewer"}
        ),
        "executing_experiments": experiments,
        "candidate_experiments": sorted(
            {
                e["experiment"]
                for e in evidence
                if e["target_kind"] == "candidate" and e["experiment"] is not None
            }
        ),
        "baseline_only_experiments": [
            n
            for n in experiments
            if {e["target_kind"] for e in evidence if e["experiment"] == n} == {"baseline"}
        ],
        "evidence": evidence,
        "note": "Static execution syntax in tool arguments; includes failed attempts. "
        "Matches distinguish direct entrypoints, indirect_static subprocess scripts, "
        "python_import inline imports and indirect_import scripts loading predictor code. "
        "Invoked workspace scripts are inspected without execution; log-only checks do not count. "
        "Computed dispatch/imports are not exhaustively resolved. Module lint/compilation "
        "and read/diff commands are excluded. Counts use role workspace instances, "
        "not individual requests or repair launches.",
    }


def attach(run: Path, out: Path, report: dict, options: dict) -> dict:
    report["experiment_outcomes"] = outcomes(run, report)
    report["reviewer_execution"] = executions(run, options)
    labels = {e["number"]: e for e in report["experiment_outcomes"]["experiments"]}
    for field in ("experiments", "paired_experiments"):
        for experiment in report.get(field, []):
            if experiment["number"] in labels:
                experiment["outcome_label"] = labels[experiment["number"]]["label"]
    with (out / "report.md").open("a") as stream:
        outcomes_report = report["experiment_outcomes"]
        review = report["reviewer_execution"]
        stream.write("\n## Experiment outcomes\n\n" + outcomes_report["note"] + "\n")
        stream.write(
            f"Counts (denominator={outcomes_report['experiment_denominator']}): "
            f"{outcomes_report['counts']}\n"
        )
        for e in outcomes_report["experiments"]:
            stream.write(f"- {e['number']} / parent {e['parent']}: {e['label']}; {e['reason']}\n")
        stream.write("\n## Reviewer prediction execution\n\n" + review["note"] + "\n")
        stream.write(
            f"Status: {review['status']}; "
            f"{review['executing_experiment_reviewer_sessions']}/"
            f"{review['experiment_reviewer_denominator']} experiment reviewer sessions; "
            f"{review['executing_session_count']}/{review['reviewer_session_denominator']} "
            f"all reviewer sessions; experiments={review['executing_experiments']}; "
            f"candidate={review['candidate_experiments']}; "
            f"baseline-only={review['baseline_only_experiments']}.\n"
        )
        for e in review["evidence"]:
            stream.write(
                f"- {e['file']}:{e['line']}: {e['target_kind']} {e['target']} "
                f"({e['match']}; script={e['script']})\n"
            )
    return report
