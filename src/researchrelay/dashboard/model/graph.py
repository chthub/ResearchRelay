"""Read the experiment graph written at closeout; the run directory itself has no such file.

The file sits next to the run: `<dir>/<name>-closeout/experiment-graph.json`.
Its schema is described in docs/architecture.md. Only number, parent and kind are required; other
fields that are missing or malformed are dropped with a warning, so a sparse file still renders.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

from ...harness.runfiles import read_json
from .facts import ENDED_STATUS

GRAPH_FILE = "experiment-graph.json"
KINDS = {"candidate", "study"}
STATUSES = {"scored", "under_review", "accepted", "not_accepted"}
CONCLUSIONS = {"supported", "refuted", "inconclusive"}
CONTROLS = {"better", "indistinguishable", "worse"}
TEXT_FIELDS = ("family", "method", "versus")


class GraphError(ValueError):
    """The file cannot be drawn; the message is shown in the view as one line."""


def graph_file(run) -> Path | None:
    """The closeout file of the run, or of an earlier segment when the latest has none."""
    for part in (run, *reversed(run.segments)):
        root = part.metadata_root
        path = root.parent / f"{root.name}-closeout" / GRAPH_FILE
        if path.is_file():
            return path
    return None


def _int(value) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _number(value) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value) if math.isfinite(value) else None


def _choice(item: dict, key: str, allowed: set[str], where: str, warnings: list[str]):
    value = item.get(key)
    if value is None:
        return None
    if value in allowed:
        return value
    warnings.append(f"{where}: {key} {value!r} is not one of {', '.join(sorted(allowed))}")
    return None


def _experiment(item, index: int, warnings: list[str]) -> dict:
    if not isinstance(item, dict):
        raise GraphError(f"experiments[{index}] is not an object")
    number, parent, kind = _int(item.get("number")), _int(item.get("parent")), item.get("kind")
    if number is None or number < 1:
        raise GraphError(f"experiments[{index}] needs a positive integer number")
    where = f"experiment {number}"
    if parent is None or parent < 0:
        raise GraphError(f"{where} needs an integer parent (0 for the baseline)")
    if kind not in KINDS:
        raise GraphError(f"{where} needs kind candidate or study")
    row: dict = {"number": number, "parent": parent, "kind": kind}
    row["status"] = _choice(item, "status", STATUSES, where, warnings)
    row["conclusion"] = _choice(item, "conclusion", CONCLUSIONS, where, warnings)
    row["control"] = _choice(item, "control", CONTROLS, where, warnings)
    for key in ("score", "control_gain"):
        row[key] = _number(item.get(key))
        if item.get(key) is not None and row[key] is None:
            warnings.append(f"{where}: {key} is not a number")
    for key in TEXT_FIELDS:
        value = item.get(key)
        row[key] = value.strip() or None if isinstance(value, str) else None
    return row


def _relations(items, numbers: set[int], warnings: list[str]) -> list[dict]:
    rows = []
    for index, item in enumerate(items if isinstance(items, list) else []):
        source = _int(item.get("from")) if isinstance(item, dict) else None
        kind = item.get("type") if isinstance(item, dict) else None
        if source not in numbers or not isinstance(kind, str) or not kind:
            warnings.append(f"relations[{index}] needs a known from and a type; skipped")
            continue
        targets = item.get("to")
        targets = targets if isinstance(targets, list) else [targets]
        known = [t for t in map(_int, targets) if t in numbers and t != source]
        if len(known) != len(targets):
            warnings.append(f"relations[{index}]: unknown targets skipped")
        note = item.get("note")
        if known:
            rows.append(
                {
                    "from": source,
                    "to": known,
                    "type": kind,
                    "note": note.strip() or None if isinstance(note, str) else None,
                }
            )
    return rows


def parse_graph(data) -> tuple[dict, list[str]]:
    """Normalise the file; raise GraphError when the structure cannot be drawn."""
    if not isinstance(data, dict) or not isinstance(data.get("experiments"), list):
        raise GraphError("the file needs an experiments list")
    warnings: list[str] = []
    experiments = [_experiment(item, i, warnings) for i, item in enumerate(data["experiments"])]
    by_number = {row["number"]: row for row in experiments}
    if len(by_number) != len(experiments):
        raise GraphError("experiment numbers repeat")
    for row in experiments:
        seen, at = {row["number"]}, row["parent"]
        while at:
            if at not in by_number:
                raise GraphError(f"experiment {row['number']}: parent {at} is not in the file")
            if at in seen:
                raise GraphError(f"experiment {row['number']}: the parent chain loops")
            seen.add(at)
            at = by_number[at]["parent"]
    graph: dict = {
        "baseline_score": _number(data.get("baseline_score")),
        "note": data["note"].strip() or None if isinstance(data.get("note"), str) else None,
        "experiments": sorted(experiments, key=lambda row: row["number"]),
        "relations": _relations(data.get("relations"), set(by_number), warnings),
    }
    for key in ("selected", "best"):
        value = _int(data.get(key))
        if data.get(key) is not None and value not in by_number:
            warnings.append(f"{key} {data.get(key)!r} is not an experiment in the file")
            value = None
        graph[key] = value
    return graph, warnings


def graph_view(run) -> dict:
    state = read_json(run.path / "state.json") or read_json(run.path / "result.json")
    ended = (run.path / "result.json").exists() or state.get("status") in ENDED_STATUS
    view: dict = {"ended": ended, "graph": None, "error": None, "warnings": []}
    path = graph_file(run)
    if path is None:
        return view
    try:
        graph, view["warnings"] = parse_graph(json.loads(path.read_text("utf-8")))
    except (OSError, UnicodeDecodeError) as error:
        view["error"] = f"{GRAPH_FILE} could not be read: {error}"
    except json.JSONDecodeError as error:
        view["error"] = f"{GRAPH_FILE} is not valid JSON: {error}"
    except GraphError as error:
        view["error"] = f"{GRAPH_FILE}: {error}"
    else:
        view["graph"] = graph
    return view
