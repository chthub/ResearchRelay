"""Turn run facts into the JSON the page reads. Codes only: display text lives in the page."""

from __future__ import annotations

import re
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

from ...harness.runfiles import continuation_source, lineage_runs, read_json
from ...harness.task import RESPONSE_FIELDS
from ..profile import lookup
from ..slurm import job_state
from . import gpu
from .facts import (
    ENDED_STATUS,
    lineage_roles,
    path_profile,
    runtime_config,
    stamp,
)
from .health import health


class NotFound(LookupError):
    """The request named something this run does not have."""


def title(text: str | None) -> str:
    """The instruction's first sentence, without paths: enough to tell experiments apart."""
    value = re.sub(r"\s+", " ", text or "").strip()
    match = re.search(r"[.;](?:\s|$)|[\u3002\uff1b]", value[6:])
    if match:
        value = value[: match.start() + 6]
    return re.sub(r"/[\w./{},-]+", "", value).strip(" :.;")[:180]


def timestamp(value) -> float | None:
    try:
        return datetime.fromisoformat(str(value).replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


def number(value) -> float | None:
    return value if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def score_of(evaluation: dict, metrics: dict, profile: dict) -> float | None:
    if evaluation.get("valid") is not True:
        return None
    shown = number(lookup({"metrics": metrics}, profile["score"].get("path")))
    return shown if shown is not None else number(evaluation.get("score"))


def baseline_of(metrics: dict, baseline: dict, profile: dict) -> float | None:
    shown = number(lookup({"metrics": metrics}, profile.get("baseline_path")))
    if shown is not None:
        return shown
    return score_of(baseline, baseline.get("metrics") or {}, profile)


def request_stats(trail: list[dict]) -> dict:
    """One provider call writes a start and an end event; count starts."""
    calls: Counter = Counter()
    failed = total = covered = 0
    usd = 0.0
    for event in trail:
        if event.get("type") != "model_request":
            continue
        data = event.get("data") or {}
        if data.get("phase") == "start":
            total += 1
            calls[event.get("experiment")] += 1
        elif data.get("phase") == "end":
            failed += data.get("outcome") != "success"
            cost = event.get("cost")
            if isinstance(cost, dict) and number(cost.get("total")) is not None:
                usd += cost["total"]
                covered += 1
    return {
        "total": total,
        "failed": failed,
        "by_experiment": calls,
        "usd": usd,
        "covered": covered,
    }


def last_activity_age(run) -> float | None:
    stamps = [stamp(run.path / name) for name in ("events.jsonl", "state.json")]
    return time.time() - max(stamps) if any(stamps) else None


def elapsed_of(state: dict, ended: bool, run) -> float | None:
    value = number(state.get("elapsed_seconds"))
    if value is None:
        return None
    if not ended:
        value += max(0.0, time.time() - stamp(run.path / "state.json"))
    if run.segments:
        # The latest state already includes its ancestors; add only other branches.
        lineage = {run.path, *lineage_runs(run.path, legacy=True)}
        for part in run.segments:
            if part.path in lineage:
                continue
            branch = read_json(part.path / "state.json") or read_json(part.path / "result.json")
            previous = number((branch.get("continuation") or {}).get("previous_elapsed_seconds"))
            elapsed = number(branch.get("elapsed_seconds"))
            if elapsed is not None:
                value += max(0.0, elapsed - (previous or 0))
    return value


def experiment_score(e: dict, facts: dict, profile: dict) -> tuple[float | None, float | None]:
    # These scores feed candidate rankings, filters, and the best-over-time chart.
    if e["kind"] == "study":
        return None, None
    metrics = e["metrics"]
    score = score_of(e["evaluation"], metrics, profile)
    base = baseline_of(metrics, facts["baseline"], profile)
    gain = score - base if score is not None and base is not None else None
    return score, gain


def stage_spans(facts: dict, stage: str) -> dict[int, list[dict]]:
    grouped = defaultdict(list)
    for span in facts["timing"].get("timeline") or []:
        if span["stage"] == stage:
            grouped[span["experiment"]].append(span)
    return grouped


def experiment_rows(facts: dict, profile: dict) -> list[dict]:
    rows = []
    spans = stage_spans(facts, "assumption")
    roles = {r["id"]: r for r in facts["roles"]}
    ended = facts["ended"]
    now = time.time()
    selected = (facts["selection"] or {}).get("number")
    baseline = facts["baseline"]
    base_score = number(baseline.get("score")) if baseline.get("valid") is True else None
    running = set(facts["state"].get("running_experiments", []))
    contributed = {
        claim["experiment"] for claim in facts["state"].get("contributions", [])
        if claim["status"] == "accepted"
    }
    jobs = defaultdict(list)
    for job in gpu.view(facts["gpu_jobs"], now):
        jobs[job["experiment"]].append(job)
    for e in facts["experiments"]:
        metrics = e["metrics"]
        score, gain = experiment_score(e, facts, profile)
        evaluation = e["evaluation"]
        canonical = number(evaluation.get("score")) if evaluation.get("valid") is True else None
        # Compare evaluator scores. A profile may show a raw metric, and `passed` is a goal verdict.
        relation = (
            int(canonical > base_score) - int(canonical < base_score)
            if e["kind"] != "study" and canonical is not None and base_score is not None
            else None
        )
        nodes = e["nodes"]
        if e["completed"] or e["design_rejected"]:
            state = "done"
        elif ended:
            state = "unfinished"
        elif e["n"] in running or "active" in nodes.values():
            state = "active"
        else:
            state = "waiting"
        stage = next((k for k, v in nodes.items() if v in {"active", "stopped"}), None)
        members = [roles[i] for i in e["members"] if i in roles]
        span = spans.get(e["n"], [])
        starts = [s["start"] for s in span] or [m["first"] for m in members if m["first"]]
        ends = [s["end"] for s in span] or [m["last"] for m in members if m["last"]]
        start = min(starts, default=None)
        end = now if state == "active" else max(ends, default=None)
        view = {"metrics": metrics, "review": e["review"], "evaluation": e["evaluation"]}
        extra = []
        for column in profile["columns"]:
            value = lookup(view, column.get("path"))
            extra.append((column.get("map") or {}).get(value, value))
        rows.append(
            {
                "n": e["n"],
                "title": title(e["question"]),
                "state": state,
                "stage": stage,
                "stage_code": e["stage"],
                "score": score,
                "gain": gain,
                "baseline_relation": relation,
                "accepted": e["accepted"],
                "kind": e["kind"],
                "review_status": e["review_status"],
                "selected": e["n"] == selected,
                **({"has_contribution": True} if e["n"] in contributed else {}),
                "attempts": e["attempts"],
                "repairs": e["repair_round"],
                "start": start,
                "duration_s": end - start if start and end else None,
                "extra": extra,
                "issue": bool(e["issue"]),
                "gpu": gpu.totals(jobs[e["n"]]),
            }
        )
    return rows


RECENT = {
    "experiment_dispatch",
    "worker_start",
    "worker_end",
    "scoring_end",
    "review_end",
    "final_review_end",
    "delivery_end",
    "run_interrupt",
}


def recent_events(trail: list[dict], limit: int = 4) -> list[dict]:
    found = []
    for event in reversed(trail):
        if event.get("type") in RECENT:
            found.append(
                {
                    "kind": event["type"],
                    "n": event.get("experiment"),
                    "at": timestamp(event.get("timestamp")),
                }
            )
            if len(found) == limit:
                break
    return found


def attention(summary: dict, stats: dict, facts: dict) -> list[dict]:
    items = []
    state = summary["health"]["state"]
    bad = state in {"interrupted", "failed"}
    rows = summary["experiments"]
    numbers = {r["n"] for r in rows}
    numbered = {k: v for k, v in stats["by_experiment"].items() if k in numbers}
    if numbered and stats["total"] >= 100:
        worst, count = max(numbered.items(), key=lambda item: item[1])
        # One experiment doing several times its fair share is what stopped run 8348514.
        if count / stats["total"] >= max(0.25, 2 / len(numbered)):
            items.append(
                {
                    "code": "call_share",
                    "tone": "bad" if bad else "warn",
                    "n": worst,
                    "value": count,
                    "of": stats["total"],
                }
            )
    if state == "stalled":
        items.append({"code": summary["health"]["reason"], "tone": "warn"})
    unfinished = [r["n"] for r in rows if r["state"] == "unfinished"]
    if unfinished:
        items.append({"code": "unfinished", "tone": "warn", "items": unfinished})
    if facts["ended"] and (facts["selection"] or {}).get("number") is None:
        items.append({"code": "no_selection", "tone": "warn"})
    result = summary["result"]
    if result["goal_met"] is False and not bad:
        items.append({"code": "goal_missed", "tone": "warn", "target": result["target"]})
    issues = [e["n"] for e in facts["experiments"] if e["issue"]]
    if issues and not facts["ended"]:
        items.append({"code": "issues", "tone": "warn", "items": issues})
    compared = [r["baseline_relation"] for r in rows if r["baseline_relation"] is not None]
    if facts["ended"] and compared:
        above = compared.count(1)
        items.append({"code": "above_baseline", "tone": "ok", "value": above, "of": len(compared)})
    if stats["failed"]:
        items.append(
            {
                "code": "failed_requests",
                "tone": "idle",
                "value": stats["failed"],
                "of": stats["total"],
            }
        )
    return items


def segment_rows(run) -> list[dict]:
    parts = run.segments
    parents = {part.path: continuation_source(part.path, legacy=True) for part in parts}
    names = {part.path: part.name for part in parts}
    rows = []
    for part in parts:
        state = read_json(part.path / "state.json") or read_json(part.path / "result.json")
        ended = (part.path / "result.json").exists() or state.get("status") in ENDED_STATUS
        trail = part.records.events.update()
        times = [at for e in trail if (at := timestamp(e.get("timestamp"))) is not None]
        runtime = runtime_config(part)
        auth = runtime.get("auth_file")
        account = Path(auth).parent.name if isinstance(auth, str) else None
        parent = parents[part.path]
        error = state.get("error")
        dead = (
            ended
            and (bool(error) or state.get("status") == "failed")
            and part.path not in parents.values()
            and parent is not None
            and any(
                parents[other.path] == parent and other.started() > part.started()
                for other in parts
            )
        )
        calls = request_stats(trail)["total"]
        if not any(e.get("type") == "model_request" for e in trail):
            previous = (state.get("continuation") or {}).get("previous_model_calls", 0)
            calls = max(0, (state.get("model_calls") or 0) - previous)
        rows.append(
            {
                "name": part.name,
                "job": part.job,
                "account": account,
                "source": names.get(parent),
                "start": times[0] if times else part.started(),
                "end": (times[-1] if times else stamp(part.path / "result.json"))
                if ended
                else None,
                "status": state.get("status"),
                "error": error.get("message") if isinstance(error, dict) else error,
                "requests": calls,
                "dead_branch": dead,
                "latest": part.path == run.path,
            }
        )
    return rows


def summary(run, profiles) -> dict:
    facts = run.facts()
    state = facts["state"]
    task = str(facts["task"].get("name") or "")
    profile = profiles.for_run(run, task)
    ended = facts["ended"]
    rows = experiment_rows(facts, profile)
    stats = request_stats(run.trail() if run.segments else facts["trail"])
    config = facts["config"]
    limit = config.get("candidates")
    age = None if ended else last_activity_age(run)
    job = job_state(run.job)
    scored = [r for r in rows if r["score"] is not None]
    best = max(scored, key=lambda r: r["score"], default=None)
    baseline = baseline_of(
        next((
            e["metrics"] for e in facts["experiments"]
            if e["kind"] != "study" and e["evaluation"].get("valid")
        ), {}),
        facts["baseline"],
        profile,
    )
    usd = stats["usd"] if stats["covered"] else None
    total = stats["total"] or None
    if usd is None and ended and facts["roles"]:
        # Runs from before typed request events only have costs in their trajectories.
        totals = run.usage()["including_sources" if run.segments else "current"]["totals"]
        usd = (totals.get("cost_usd") or {}).get("total")
        total = totals.get("requests")
    value = {
        "rev": run.rev(),
        "name": run.name,
        "segments": segment_rows(run),
        "task": task,
        "job": {"id": run.job, "state": job},
        "health": health(
            status=state.get("status"),
            ended=ended,
            goal_met=state.get("goal_met"),
            error=state.get("error"),
            age_s=age,
            job_state=job,
            stall_after_s=profile["stall_after_s"],
        ),
        "clock": {
            "elapsed_s": elapsed_of(state, ended, run),
            "limit_s": number(state.get("effective_seconds", facts["runtime"].get("seconds"))),
            "first_event": next(
                (timestamp(e.get("timestamp")) for e in facts["trail"] if e.get("timestamp")), None
            ),
        },
        "phase": state.get("phase"),
        "result": {
            "best": best and {"n": best["n"], "score": best["score"], "gain": best["gain"]},
            "selected": (facts["selection"] or {}).get("number"),
            "baseline": baseline,
            "target": profile.get("target"),
            "goal_met": state.get("goal_met"),
            "delivered": state.get("delivered"),
            **(
                {
                    "contributions": [
                        {
                            key: claim[key]
                            for key in (
                                "kind",
                                "experiment",
                                "status",
                                "statement",
                                "versus",
                                "checked",
                                "checked_attempts",
                                "feedback",
                                "decided_by",
                                "reason",
                            )
                            if key in claim
                        }
                        for claim in state["contributions"]
                    ]
                }
                if "contributions" in state
                else {}
            ),
        },
        "budget": {
            "experiments": {
                "done": sum(r["state"] == "done" for r in rows),
                "active": sum(r["state"] == "active" for r in rows),
                "waiting": sum(r["state"] == "waiting" for r in rows),
                "unfinished": sum(r["state"] == "unfinished" for r in rows),
                "submitted": len(rows),
                "limit": limit,
            },
            "model_calls": {
                "used": stats["total"] if run.segments else state.get("model_calls"),
                "limit": config.get("model_calls"),
            },
            "max_workers": config.get("max_workers"),
        },
        "cost": {"usd": usd, "requests": total},
        "gpu": gpu.totals(gpu.view(facts["gpu_jobs"], time.time())),
        "experiments": rows,
        "recent": recent_events(facts["trail"]),
        "profile": {
            "score_label": profile["score"].get("label"),
            "columns": [
                {"label": c.get("label"), "format": c.get("format")} for c in profile["columns"]
            ],
            "notes": profile["notes"],
        },
        "ended": ended,
    }
    value["attention"] = attention(value, stats, facts)
    return value


def card(run, profiles) -> dict:
    """One list row from state.json and the event log, without parsing sessions."""
    rev = run.rev()
    if run.card and run.card[0] == rev and run.card[1]["ended"]:
        return run.card[1]
    state = read_json(run.path / "state.json") or read_json(run.path / "result.json")
    task = str(read_json(run.path / "task-view.json").get("name") or "")
    profile = profiles.for_run(run, task)
    ended = (run.path / "result.json").exists() or state.get("status") in ENDED_STATUS
    latest: dict[int, dict] = {}
    for item in [*state.get("history", []), state.get("latest") or {}]:
        if isinstance(item, dict) and isinstance(item.get("number"), int) and item["number"] != 0:
            latest[item["number"]] = item
    baseline_eval = read_json(run.path / "work/baseline-evaluation.json")
    done = 0
    best = None
    for item in latest.values():
        if item.get("evaluation_stale"):
            continue
        review = item.get("review") or {}
        status = item.get("status")
        done += (
            status in {"scored", "accepted", "not_accepted"}
            if status else bool(
                item.get("accepted") or item.get("retries_exhausted")
                or review.get("verdict") in {"approve", "reject"} or not item.get("candidate")
            )
        )
        if item.get("kind") == "study":
            continue
        evaluation = item.get("evaluation") or {}
        metrics = evaluation.get("metrics") or {}
        score = score_of(evaluation, metrics, profile)
        if score is not None and (best is None or score > best[0]):
            base = baseline_of(metrics, baseline_eval, profile)
            best = (score, None if base is None else score - base, item["number"])
    stats = request_stats(run.trail())
    age = None if ended else last_activity_age(run)
    job = None if ended else job_state(run.job)
    runtime = runtime_config(run)
    active = state.get("running_experiments", state.get("pending_experiments"))
    value = {
        "name": run.name,
        "task": task,
        "health": health(
            status=state.get("status"),
            ended=ended,
            goal_met=state.get("goal_met"),
            error=state.get("error"),
            age_s=age,
            job_state=job,
            stall_after_s=profile["stall_after_s"],
        ),
        "goal_met": state.get("goal_met"),
        "best": best and best[0],
        "gain": best[1] if best else None,
        "best_n": best and best[2],
        "selected": (state.get("selection") or {}).get("number"),
        "delivered": state.get("delivered"),
        "done": done,
        "active": (
            sum((item.get("number") if isinstance(item, dict) else item) != 0 for item in active)
            if isinstance(active, list) and not ended
            else 0
        ),
        "limit": runtime.get("candidates"),
        "calls": stats["total"] if run.segments else state.get("model_calls"),
        "calls_limit": runtime.get("model_calls"),
        "usd": stats["usd"] if stats["covered"] else None,
        "elapsed_s": elapsed_of(state, ended, run),
        "mtime": max(stamp(run.path / "events.jsonl"), stamp(run.path)),
        "ended": ended,
    }
    run.card = (rev, value)
    return value


def experiment_detail(run, profiles, n: int) -> dict:
    facts = run.facts()
    e = next((row for row in facts["experiments"] if row["n"] == n), None)
    if e is None:
        raise NotFound("unknown experiment")
    roles = {r["id"]: r for r in facts["roles"]}
    return {
        "n": n,
        "question": e["question"],
        "kind": e["kind"],
        "review_status": e["review_status"],
        "study_question": e["study_question"],
        "conclusion": e["conclusion"],
        "statement": e["statement"],
        "reported_metrics": e["reported_metrics"],
        "evaluation": e["evaluation"],
        "review": e["review"],
        "metrics": e["metrics"],
        "issue": e["issue"],
        "attempts": e["attempts"],
        "repairs": e["repair_round"],
        "retries_exhausted": e["retries_exhausted"],
        "execution": e["execution"],
        "gpu_jobs": [j for j in gpu.view(facts["gpu_jobs"], time.time()) if j["experiment"] == n],
        "members": [
            {
                "id": i,
                "role": roles[i]["role"],
                "scope": roles[i]["scope"],
                "calls": roles[i]["calls"],
                "active": roles[i]["active"],
            }
            for i in e["members"]
            if i in roles
        ],
    }


def planner_waits(trail: list[dict]) -> list[dict]:
    """Planning turns that ended without new experiments while others were still running."""
    return [
        {"at": timestamp(event.get("timestamp")), "text": event.get("text")}
        for event in trail
        if event.get("type") == "planning_end" and event.get("wait")
    ]


def wait_turns(instances: list[dict], waits: list[dict]) -> None:
    """Mark the planner turn each wait closed: the last one that started before the event."""
    starts = [
        (turn[0], row, k)
        for row in instances
        if row["role"] == "planner"
        for k, turn in enumerate(row.get("turns") or [])
    ]
    for wait in waits:
        before = [s for s in starts if wait["at"] is not None and s[0] <= wait["at"]]
        if before:
            _, row, k = max(before, key=lambda s: s[0])
            row.setdefault("waits", {})[str(k)] = wait["text"]


def timeline(run, profiles) -> dict:
    facts = run.facts()
    profile = profiles.for_run(run, str(facts["task"].get("name") or ""))
    visible_roles = (
        lineage_roles(facts["roles"], set(lineage_runs(run.path, legacy=True)))
        if run.segments
        else facts["roles"]
    )
    roles = {r["id"]: r for r in visible_roles}
    spans = stage_spans(facts, "scoring")

    def score_at(e: dict) -> float | None:
        """When the current score appeared; old runs without timed events use the last reply."""
        ends = [s["end"] for s in spans.get(e["n"], [])]
        ends = ends or [roles[i]["last"] for i in e["members"] if roles.get(i, {}).get("last")]
        return max(ends, default=None)

    keep = ("id", "role", "first", "last", "active", "turns", "scope", "calls", "tokens", "origin")
    scored_members = {
        member for e in facts["experiments"] if e["review_status"] == "scored"
        for member in e["members"]
    }
    instances = []
    for role in visible_roles:
        row = {k: role.get(k) for k in keep}
        if role["id"] in scored_members:
            row["active"] = False
        row["origin"] = bool(role.get("origin"))
        instances.append(row)
    wait_turns(instances, planner_waits(run.trail() if run.segments else facts["trail"]))
    experiments = []
    for e in facts["experiments"]:
        score, gain = experiment_score(e, facts, profile)
        experiments.append(
            {
                "n": e["n"], "members": e["members"], "score": score, "kind": e["kind"],
                "gain": gain, "score_at": None if e["kind"] == "study" else score_at(e),
            }
        )
    return {
        "rev": run.rev(),
        "ended": facts["ended"],
        "server_time": time.time(),
        "pauses": facts["pauses"],
        "instances": instances,
        "experiments": experiments,
        "stages": (facts["timing"] or {}).get("stages") or {},
        "gpu_jobs": gpu.view(facts["gpu_jobs"], time.time()),
        "timing_source": (facts["timing"] or {}).get("source"),
    }


def _short(path) -> str | None:
    """Hide the host prefix: the page shows where inside the run, not whose machine."""
    if not path:
        return path
    text = str(path)
    home = str(Path.home())
    if text.startswith(home):
        return "~" + text[len(home) :]
    parts = text.split("/")
    return "…/" + "/".join(parts[-3:]) if text.startswith("/") and len(parts) > 5 else text


def config_view(run, _profiles) -> dict:
    facts = run.facts()
    config = facts["config"]
    task = str(facts["task"].get("name") or "")
    single = facts["state"].get("loop") == "single"
    roles = {}
    for name, role in (config.get("roles") or {}).items():
        compaction = role.get("compaction") or {}
        override = (compaction.get("modelOverrides") or {}).get(
            f"{role.get('provider')}/{role.get('model')}", {}
        )
        merged = {k: v for k, v in {**compaction, **override}.items() if k != "modelOverrides"}
        extensions = [
            e if isinstance(e, str) else f"{e.get('mount')}/{e.get('load')}"
            for e in role.get("extensions") or []
        ]
        roles[name] = {
            "provider": role.get("provider"),
            "model": role.get("model"),
            "thinking": role.get("thinking"),
            "context_window": role.get("context_window"),
            "tools": role.get("default_tools"),
            "extensions": [_short(e) for e in extensions],
            "skills": [_short(s) for s in role.get("skills") or []],
            "compaction": merged,
            "network": role.get("network"),
        }
    actual: dict[str, set] = {}
    for row in facts["roles"]:
        shown = " · ".join(str(v) for v in (row.get("model"), row.get("thinking")) if v)
        actual.setdefault(row["role"], set()).add(shown)
    return {
        "task": task,
        "roles": roles,
        "actual": {k: sorted(v) for k, v in actual.items()},
        "limits": {
            "candidates": config.get("candidates"),
            "max_workers": config.get("max_workers"),
            "max_worker_retries": config.get("max_worker_retries"),
            "cpus": config.get("cpus"),
            "model_calls": config.get("model_calls"),
            "seconds": facts["state"].get("effective_seconds", facts["runtime"].get("seconds")),
            "planner_mode": None if single else facts["runtime"].get("planner_mode"),
        },
        "baseline": _short(config.get("baseline")),
        "instances": [
            {"id": r["id"], "role": r["role"], "scope": r["scope"]} for r in facts["roles"]
        ],
    }


# Per-instance provider socket directories (older runs used the vecbox- prefix).
_SANDBOX_TMP = re.compile(r"/tmp/(vec|relay)box-[^/]+")


def _neutral(source: str | None) -> str | None:
    """Same place for every role once the instance's own folder name is set aside."""
    if not source:
        return source
    text = re.sub(r"/(agents|sessions|work)/[^/]+", r"/\1/<instance>", source)
    return _SANDBOX_TMP.sub(r"/tmp/\1box-<instance>", text)


def paths_view(run, picks: dict[str, str]) -> dict:
    """Same files for all roles, per-role copies at one path, then each role's extras."""
    facts = run.facts()
    root = str(run.path.resolve())

    def shown(source: str | None) -> str | None:
        if not source:
            return source
        return _short(_SANDBOX_TMP.sub(r"/tmp/\1box-<instance>", source.replace(root, "run", 1)))

    roles = []
    for name in RESPONSE_FIELDS:
        rows = [r for r in facts["roles"] if r["role"] == name]
        if not rows:
            continue
        rows.sort(key=lambda r: r["request_time"])
        usual = [r for r in rows if r["scope"] != "design"] or rows
        row = next((r for r in rows if r["id"] == picks.get(name)), usual[-1])
        profile = path_profile(run, row, facts["config"])
        roles.append(
            {
                "role": name,
                "instance": row["id"],
                "instances": [r["id"] for r in rows],
                "path_source": profile.get("path_source"),
                "items": profile.get("paths") or [],
            }
        )

    def key(item: dict) -> tuple:
        return item.get("target"), item.get("mode"), _neutral(item.get("source"))

    def exact(item: dict) -> tuple:
        return item.get("target"), item.get("mode"), item.get("source")

    def everywhere(identity) -> set:
        return set.intersection(*[{identity(i) for i in r["items"]} for r in roles])

    # Shared means the same file for every role; a per-role copy at one path is not shared.
    common = everywhere(key) if len(roles) > 1 else set()
    identical = everywhere(exact) if len(roles) > 1 else set()
    shared, own = {}, {}
    for role in roles:
        for item in role["items"]:
            if exact(item) in identical:
                shared[key(item)] = {**item, "source": shown(item.get("source"))}
            elif key(item) in common:
                own[key(item)] = {**item, "source": shown(_neutral(item.get("source")))}
        role["paths"] = [
            {**i, "source": shown(i.get("source"))}
            for i in role.pop("items")
            if key(i) not in common
        ]
    return {"shared": list(shared.values()), "own": list(own.values()), "roles": roles}


def instances_view(run, profiles) -> dict:
    facts = run.facts()
    numbers = {i: e["n"] for e in facts["experiments"] for i in e["members"]}
    kinds = experiment_kinds(facts)
    keep = ("id", "role", "scope", "attempt", "first", "last", "active", "calls", "errors")
    instances = []
    for r in facts["roles"]:
        number = numbers.get(r["id"], r.get("experiment"))
        instances.append(
            {
                **{k: r.get(k) for k in keep},
                "experiment": number,
                "kind": kinds.get(str(number)),
                "last_tool": r.get("last_tool"),
            }
        )
    return {"rev": run.rev(), "ended": facts["ended"], "instances": instances}


def experiment_kinds(facts: dict) -> dict[str, str]:
    """Experiment number (as a JSON key) -> candidate or study, for pages that only see numbers."""
    return {str(e["n"]): e["kind"] for e in facts["experiments"]}


def usage_view(run) -> dict:
    usage = run.usage()
    facts = run.facts()
    instances = [
        {
            k: r.get(k)
            for k in ("id", "role", "calls", "errors", "context_tokens", "tools", "resources")
        }
        for r in facts["roles"]
    ]
    return {
        "current": {k: v for k, v in usage["current"].items() if k != "runs"},
        "including_sources": {k: v for k, v in usage["including_sources"].items() if k != "runs"},
        "sources": len(usage["including_sources"]["runs"]) - 1,
        "instances": instances,
        "kinds": experiment_kinds(facts),
    }


def mark_wait(entry: dict, waits: set[str]) -> dict:
    """A planner reply the host took as a wait: its text is what the planning_end event recorded."""
    blocks = entry.get("blocks") or []
    if entry.get("k") != "assistant" or any(b["t"] == "call" for b in blocks):
        return entry
    text = " ".join("\n".join(b["text"] for b in blocks if b["t"] == "text").split())
    return {**entry, "wait": True} if text in waits else entry


def session_view(run, inst: str, name: str | None, start: int) -> dict:
    files = run.session_files(inst)
    if not files:
        return {"files": [], "entries": [], "next": 0}
    path = next((p for p in files if p.name == name), files[-1])
    handle = run.session(path)
    entries = handle.entries[start:]
    waits = {
        " ".join(wait["text"].split())
        for wait in planner_waits(run.trail())
        if isinstance(wait["text"], str) and wait["text"].strip()
    }
    if waits:
        entries = [mark_wait(entry, waits) for entry in entries]
    return {
        "files": [p.name for p in files],
        "file": path.name,
        "entries": entries,
        "next": start + len(entries),
        "stats": {k: v for k, v in handle.stats.items() if k != "turns"},
    }


def prompt_view(run, inst: str, base: Path) -> dict:
    """Read the prompt sections stored in the session."""
    prompt = ""
    try:
        prompt = (base / "host/prompt.md").read_text("utf-8", errors="replace")
    except OSError:
        pass
    system = None
    for path in run.session_files(inst):
        handle = run.session(path)
        if handle.system is not None:
            system = handle.system
            break
    raw = (system or {}).get("sections") or {}
    sections = (
        [{"name": str(k), "text": str(v)} for k, v in raw.items()]
        if isinstance(raw, dict)
        else [{"name": f"#{i + 1}", "text": str(v)} for i, v in enumerate(raw)]
    )
    tools = [
        {
            "name": t.get("name"),
            "description": t.get("description"),
            "parameters": t.get("parameters"),
        }
        for t in (system or {}).get("toolsAdded") or []
        if isinstance(t, dict)
    ]
    return {"prompt_md": prompt, "sections": sections, "tools": tools}
