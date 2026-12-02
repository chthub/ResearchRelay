"""Stored Pi usage/cost aggregation; no pricing lookup or provider calls."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from collections.abc import Callable
from pathlib import Path

TOKEN_FIELDS = ("input", "output", "cacheRead", "cacheWrite", "reasoning", "totalTokens")
COST_FIELDS = ("input", "output", "cacheRead", "cacheWrite", "total")
NOTE = (
    "API-equivalent USD from Pi usage.cost, priced by runtime snapshot models[].cost "
    "(including tiers), not subscription-account billing; local GLM snapshot prices are 0. "
    "Cache hit rate = cacheRead / (input + cacheRead + cacheWrite), over measured requests. "
    "Reasoning is reported separately, not added again to output/cost. "
    "Missing usage/cost stays unknown. "
    "Scope: this run directory only; continuation source runs are not implicitly added."
)


def _read(path: Path) -> dict:
    return json.loads(path.read_text()) if path.is_file() else {}


class UsageCollector:
    """Prefer host completion events, then trajectory records bound to a call."""

    def __init__(self, run: Path, events: list[dict]):
        self.run = run
        self.calls: dict[tuple, dict] = {}
        self.current: dict[str, tuple] = {}
        self.catalogs: dict[str, dict] = {}
        self.prices: dict[tuple, dict] = {}
        for event in events:
            if event.get("type") == "model_request":
                data = event.get("data", {})
                self._call(
                    event["instance"],
                    event.get("role", "unknown"),
                    event.get("experiment"),
                    data,
                    "model_request_event",
                )
            elif event.get("type") == "model_usage":
                self._call(
                    event["instance"],
                    event.get("role", "unknown"),
                    event.get("experiment"),
                    {**event, "phase": "end"},
                    "model_usage_event",
                )

        self.current.clear()

    def _call(self, instance: str, role: str, experiment, data: dict, source: str) -> tuple:
        key = (data.get("instance_id", instance), data.get("call_id"))
        record = self.calls.setdefault(
            key,
            {
                "instance": instance,
                "role": role,
                "experiment": experiment,
                "call_id": data.get("call_id"),
                "usage": None,
            },
        )
        if data.get("phase") == "start":
            self.current[instance] = key
        if data.get("usage") is not None and (
            record.get("usage") is None or source.endswith("_event")
        ):
            record.update(
                provider=data.get("provider"),
                model=data.get("response_model") or data.get("model"),
                requested_model=data.get("model"),
                usage=data["usage"],
                cost=data.get("cost", data["usage"].get("cost")),
                source=source,
                prices=data.get("prices"),
                kind=data.get("kind", "agent"),
            )
        return key

    def observe(
        self, agent: Path, role: str, request: dict, event: dict, line: int | None = None
    ) -> None:
        instance = agent.name
        experiment = request.get(
            "number", request.get("experiment", request.get("selection", {}).get("number"))
        )
        entry = event.get("entry", {})
        if entry.get("customType") == "research_model_call":
            self._call(instance, role, experiment, entry.get("data", {}), "trajectory_entry")
        if event.get("type") != "message_end":
            return
        message = event.get("message", {})
        if message.get("role") != "assistant" or message.get("usage") is None:
            return
        key = self.current.get(instance)
        if key is None:
            if line is None:
                return
            # The dashboard passes a line number to display unbound messages.
            key = (instance, f"message_end:{line}")
        record = self.calls.setdefault(
            key,
            {
                "instance": instance,
                "role": role,
                "experiment": experiment,
                "call_id": key[1],
                "usage": None,
            },
        )
        if record.get("usage") is None:
            record.update(
                provider=message.get("provider"),
                model=message.get("model"),
                usage=message["usage"],
                cost=message["usage"].get("cost"),
                source="trajectory_message_end",
                kind="agent",
            )
        # No second message is attributed to this request.
        self.current.pop(instance, None)

    def _price(self, record: dict) -> None:
        instance = record["instance"]
        if instance not in self.catalogs:
            path = self.run / "agents" / instance / "pi-home/models.json"
            self.catalogs[instance] = _read(path)
        provider, model = record.get("provider"), record.get("model")
        if provider is None or model is None:
            role = _read(self.run / "agents" / instance / "host/role.json")
            provider, model = role.get("provider", "unknown"), role.get("model", "unknown")
            record.update(provider=provider, model=model)
        prices = record.get("prices")
        if prices is None:
            models = (
                self.catalogs[instance].get("providers", {}).get(provider, {}).get("models", [])
            )
            prices = next((m.get("cost") for m in models if m.get("id") == model), None)
        if prices is not None:
            self.prices[(provider, model)] = {
                "provider": provider,
                "model": model,
                "cost_per_million_tokens": prices,
                "source": "runtime_snapshot",
            }

    def report(self) -> dict:
        rows = list(self.calls.values())
        for row in rows:
            self._price(row)
        return {
            "note": NOTE,
            **summarize_usage(rows, usage_totals),
            "prices": list(self.prices.values()),
        }


def usage_totals(records: list[dict]) -> dict:
    measured = [r for r in records if r.get("usage") is not None]
    priced = [
        r
        for r in measured
        if isinstance(r.get("cost"), dict) and r["cost"].get("total") is not None
    ]
    tokens = {key: sum(r["usage"].get(key, 0) or 0 for r in measured) for key in TOKEN_FIELDS}
    denominator = sum(tokens[key] for key in ("input", "cacheRead", "cacheWrite"))
    return {
        "requests": len(records),
        "usage_requests": len(measured),
        "cost_requests": len(priced),
        "missing_usage_requests": len(records) - len(measured),
        "missing_cost_requests": len(records) - len(priced),
        "tokens": tokens,
        "cache_hit_numerator": tokens["cacheRead"],
        "cache_hit_denominator": denominator,
        "cache_hit_rate": tokens["cacheRead"] / denominator if denominator else None,
        "cost_usd": {
            key: sum(r["cost"].get(key, 0) or 0 for r in priced) for key in COST_FIELDS
        }
        if priced
        else None,
        "sources": dict(Counter(r.get("source", "missing") for r in records)),
    }


def summarize_usage(rows: list[dict], summarize: Callable[[list[dict]], dict]) -> dict:
    roles, experiments, models = defaultdict(list), defaultdict(list), defaultdict(list)
    for row in rows:
        roles[row["role"]].append(row)
        experiment = row.get("experiment")
        experiments[str(experiment) if experiment is not None else "unassigned"].append(row)
        models[f"{row.get('provider', 'unknown')}/{row.get('model', 'unknown')}"].append(row)
    return {
        "totals": summarize(rows),
        "by_role": {key: summarize(value) for key, value in sorted(roles.items())},
        "by_experiment": {key: summarize(value) for key, value in sorted(experiments.items())},
        "by_model": {key: summarize(value) for key, value in sorted(models.items())},
    }


def markdown(report: dict) -> list[str]:
    lines = ["", "## Tokens, cache and API-equivalent cost", "", report["note"], ""]
    for title, groups in (
        ("Total", {"all": report["totals"]}),
        ("Role", report["by_role"]),
        ("Experiment", report["by_experiment"]),
        ("Model", report["by_model"]),
    ):
        lines += [
            f"### {title}",
            "",
            "| Group | Requests | Usage / cost records | Input | Output | Cache read | "
            "Cache write | Reasoning | Cache read / all input | USD |",
            "|---|---:|---|---:|---:|---:|---:|---:|---|---:|",
        ]
        for name, row in groups.items():
            t, cost = row["tokens"], row["cost_usd"]
            rate = (
                f"{100 * row['cache_hit_rate']:.2f}%"
                if row["cache_hit_rate"] is not None
                else "unknown"
            )
            usd = f"{cost['total']:.6f}" if cost is not None else "unknown"
            lines.append(
                f"| {name} | {row['requests']} | "
                f"{row['usage_requests']} / {row['cost_requests']} | "
                f"{t['input']} | {t['output']} | {t['cacheRead']} | "
                f"{t['cacheWrite']} | {t['reasoning']} | "
                f"{row['cache_hit_numerator']} / {row['cache_hit_denominator']} ({rate}) | {usd} |"
            )
        lines.append("")
    return lines
