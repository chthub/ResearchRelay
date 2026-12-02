"""Stored token/cost reports: host events, bound trajectory messages and unknowns."""

import json

import pytest

from researchrelay.dashboard.model.records import usage_records, usage_report
from researchrelay.harness.plugins.generic import audit
from researchrelay.harness.plugins.usage import UsageCollector


def put(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def rows(path, values):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(value) + "\n" for value in values))


def entry(phase, instance, call, **extra):
    return {
        "type": "entry_appended",
        "entry": {
            "customType": "research_model_call",
            "data": {
                "phase": phase,
                "instance_id": instance,
                "call_id": call,
                **extra,
            },
        },
    }


def measured(input_tokens=10, cache=80, cost=0.125):
    return {
        "input": input_tokens,
        "output": 5,
        "cacheRead": cache,
        "cacheWrite": 10,
        "reasoning": 3,
        "totalTokens": input_tokens + cache + 15,
        "cost": {"input": 0, "output": cost, "cacheRead": 0, "cacheWrite": 0, "total": cost},
    }


def test_host_events_preferred_over_bound_messages_with_mixed_models(tmp_path):
    run, out = tmp_path / "run", tmp_path / "audit"
    out.mkdir()
    new, planner = "worker_reviewer1-worker", "planner"
    put(run / "agents" / new / "host/role.json", {"role": "worker"})
    rows(run / "agents" / new / "host/request.jsonl", [{"number": 1}])
    put(run / "agents" / planner / "host/role.json", {"role": "planner"})
    rows(
        run / "agents" / planner / "host/request.jsonl",
        [{"mode": "answer_question", "experiment": 2}],
    )
    usage = measured()
    data = {
        "instance_id": "worker_7",
        "call_id": "a",
        "phase": "end",
        "kind": "agent",
        "provider": "p",
        "model": "tiered",
        "usage": usage,
        "cost": usage["cost"],
    }
    rows(
        run / "events.jsonl",
        [
            {
                "type": "model_request",
                "instance": new,
                "role": "worker",
                "experiment": 1,
                "data": {**data, "phase": "start", "usage": None},
            },
            {
                "type": "model_request",
                "instance": new,
                "role": "worker",
                "experiment": 1,
                "data": data,
            },
        ],
    )
    rows(
        run / "agents" / new / "logs/trajectory.jsonl",
        [
            entry("start", "worker_7", "a"),
            entry("end", "worker_7", "a"),
            {
                "type": "message_end",
                "message": {
                    "role": "assistant",
                    "provider": "p",
                    "model": "tiered",
                    "usage": measured(cost=999),
                },
            },
            # A compaction request without a saved usage stays unknown, not zero-cost.
            entry("start", "worker_7", "compact", kind="compaction"),
            entry("end", "worker_7", "compact", kind="compaction"),
        ],
    )
    prices = {
        "input": 1,
        "output": 5,
        "cacheRead": 0.05,
        "cacheWrite": 1.25,
        "tiers": [
            {
                "inputTokensAbove": 272000,
                "input": 2,
                "output": 7.5,
                "cacheRead": 0.1,
                "cacheWrite": 2.5,
            }
        ],
    }
    put(
        run / "agents" / new / "pi-home/models.json",
        {"providers": {"p": {"models": [{"id": "tiered", "cost": prices}]}}},
    )
    put(
        run / "agents" / planner / "pi-home/models.json",
        {
            "providers": {
                "glm-local": {
                    "models": [
                        {
                            "id": "glm",
                            "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0},
                        }
                    ]
                }
            }
        },
    )
    rows(
        run / "agents" / planner / "logs/trajectory.jsonl",
        [
            {
                "type": "message_end",
                "message": {"role": "assistant", "usage": measured(cost=999)},
            },
            entry("start", "planner_2", "a"),
            entry("end", "planner_2", "a"),
            {
                "type": "message_end",
                "message": {
                    "role": "assistant",
                    "provider": "glm-local",
                    "model": "glm",
                    "usage": measured(cost=0),
                },
            },
        ],
    )
    report = audit(run, out)["usage"]
    total = report["totals"]
    assert total["requests"] == 3 and total["usage_requests"] == total["cost_requests"] == 2
    assert total["missing_usage_requests"] == total["missing_cost_requests"] == 1
    assert total["cost_usd"]["total"] == 0.125  # Event overrides 999 in native fallback.
    assert total["tokens"]["reasoning"] == 6 and total["tokens"]["output"] == 10
    assert total["cache_hit_numerator"] == 160 and total["cache_hit_denominator"] == 200
    assert total["cache_hit_rate"] == 0.8
    assert total["sources"] == {"model_request_event": 1, "trajectory_message_end": 1, "missing": 1}
    assert report["by_role"]["planner"]["cost_usd"]["total"] == 0
    assert report["by_experiment"]["1"]["requests"] == 2
    assert report["by_experiment"]["2"]["tokens"]["cacheRead"] == 80
    assert report["by_model"]["glm-local/glm"]["cost_usd"]["total"] == 0
    assert any(p["cost_per_million_tokens"] == prices for p in report["prices"])
    markdown = (out / "report.md").read_text()
    assert "cacheRead / (input + cacheRead + cacheWrite)" in markdown
    assert "not subscription-account billing" in markdown


@pytest.mark.parametrize("host_events", [False, True], ids=["trajectory", "host"])
def test_usage_groups_fallback_by_response_model(tmp_path, host_events):
    instance = "worker_reviewer1-worker"
    agent = tmp_path / "agents" / instance
    put(agent / "host/role.json", {"role": "worker"})
    primary_prices, fallback_prices = {"input": 1, "output": 5}, {"input": 2, "output": 10}
    primary = entry(
        "end",
        "worker_1",
        "a",
        provider="p",
        model="primary",
        usage=measured(cost=0.125),
        prices=primary_prices,
    )
    fallback = entry(
        "end",
        "worker_1",
        "b",
        provider="p",
        model="primary",
        response_model="fallback",
        usage=measured(cost=0.25),
        prices=fallback_prices,
    )
    events = []
    if host_events:
        events = [
            {
                "type": "model_request",
                "instance": instance,
                "role": "worker",
                "data": row["entry"]["data"],
            }
            for row in (primary, fallback)
        ]
    rows(agent / "logs/trajectory.jsonl", [primary, fallback])
    collector = UsageCollector(tmp_path, events)
    for row in (primary, fallback):
        collector.observe(agent, "worker", {}, row)
    report = collector.report()
    assert report["totals"]["requests"] == 2
    assert report["totals"]["cost_usd"]["total"] == 0.375
    assert report["by_model"]["p/primary"]["cost_usd"]["total"] == 0.125
    assert report["by_model"]["p/fallback"]["cost_usd"]["total"] == 0.25
    assert {p["model"]: p["cost_per_million_tokens"] for p in report["prices"]} == {
        "primary": primary_prices,
        "fallback": fallback_prices,
    }
    dashboard_rows = usage_records(tmp_path, events)
    assert usage_report(dashboard_rows, [tmp_path])["by_model"]["p/fallback"]["requests"] == 1
    (fallback_row,) = [row for row in dashboard_rows if row["model"] == "fallback"]
    assert fallback_row["requested_model"] == "primary"


@pytest.mark.parametrize("usage", [None, {"input": 0, "output": 0, "reasoning": 0}])
def test_missing_usage_cost_and_zero_input_are_unknown(tmp_path, usage):
    run, out = tmp_path / "run", tmp_path / "audit"
    out.mkdir()
    put(run / "agents/worker_reviewer1-worker/host/role.json", {"role": "worker"})
    rows(
        run / "agents/worker_reviewer1-worker/logs/trajectory.jsonl",
        [
            entry("start", "worker_1", "a"),
            entry("end", "worker_1", "a"),
            {
                "type": "message_end",
                "message": {"role": "assistant", "provider": "p", "model": "m", "usage": usage},
            },
        ],
    )
    report = audit(run, out)["usage"]["totals"]
    assert report["requests"] == 1
    assert report["cost_usd"] is None and report["missing_cost_requests"] == 1
    assert report["cache_hit_rate"] is None and report["cache_hit_denominator"] == 0
    assert report["usage_requests"] == (0 if usage is None else 1)


def test_compaction_completion_usage_and_tier_cost_preserved(tmp_path):
    run, out = tmp_path / "run", tmp_path / "audit"
    out.mkdir()
    usage = measured(input_tokens=272001, cache=0, cost=0.5440395)
    data = {
        "phase": "end",
        "instance_id": "planner_3",
        "call_id": "c",
        "kind": "compaction",
        "provider": "p",
        "model": "tiered",
        "usage": usage,
        "cost": usage["cost"],
    }
    rows(
        run / "events.jsonl",
        [
            {
                "type": "model_request",
                "instance": "planner",
                "role": "planner",
                "experiment": None,
                "data": data,
            }
        ],
    )
    report = audit(run, out)["usage"]
    assert report["totals"]["requests"] == report["totals"]["usage_requests"] == 1
    assert report["totals"]["cost_usd"]["total"] == 0.5440395
    assert report["by_experiment"]["unassigned"]["requests"] == 1
