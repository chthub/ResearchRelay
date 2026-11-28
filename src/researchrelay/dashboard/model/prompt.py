"""What a role's system prompt really was when sent, not what the session log stored.

The harness-accounting extension rewrites sections on the way to the provider and pi keeps
the original in its session file. Which rewrite applied depends on the source frozen for that
run, so the rules are read from that run's own index.ts rather than copied here.
"""

from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path

from .facts import read_json

PREAMBLE = re.compile(r'RESEARCH_AGENT_PREAMBLE\s*=\s*("(?:[^"\\]|\\.)*")')
DROP_DOCS = re.compile(r"\{\s*docs\s*,\s*\.\.\.sections\s*\}")
DROP_RULE = re.compile(r"sections\.rules\.replace\(\s*/(.+)/([a-z]*),\s*\"\"\s*,?\s*\)")


def accounting_source(agent: Path) -> Path | None:
    """The extension directory this role was started with, as recorded at launch."""
    for item in read_json(agent / "host/paths.json").get("paths") or []:
        if str(item.get("target", "")).endswith("/harness-accounting") and item.get("source"):
            return Path(item["source"]) / "index.ts"
    return None


def parse_rules(source: str) -> dict:
    if "context_with_system" not in source:
        return {"state": "original"}
    preamble = PREAMBLE.search(source)
    rule = DROP_RULE.search(source)
    if not preamble:
        return {"state": "unknown"}
    flags = re.MULTILINE if rule and "m" in rule[2] else 0
    return {
        "state": "rewritten",
        "preamble": json.loads(preamble[1]),
        "drop_docs": bool(DROP_DOCS.search(source)),
        "drop_rule": re.compile(rule[1], flags) if rule else None,
    }


@lru_cache(maxsize=64)
def _rules_from(path: Path) -> dict:
    return parse_rules(path.read_text("utf-8"))


def rules_for(agent: Path) -> dict:
    path = accounting_source(agent)
    try:
        return _rules_from(path) if path else {"state": "unknown"}
    except OSError:
        return {"state": "unknown"}


def project(sections: list[dict], rules: dict) -> tuple[list[dict], list[str]]:
    """Apply the rewrite; returns the sections sent and which changes took effect."""
    if rules["state"] != "rewritten":
        return sections, []
    changes = []
    sent = []
    for section in sections:
        name, text = section["name"], section["text"]
        if name == "docs" and rules["drop_docs"]:
            changes.append("docs")
            continue
        if name == "preamble" and text != rules["preamble"]:
            text = rules["preamble"]
            changes.append("preamble")
        if name == "rules" and rules["drop_rule"]:
            kept = rules["drop_rule"].sub("", text)
            if kept != text:
                text = kept
                changes.append("rules")
        sent.append({"name": name, "text": text})
    return sent, changes
