"""Offline plugin CLI, timestamped spans and current role evidence."""

import json
from datetime import datetime
from pathlib import Path

from test_harness_engine import run

from researchrelay.harness import cli, events
from researchrelay.harness.builtin_audit import audit


def put(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def test_event_write_failure_does_not_interrupt_run(tmp_path, monkeypatch, caplog):
    original = Path.open

    def fail_event(self, *args, **kwargs):
        if self.name == "events.jsonl":
            raise OSError("test event disk failure")
        return original(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", fail_event)
    result, _, _, _ = run(tmp_path)
    assert result["status"] == "completed"
    assert "execution continues" in caplog.text


def test_audit_cli_file_and_module_plugins_new_output_and_readonly_run(tmp_path, monkeypatch):
    _, _, _, root = run(tmp_path)
    plugin = tmp_path / "extra.py"
    plugin.write_text(
        "def audit(run_dir, out_dir):\n"
        "    (out_dir / 'report.md').write_text('extra report')\n"
        "    return {'observed': (run_dir / 'result.json').is_file()}\n"
    )
    (tmp_path / "module_plugin.py").write_text("def audit(run, out): return {'module': True}\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    before = {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in root.rglob("*") if p.is_file()}
    args = cli.parser().parse_args(
        [
            "audit",
            "--run",
            str(root),
            "--plugin",
            str(plugin),
            "--plugin",
            "module_plugin",
        ]
    )
    first, second = cli.dispatch(args), cli.dispatch(args)
    assert first["output"] != second["output"]
    assert Path(first["output"]).parent == root.parent / "audit"
    assert len(first["plugins"]) == 3
    assert json.loads((Path(first["plugins"][1]["output"]) / "report.json").read_text()) == {
        "observed": True
    }
    assert json.loads((Path(first["plugins"][2]["output"]) / "report.json").read_text()) == {
        "module": True
    }
    assert first["plugins"][0]["plugin"] == "builtin"
    report = json.loads((Path(first["plugins"][0]["output"]) / "report.json").read_text())
    assert report["timing_source"] == "event_timestamp"
    assert report["stages"]["assumption"]["peak_concurrency"] == 1
    assert report["stages"]["review"]["intervals"] == 1
    assert before == {
        p: (p.read_bytes(), p.stat().st_mtime_ns) for p in root.rglob("*") if p.is_file()
    }


def test_native_compactions_are_attributed_by_role_directory(tmp_path):
    root, out = tmp_path / "run", tmp_path / "audit"
    out.mkdir()
    for folder, role in (
        ("worker_reviewer12-worker", "worker"),
        ("worker_reviewer12-reviewer", "experiment_reviewer"),
        ("finish_reviewer", "finish_reviewer"),
        ("planner", "planner"),
    ):
        directory = root / "sessions" / folder
        directory.mkdir(parents=True)
        (directory / "opaque.jsonl").write_text(
            json.dumps({"type": "session", "id": role})
            + "\n"
            + json.dumps({"type": "compaction", "id": role + "-c"})
            + "\n"
        )
        put(root / "agents" / folder / "host/role.json", {"role": role})
    report = audit(root, out)
    assert report["totals"]["compactions"] == 4
    for role in ("worker", "experiment_reviewer", "finish_reviewer", "planner"):
        assert report["roles"][role]["compactions"] == 1
        event = next(e for e in report["lifecycle"]["compactions"] if e["role"] == role)
        instance = next(p for p in report["instances"] if p["instance"] == event["instance"])
        assert instance["role"] == role

def test_event_duration_and_reuse_are_authoritative(tmp_path):
    root, out = tmp_path / "run", tmp_path / "audit"
    root.mkdir()
    out.mkdir()
    put(
        root / "result.json",
        {"history": [{"number": 1, "status": "accepted", "evaluation": {"score": 3}}]},
    )
    controlled = []
    for kind, stamp in [
        ("scoring_start", "2026-01-01T00:00:00+00:00"),
        ("scoring_end", "2026-01-01T00:00:03+00:00"),
    ]:
        events.emit(root, kind, experiment=1, reused=True)
        # Controlled timestamps test event-time preference over filesystem clocks.
        value = json.loads((root / "events.jsonl").read_text().splitlines()[-1])
        offset = datetime.fromisoformat(value["timestamp"]).utcoffset()
        assert offset is not None and offset.total_seconds() == 0
        value["timestamp"] = stamp
        controlled.append(value)
    (root / "events.jsonl").write_text("".join(json.dumps(v) + "\n" for v in controlled))
    report = audit(root, out)
    assert report["timing_source"] == "event_timestamp"
    assert report["experiments"][0]["evaluation_seconds"]["scoring"] == 3
    assert report["evaluations"][0]["reused"] is True
