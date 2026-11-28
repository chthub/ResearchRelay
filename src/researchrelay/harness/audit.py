"""Offline, opt-in audit plugins. Plugins are trusted Python, not run hooks."""

from __future__ import annotations

import importlib
import importlib.util
from datetime import datetime, timezone
from pathlib import Path

from ..common import RelayError
from .task import write_json


def run_audit(run_dir: Path, plugins: list[str], options: dict | None = None) -> dict:
    run_dir = run_dir.resolve(strict=True)
    if not run_dir.is_dir():
        raise RelayError("Audit --run must be a directory")
    root = run_dir.parent / "audit"
    root.mkdir(exist_ok=True)
    out = root / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    out.mkdir()  # Never overwrite an earlier audit.
    options = options or {}
    if not isinstance(options, dict):
        raise RelayError("Audit plugin options must be a JSON object keyed by plugin label")
    modules = []
    for index, name in enumerate(["researchrelay.harness.plugins.generic", *plugins]):
        path = Path(name)
        if path.suffix == ".py" or path.is_file():
            spec = importlib.util.spec_from_file_location(f"harness_audit_{index}", path)
            if spec is None or spec.loader is None:
                raise RelayError(f"Cannot load audit plugin: {name}")
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            label = path.stem
        else:
            module = importlib.import_module(name)
            label = name.rsplit(".", 1)[-1]
        modules.append((name, label, module))
    private_paths = []
    for _, label, module in modules[1:]:
        hook = getattr(module, "private_paths", None)
        if hook is not None:
            private_paths.extend(str(p) for p in hook(run_dir, options.get(label, {})))
    results = []
    for index, (name, label, module) in enumerate(modules):
        plugin_out = out / f"{index:02d}-{label}"
        plugin_out.mkdir()
        if index == 0:
            report = module.audit(
                run_dir, plugin_out, options.get(label, {}), private_paths=private_paths
            )
        elif label in options:
            report = module.audit(run_dir, plugin_out, options[label])
        else:
            report = module.audit(run_dir, plugin_out)
        if not isinstance(report, dict):
            raise RelayError(f"Audit plugin must return a dict: {name}")
        write_json(plugin_out / "report.json", report)
        results.append({"plugin": name, "output": str(plugin_out)})
    manifest = {"run": str(run_dir), "output": str(out), "plugins": results}
    write_json(out / "manifest.json", manifest)
    return manifest
