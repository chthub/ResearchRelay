"""Run the offline audit and any explicitly requested, trusted audit plugins."""

from __future__ import annotations

import importlib
import importlib.util
from datetime import datetime, timezone
from pathlib import Path

from ..common import RelayError
from . import builtin_audit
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
    for index, name in enumerate(plugins, 1):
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
    for _, label, module in modules:
        hook = getattr(module, "private_paths", None)
        if hook is not None:
            private_paths.extend(str(p) for p in hook(run_dir, options.get(label, {})))
    builtin_out = out / "00-generic"
    builtin_out.mkdir()
    report = builtin_audit.audit(run_dir, builtin_out, private_paths=private_paths)
    write_json(builtin_out / "report.json", report)
    contributions = {key: report[key] for key in ("contributions",) if key in report}
    # Preserve the manifest's ordered report list for existing consumers.
    results = [{"plugin": "builtin", "output": str(builtin_out)}]
    for index, (name, label, module) in enumerate(modules, 1):
        plugin_out = out / f"{index:02d}-{label}"
        plugin_out.mkdir()
        if label in options:
            report = module.audit(run_dir, plugin_out, options[label])
        else:
            report = module.audit(run_dir, plugin_out)
        if not isinstance(report, dict):
            raise RelayError(f"Audit plugin must return a dict: {name}")
        write_json(plugin_out / "report.json", report)
        results.append({"plugin": name, "output": str(plugin_out)})
    manifest = {"run": str(run_dir), "output": str(out), "plugins": results, **contributions}
    write_json(out / "manifest.json", manifest)
    return manifest
