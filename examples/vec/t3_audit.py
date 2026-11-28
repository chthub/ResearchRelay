"""T3 scorer-draw and public WT-transport closeout; no hidden perturbation data."""

from __future__ import annotations

import importlib.util
from pathlib import Path


def sibling(name):
    spec = importlib.util.spec_from_file_location(
        "vec_" + name, Path(__file__).with_name(name + ".py")
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def audit(run: Path, out: Path, options: dict, excerpt) -> dict:
    common = sibling("t2_audit")
    report = common.analyze(run, "T3", options, excerpt)
    report.update(
        applicable=True,
        task="T3",
        deliveries=sibling("spatial_audit").check(run, common.parameters(run), wt_mapping=True),
        scope="Stored T3 board/scorer-seed rows; each draw reuses one forecast "
        "and the same specimen. No biological-replicate interpretation or hidden truth access.",
    )
    (out / "report.md").write_text(
        "# VEC T3 audit\n\n"
        + common.implementation_summary(report["implementation_counts"])
        + "\n\n"
        + report["scope"]
        + "\n"
    )
    common.artifacts(out, report)
    with (out / "report.md").open("a") as stream:
        stream.write("\n## Accepted lineage\n" + report["candidate_lineage"]["criterion"] + "\n")
        for entry in report["candidate_lineage"]["candidates"]:
            stream.write(
                f"- {entry['number']}: {entry['parent_chain']}; "
                f"{entry['component_change']} ({entry['component_source']}); "
                f"candidate minus best paired 95% t interval: "
                f"{entry['paired_to_best']['ci95']}\n"
            )
        stream.write(
            "\nMean +/- sample SD includes 0 (descriptive only): "
            f"{report['candidate_lineage']['indistinguishable']}\n"
        )
        stream.write("\n## Delivery / public WT mapping\n")
        for delivery in report["deliveries"]:
            stream.write(str(delivery) + "\n")
    return report
