"""Build a runnable copy of the toy curve-fitting task.

Usage: python examples/toy/prepare.py --out DIR [--seed N]

Writes DIR/task.json plus everything it names, all relative to DIR:

    public/train.csv     x,y training points      (all roles and candidate programs)
    public/query.csv     x for the held-out points (all roles and candidate programs)
    private/answers.csv  y for the held-out points (evaluator sandbox only)
    delivery/query.csv   x for the delivery points (final generation only; no answers exist)
    baseline/            fixed starting candidate
    evaluator/           locked scorer

The data are synthetic and deterministic for a given seed: y = sin(2x) + x/2 + noise.
Role guidance in role-instructions/<role>.md is embedded as task.json role_instructions.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROLES = ("planner", "worker", "experiment_reviewer", "finish_reviewer")
POINTS = 200
CACHE = shutil.ignore_patterns("__pycache__", "*.pyc")


def sample(rng: random.Random, count: int) -> list[tuple[float, float]]:
    points = []
    for _ in range(count):
        x = rng.uniform(-2, 2)
        points.append((x, math.sin(2 * x) + 0.5 * x + rng.gauss(0, 0.2)))
    return points


def write_csv(path: Path, header: str, rows: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join([header, *rows]) + "\n")


def prepare(output: Path, seed: int = 0) -> Path:
    output.mkdir(parents=True, exist_ok=False)
    rng = random.Random(seed)
    train, held_out, delivery = (sample(rng, POINTS) for _ in range(3))
    write_csv(output / "public/train.csv", "x,y", [f"{x:.6f},{y:.6f}" for x, y in train])
    write_csv(output / "public/query.csv", "x", [f"{x:.6f}" for x, _ in held_out])
    write_csv(output / "private/answers.csv", "y", [f"{y:.6f}" for _, y in held_out])
    write_csv(output / "delivery/query.csv", "x", [f"{x:.6f}" for x, _ in delivery])
    shutil.copytree(HERE / "baseline", output / "baseline", ignore=CACHE)
    shutil.copytree(HERE / "evaluator", output / "evaluator", ignore=CACHE)
    task = json.loads((HERE / "task.json").read_text())
    task["role_instructions"] = {
        role: (HERE / "role-instructions" / f"{role}.md").read_text() for role in ROLES
    }
    path = output / "task.json"
    path.write_text(json.dumps(task, indent=2) + "\n")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a runnable copy of the toy task.")
    parser.add_argument("--out", type=Path, required=True, help="new directory to create")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    print(prepare(args.out, args.seed))


if __name__ == "__main__":
    main()
