"""Compare prepared packages offline; never inspect mounted data or credential files."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path


def compare(old: Path, new: Path, mappings: list[tuple[str, str]], *, smoke: bool = False) -> dict:
    def normalize(data: bytes) -> bytes:
        for before, after in mappings:
            data = data.replace(before.encode(), after.encode())
        return data

    files = (
        {"task.json", "runtime.json"}
        if smoke
        else {
            str(path.relative_to(root))
            for root in (old, new)
            for path in root.rglob("*")
            if path.is_file()
        }
    )
    records = []
    for name in sorted(files):
        before, after = old / name, new / name
        if name.startswith("validation/"):
            status = "regenerated-validation"
        elif Path(name).name in {"auth.json", "models-store.json"}:
            status = "credential-not-read"
        elif not before.exists():
            status = "added"
        elif not after.exists():
            status = "removed"
        else:
            a, b = before.read_bytes(), after.read_bytes()
            if a == b:
                status = "identical"
            elif normalize(a) == b:
                status = "path-only"
            elif name.endswith(".json"):
                try:
                    status = (
                        "json-equivalent"
                        if json.loads(normalize(a)) == json.loads(b)
                        else "changed"
                    )
                except (ValueError, UnicodeDecodeError):
                    status = "changed"
            else:
                status = "changed"
        records.append({"file": name, "status": status})
    return {
        "old": str(old),
        "new": str(new),
        "counts": dict(Counter(item["status"] for item in records)),
        "files": records,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--old", type=Path, required=True)
    parser.add_argument("--new", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--map", action="append", default=[], metavar="OLD=NEW")
    parser.add_argument(
        "--smoke", action="store_true", help="compare task/runtime only, never truth files"
    )
    args = parser.parse_args()
    old, new = args.old.resolve(), args.new.resolve()
    mappings = [(str(old), str(new))]
    for value in args.map:
        before, separator, after = value.partition("=")
        if not separator:
            parser.error("--map requires OLD=NEW")
        mappings.append((before, after))
    report = compare(old, new, mappings, smoke=args.smoke)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(report["counts"], ensure_ascii=False))


if __name__ == "__main__":
    main()
