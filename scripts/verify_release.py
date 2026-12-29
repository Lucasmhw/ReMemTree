"""Rebuild the current table from the four tracked summaries in isolation."""
from __future__ import annotations

import csv
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCES = (
    "reports/fidelity_results/aggregate.csv",
    "reports/fidelity_results/comparisons.csv",
    "reports/exchange_feedback_phase15/aggregate.csv",
    "reports/solar_refinement/aggregate.csv",
)


def main() -> None:
    expected = json.loads((ROOT / "reports/current_comparison_audit.json").read_bytes())
    if set(expected["source_sha256"]) != set(SOURCES):
        raise ValueError("Unexpected input inventory")
    with tempfile.TemporaryDirectory(prefix="rememtree-") as temp:
        work = Path(temp)
        for rel in SOURCES:
            target = work / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / rel, target)
            if hashlib.sha256(target.read_bytes()).hexdigest() != expected["source_sha256"][rel]:
                raise ValueError(f"Changed table: {rel}. Check the source and line endings.")
        subprocess.run(
            [sys.executable, str(ROOT / "scripts/summarize_current_comparisons.py"),
             "--project", str(work)],
            check=True, stdout=subprocess.PIPE, cwd=work,
        )
        table = "reports/current_comparisons.csv"
        if (work / table).read_bytes() != (ROOT / table).read_bytes():
            raise ValueError("Recomputed CSV differs from the checked-in table")
        if json.loads((work / "reports/current_comparison_audit.json").read_bytes()) != expected:
            raise ValueError("Recomputed audit differs from the checked-in audit")
        with (work / table).open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        pairs = {(row["dataset"], row["comparator"]) for row in rows}
        if len(rows) != 30 or len(pairs) != 30:
            raise ValueError("Expected 30 distinct task and comparator pairs")
        for metric in ("mse", "mae"):
            count = sum(float(x[f"own_{metric}"]) < float(x[f"comparator_{metric}"]) for x in rows)
            print(f"{metric.upper()}: lower three-seed mean in {count}/{len(rows)} comparisons")
    print("The four source tables, summary and arithmetic audit agree.")


if __name__ == "__main__":
    main()
