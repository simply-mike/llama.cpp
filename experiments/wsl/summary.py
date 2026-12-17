"""Summarize one complete ABBA run, retaining the per-request hashes."""
import csv
import json
import statistics
import sys
from pathlib import Path

root = Path(sys.argv[1])
rows = []
for i, variant in enumerate(("base", "trial", "trial", "base"), 1):
    metrics = json.loads((root / f"{i}-{variant}" / "metrics.json").read_text())
    rows.append(dict(order=i, build=variant, tps=metrics["tps"], p95_ms=metrics["p95"],
                     graph_available=metrics["graph_available"], hashes=" ".join(metrics["outputs"])))
with (root / "summary.csv").open("w", newline="") as out:
    writer = csv.DictWriter(out, fieldnames=rows[0])
    writer.writeheader()
    writer.writerows(rows)
for field in ("tps", "p95_ms"):
    base, trial = (statistics.mean(row[field] for row in rows if row["build"] == name)
                   for name in ("base", "trial"))
    print(f"{field}: base {base:.3f}, trial {trial:.3f}, change {100*(trial/base-1):+.2f}%")
if len({row["hashes"] for row in rows}) > 1:
    print("Warning: generated outputs differ. The workloads may differ.")
if len({row["graph_available"] for row in rows}) > 1:
    print("Warning: in-graph availability differs across runs.")
