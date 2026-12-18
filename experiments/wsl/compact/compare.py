"""Compare complete CPU builds, including each build's own scratch allocation."""
import csv
import math
import statistics as st
import subprocess
import sys
from pathlib import Path


def load(path):
    data = {"PLAN": {}, "HASH": {}, "TIME": {}}
    for line in path.read_text().splitlines():
        kind, *dims, value = line.split()
        key = tuple(map(int, dims))
        if key in data[kind]:
            sys.exit(f"Duplicate {kind} in {path}")
        data[kind][key] = value
    if [len(d) for d in data.values()] != [32, 64, 32]:
        sys.exit(f"Incomplete run in {path}")
    return data


def main(directory, out):
    runs = {"base": [], "compact": []}
    plans = {}
    reference = None
    for i, variant in enumerate(["base", "compact", "compact", "base"] * 2):
        print(f"{i+1}/8 {variant}", flush=True)
        path = out / f"{i}-{variant}.txt"
        with path.open("w") as log:
            subprocess.run([directory / variant], stdout=log, check=True)
        data = load(path)
        if reference is None:
            reference = data["HASH"]
        if data["HASH"] != reference:
            sys.exit(f"Output mismatch in {path}")
        if plans.setdefault(variant, data["PLAN"]) != data["PLAN"]:
            sys.exit(f"Unstable work size in {path}")
        times = {key: float(us) for key, us in data["TIME"].items()}
        if not all(math.isfinite(us) and us > 0 for us in times.values()):
            sys.exit(f"Invalid timings in {path}")
        runs[variant].append(times)

    with (out / "memory.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["experts", "tokens", "rows", "base_bytes", "compact_bytes", "saved_bytes"])
        for key in plans["base"]:
            a, b = (int(plans[v][key]) for v in runs)
            if not 0 < b < a:
                sys.exit(f"Expected smaller workspace for {key}")
            writer.writerow([*key, a, b, a-b])
    with (out / "timing.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["experts", "tokens", "rows", "masked", "base_us", "compact_us", "saved_pct", "wins"])
        for key in runs["base"][0]:
            a, b = [[run[key] for run in group] for group in runs.values()]
            savings = [100*(1-y/x) for x, y in zip(a, b)]
            writer.writerow([*key, st.median(a), st.median(b), st.median(savings), sum(s > 0 for s in savings)])
    print("64 matching output hashes, 32 smaller workspaces, 32 timing comparisons.")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
