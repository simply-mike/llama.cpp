"""Compare complete CPU builds, including each build's own scratch allocation."""
import csv
import math
from itertools import permutations
import statistics as st
import subprocess
import sys
from pathlib import Path


def load(path, hybrid=False):
    data = {"PLAN": {}, "HASH": {}, "TIME": {}}
    for line in path.read_text().splitlines():
        kind, *dims, value = line.split()
        key = tuple(map(int, dims))
        if key in data[kind]:
            sys.exit(f"Duplicate {kind} in {path}")
        data[kind][key] = value
    expected = [40, 112, 56] if hybrid else [32, 64, 32]
    if [len(d) for d in data.values()] != expected:
        sys.exit(f"Incomplete run in {path}")
    return data


def main(directory, out, mode="compact"):
    hybrid = mode == "hybrid"
    expanded = hybrid or mode == "compact-final"
    runs = {"base": [], "compact": []}
    if hybrid:
        runs["hybrid"] = []
    order = [v for block in permutations(runs) for v in block] if hybrid else ["base", "compact", "compact", "base"] * 2
    if mode == "compact-final":
        order = ["base", "compact", "compact", "base"] * 3
    plans = {}
    reference = None
    for i, variant in enumerate(order):
        print(f"{i+1}/{len(order)} {variant}", flush=True)
        path = out / f"{i}-{variant}.txt"
        with path.open("w") as log:
            subprocess.run([directory / variant, "hybrid" if expanded else "compact"], stdout=log, check=True)
        data = load(path, expanded)
        if reference is None:
            reference = data["HASH"]
        if data["HASH"] != reference:
            sys.exit(f"Output mismatch in {path}")
        if plans.setdefault(variant, data["PLAN"]) != data["PLAN"]:
            sys.exit(f"Unstable work size in {path}")
        times = {key: float(us) for key, us in data["TIME"].items()}
        if not all(math.isfinite(us) and us > 0 for us in times.values()):
            sys.exit(f"Invalid timings in {path}")
        if runs["base"] and times.keys() != runs["base"][0].keys():
            sys.exit(f"Timing cases differ in {path}")
        runs[variant].append(times)

    if hybrid:
        compare_hybrid(out, plans, runs)
        return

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
    print(f"{len(reference or {})} matching output hashes, {len(plans['base'])} smaller workspaces, {len(runs['base'][0])} timing comparisons.")


def compare_hybrid(out, plans, runs):
    with (out / "memory.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["experts", "tokens", "rows", "base_bytes", "compact_bytes", "hybrid_bytes"])
        for key in plans["base"]:
            a, b, c = (int(plans[v][key]) for v in ("base", "compact", "hybrid"))
            if not 0 < b < a or c != (a if key[1]*8 <= 32 else b):
                sys.exit(f"Unexpected workspace for {key}: {a}, {b}, {c}")
            writer.writerow([*key, a, b, c])

    with (out / "timing.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["experts", "tokens", "rows", "masked", "reference", "variant",
                         "reference_us", "variant_us", "saved_us", "saved_pct", "wins"])
        for key in runs["base"][0]:
            for ref, variant in [("base", "compact"), ("base", "hybrid"), ("compact", "hybrid")]:
                a = [run[key] for run in runs[ref]]
                b = [run[key] for run in runs[variant]]
                delta = [x-y for x, y in zip(a, b)]
                pct = [100*d/x for d, x in zip(delta, a)]
                writer.writerow([*key, ref, variant, st.median(a), st.median(b),
                                 st.median(delta), st.median(pct), sum(d > 0 for d in delta)])
    print("112 matching output hashes, 40 verified workspace sizes, 56 timing cases, 6 paired blocks.")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3] if len(sys.argv) > 3 else "compact")
