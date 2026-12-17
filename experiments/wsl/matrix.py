"""Paired fixed-input decode on two builds, with a fresh context per setting."""
import itertools
import random
import statistics as st
import subprocess
import sys
from pathlib import Path

from placement import parse, write_csv

batches = (1, 2, 4, 8)
shares = (0, 25, 50, 75, 90, 100)
variants = ("base", "routes")
rounds = range(3)


def summarize(rows, out):
    index = {(r["variant"], r["repeat"], r["batch"], round(100*r["share"])): r for r in rows}
    summary = []
    cost = {}
    for batch, share in itertools.product(batches, shares):
        a, b = [[index[v, i, batch, share] for i in rounds] for v in variants]
        base, routes = [st.harmonic_mean([r["tps"] for r in group]) for group in (a, b)]
        delta = [100*(y["tps"]/x["tps"]-1) for x, y in zip(a, b)]
        summary.append(dict(batch=batch, share=share/100, base_tps=round(base, 3), routes_tps=round(routes, 3),
                            delta_pct=round(100*(routes/base-1), 3), wins=sum(d > 0 for d in delta),
                            median_delta_pct=round(st.median(delta), 3),
                            hashes_match=all(x["final_hash"] == y["final_hash"] for x, y in zip(a, b)),
                            stable=all(len({r["final_hash"] for r in group}) == 1 for group in (a, b))))
        cost[batch, share] = batch/base
    write_csv(out / "summary.csv", summary)
    # Equal step counts for each batch, with no switching cost.
    fixed = min(shares, key=lambda s: sum(cost[n, s] for n in batches))
    best = {n: min(shares, key=lambda s: cost[n, s]) for n in batches}
    ratio = sum(cost[n, fixed] for n in batches) / sum(cost[n, best[n]] for n in batches)
    print(f"Base, equal steps: best fixed {fixed}%, best by batch (%) {best}, ideal gain {100*(ratio-1):.2f}%")
    print("Matrix complete. Pack results.")


def main(directory, model, out):
    rows = []
    for i in rounds:
        plan = list(itertools.product(batches, shares))
        random.Random(37+i).shuffle(plan)
        order = variants if i % 2 == 0 else variants[::-1]
        for variant in order:
            path = out / f"{i}-{variant}.log"
            print(f"Round {i+1}/3, {variant}, 24 settings: {path}", flush=True)
            with path.open("w") as log:
                proc = subprocess.run([str(directory / variant), model, "36", "matrix"],
                                      input="".join(f"{n} {s} 4096\n" for n, s in plan), text=True,
                                      stdout=log, stderr=subprocess.STDOUT)
            runs = parse(path.read_text(errors="replace"), 36)
            for r in runs:
                r.update(variant=variant, repeat=i, batch=r.get("batch", 0))
            rows.extend(runs)
            write_csv(out / "runs.csv", rows)
            if proc.returncode or [(r["batch"], round(100*r["share"])) for r in runs] != plan or any(
                    r["status"] != "ok" or r["observed"] != "graph" or (r["share"] == 0 and r["cpu"]) for r in runs):
                sys.exit(f"Incomplete CUDA matrix. Pack partial results. Check {path}")
            if not any(r["cpu"] for r in runs):
                sys.exit(f"No CPU misses. Pack partial results. Check {path}")
            print(f"Graph confirmed, {sum(r['cpu'] > 0 for r in runs)} settings with CPU work", flush=True)
    summarize(rows, out)


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]))
