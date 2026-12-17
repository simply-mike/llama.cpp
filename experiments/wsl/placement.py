"""One process per placement. Keep completed pairs even if a later load fails."""
import csv
import math
import re
import statistics as st
import subprocess
import sys
from collections import defaultdict
from pathlib import Path


def parse(log, layers):
    records = []
    for block in log.split("PLACEMENT_BEGIN ")[1:]:
        header, _, block = block.partition("\n")
        if "PLACEMENT_END " not in block:
            continue
        rnd, cache, percent, graph, free = map(int, header.split())
        status = block.split("PLACEMENT_END ")[1].split()[0]
        row = dict(layers=layers, cache_mib=cache, share=percent/100, repeat=rnd,
                   requested="graph" if graph else "host", free_mib=free, status=status,
                   observed="", tps="", p95_ms="", final_hash="", hits="", misses="",
                   cpu="", uploaded_mib="", device_hits="", device_copies="")
        records.append(row)
        if status != "ok":
            continue
        times = re.search(r"PLACEMENT_TIMES (\w+) ([^\n]+)", block)
        stats = re.search(r"ubatch <= 8: hits = (\d+), misses = (\d+) \((\d+) on the CPU\).*?uploaded = ([\d.]+) MiB", block)
        if not times or not stats:
            row["status"] = "missing_metrics"
            continue
        ms = list(map(float, times[2].split()))
        matrix = re.search(r"MATRIX_BATCH (\d+)", block)
        batch = int(matrix[1]) if matrix else 4
        if matrix:
            row["batch"] = batch
        if len(ms) != (64 if matrix else 40) or not all(math.isfinite(x) and x > 0 for x in ms):
            row["status"] = "invalid_times"
            continue
        hits, misses, cpu = map(int, stats.groups()[:3])
        counts = re.findall(r"moe-diag: device lookup first_layer=\d+ hits=(\d+) copies=(\d+)", block)
        if matrix:
            counts = re.findall(r"control device hits=(\d+) copies=(\d+)", block)
        dh = sum(int(h) for h, _ in counts)
        dc = sum(int(c) for _, c in counts)
        if dh + dc:
            observed = "graph" if dh == hits and dc + cpu == misses else "mixed"
        elif graph and "moe-diag:" in block:
            observed = "fallback"
        elif not graph and "moe-diag: disabled: LLAMA_MOE_CACHE_IN_GRAPH" in block:
            observed = "host"
        else:
            observed = "unknown"
        row.update(observed=observed, tps=1000*batch/st.mean(ms),
                   p95_ms=sorted(ms)[math.ceil(len(ms)*0.95)-1], final_hash=times[1], hits=hits, misses=misses,
                   cpu=cpu, uploaded_mib=stats[4], device_hits=dh, device_copies=dc)
    return records


def write_csv(path, rows):
    if rows:
        with path.open("w", newline="") as out:
            writer = csv.DictWriter(out, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)


def summarize(rows):
    groups = defaultdict(list)
    for r in rows:
        if r["status"] == "ok" and r["requested"] == r["observed"]:
            groups[r["layers"], r["cache_mib"], r["share"], r["observed"]].append(r)
    result = []
    for (layers, cache, share, mode), runs in groups.items():
        if sorted(r["repeat"] for r in runs) != [0, 1]:
            continue
        result.append(dict(layers=layers, cache_mib=cache, share=share, mode=mode,
                           tps=round(st.harmonic_mean([r["tps"] for r in runs]), 3),
                           p95_ms=round(st.mean(r["p95_ms"] for r in runs), 3),
                           tps1=round(runs[0]["tps"], 3), tps2=round(runs[1]["tps"], 3),
                           stable_hash=runs[0]["final_hash"] == runs[1]["final_hash"]))
    return sorted(result, key=lambda x: -x["tps"])


def main(exe, model, directory, mode):
    if mode not in ("quick", "full"):
        sys.exit("Use quick or full")
    out = Path(directory)
    rows = []
    failed = []
    print(f"Model: {Path(model).name}, mode: {mode}", flush=True)
    for layers in ([32] if mode == "quick" else [32, 24, 28, 36, 40, 44, 48]):
        path = out / f"layers-{layers}.log"
        print(f"Loading with -ncmoe {layers} ...", flush=True)
        with path.open("w") as log:
            proc = subprocess.run([exe, model, str(layers), mode], stdout=log, stderr=subprocess.STDOUT)
        runs = parse(path.read_text(errors="replace"), layers)
        rows.extend(runs)
        write_csv(out / "runs.csv", rows)
        summary = summarize(rows)
        write_csv(out / "summary.csv", summary)
        current = [r for r in summary if r["layers"] == layers]
        print(f"{layers}: {len(current)} complete pairs, "
              f"{sum(r['observed']=='fallback' for r in runs)} fallbacks, "
              f"{sum(r['status']=='skip' for r in runs)} VRAM skips", flush=True)
        if mode == "quick" and {r["mode"] for r in current} != {"graph", "host"}:
            sys.exit(f"Quick check failed. Pack results before proceeding. See {path}")
        if proc.returncode or not current or any(r["status"] not in ("ok", "skip") for r in runs):
            failed.append(layers)
            print(f"Check {path} (exit {proc.returncode})", flush=True)
            if proc.returncode and not runs and layers == 32:
                break
    if mode == "quick" and not failed:
        print("Quick check passed: graph and host confirmed.")
    for row in summarize(rows)[:5]:
        print(row)
    if failed:
        sys.exit(f"Incomplete placements: {failed}. Pack the partial results.")


if __name__ == "__main__":
    main(*sys.argv[1:])
