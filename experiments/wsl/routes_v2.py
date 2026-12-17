"""Measure CUDA CPU routes, speed and logit changes on the same fixed inputs."""
import re
import shutil
import statistics as st
import sys
import tempfile
from pathlib import Path

from placement import write_csv
from quality import compare, run


def instrument(path):
    # host_call_store already counts the nonnegative entries of host_ids.
    source = path.read_text()
    for marker, line in [
        ("std::atomic<size_t> n_cpu{0};", "std::atomic<size_t> n_routes{0};"),
        ("hp.n_cpu.fetch_add(n_miss);", "hp.n_routes.fetch_add(count, std::memory_order_relaxed);"),
        ("const size_t n_cpu = hp.n_cpu.exchange(0);",
         r'LLAMA_LOG_INFO("routes host rows=%zu\n", hp.n_routes.exchange(0));'),
    ]:
        if source.count(marker) != 1:
            sys.exit(f"Unexpected source in {path}: {marker}")
        source = source.replace(marker, line + "\n        " + marker)
    path.write_text(source)


def add_counts(path, runs):
    blocks = path.read_text(errors="replace").split("PLACEMENT_BEGIN ")[1:]
    if len(blocks) != len(runs):
        sys.exit(f"Incomplete run in {path}")
    for block, row in zip(blocks, runs):
        counts = re.findall(r"routes host rows=(\d+)", block)
        rows = sum(map(int, counts))
        if not counts or not row["cpu"] <= rows <= row["batch"] * row["cpu"]:
            sys.exit(f"Invalid route counters in {path}")
        row["cpu_routes"] = rows


def summarize(rows, plan, variants):
    summary = []
    fields = ("final_hash", "hits", "misses", "cpu", "cpu_routes", "device_copies")
    for batch, share in plan:
        case = [r for r in rows if r["batch"] == batch and round(r["share"]*100) == share]
        groups = {v: [r for r in case if r["variant"] == v] for v in variants}
        for v, runs in groups.items():
            same = all(a[k] == b[k] for a, b in zip(runs, groups["base"]) for k in fields)
            if v == "v2" and (batch < 8 or share in (0, 100)) and not same:
                print(f"WARNING: control differs for batch {batch}, share {share}", flush=True)
            summary.append(dict(batch=batch, share_pct=share, variant=v,
                                tps=st.harmonic_mean(r["tps"] for r in runs),
                                median_p95_ms=st.median(r["p95_ms"] for r in runs),
                                mean_cpu_routes=st.mean(r["cpu_routes"] for r in runs),
                                mean_copies=st.mean(r["device_copies"] for r in runs),
                                matches_base=same))
    return summary


def main(directory, model, out):
    if shutil.disk_usage(directory).free < 3*2**30:
        sys.exit("Need 3 GiB for temporary Qwen3 captures")
    corpus = "alternate"
    variants = ["base", "routes", "v2"]
    plan = [(1, 90), (4, 90), (7, 90), (8, 0), (8, 50), (8, 90), (8, 100)]
    rows = []
    for i in range(3):
        for v in variants[i:] + variants[:i]:
            runs = run(directory, model, out, corpus, v, plan, repeat=i)
            add_counts(out/f"speed-{i}-{corpus}-{v}.log", runs)
            rows.extend(runs)
            write_csv(out/"runs.csv", rows)
    write_csv(out/"summary.csv", summarize(rows, plan, variants))

    with tempfile.TemporaryDirectory(dir=directory) as tmp:
        root = Path(tmp)
        for v in variants:
            run(directory, model, out, corpus, v, [(8, 90)], root/v)
        results = []
        for a, b in [("base", "routes"), ("base", "v2"), ("routes", "v2")]:
            results.append(compare(directory/"compare", root/a/"8-90", root/b/"8-90", corpus, f"{a}-vs-{b}", out))
            write_csv(out/"quality.csv", results)
    print("Routes v2 checks recorded. Pack results.")


if __name__ == "__main__":
    if sys.argv[1] == "instrument":
        instrument(Path(sys.argv[2]))
    else:
        main(Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]))
