"""Benchmark one patch at a time against the same upstream build."""
import json
import shutil
import statistics as st
import sys
import tempfile
from pathlib import Path

from placement import write_csv
from quality import compare, run
from routes_v2 import add_counts, summarize

variants = ["base", "routes", "v2", "mmid"]
plan = [(1, 90), (4, 90), (7, 90), (8, 0), (8, 50), (8, 90), (8, 100)]
corpus = "alternate"


def paired(rows):
    index = {(r["variant"], r["repeat"], r["batch"], round(100*r["share"])): r for r in rows}
    for batch, share in plan:
        for v in variants[1:]:
            a, b = [[index[name, i, batch, share] for i in range(len(variants))] for name in ("base", v)]
            base, trial = [st.harmonic_mean(r["tps"] for r in group) for group in (a, b)]
            yield dict(variant=v, batch=batch, share_pct=share, base_tps=base, trial_tps=trial,
                       delta_pct=100*(trial/base-1), wins=sum(y["tps"] > x["tps"] for x, y in zip(a, b)),
                       final_hash_matches=sum(y["final_hash"] == x["final_hash"] for x, y in zip(a, b)))


def main(directory, model, out):
    if shutil.disk_usage(directory).free < 3*2**30:
        sys.exit("Need 3 GiB for temporary Qwen3 captures")
    rows = []
    # Each build appears in each position once. Save only fully validated loads.
    for i in range(len(variants)):
        for v in variants[i:] + variants[:i]:
            checkpoint = out/f"speed-{i}-{corpus}-{v}.json"
            if checkpoint.exists():
                print(f"Reusing {checkpoint.name}", flush=True)
                runs = json.loads(checkpoint.read_text())
            else:
                runs = run(directory, model, out, corpus, v, plan, repeat=i)
                add_counts(checkpoint.with_suffix(".log"), runs)
                tmp = checkpoint.with_suffix(".tmp")
                tmp.write_text(json.dumps(runs))
                tmp.replace(checkpoint)
            rows.extend(runs)
            write_csv(out/"runs.csv", rows)
    write_csv(out/"summary.csv", summarize(rows, plan, variants))
    write_csv(out/"paired.csv", list(paired(rows)))

    results = []
    with tempfile.TemporaryDirectory(dir=directory) as tmpdir:
        root = Path(tmpdir)
        run(directory, model, out, corpus, "base", [(8, 90)], root/"base")
        for v in variants[1:]:
            run(directory, model, out, corpus, v, [(8, 90)], root/v)
            result = compare(directory/"compare", root/"base/8-90", root/v/"8-90", corpus, f"base-vs-{v}", out)
            results.append(result)
            write_csv(out/"quality.csv", results)
            (root/v/"8-90").unlink()
    if results[-1]["changed"]:
        print("WARNING: CPU MUL_MAT_ID logits differ from base")
    print("Suite complete.")


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]))
