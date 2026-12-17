"""Check pointwise differences on fixed inputs. Do not time the capture runs."""
import csv
import math
import shutil
import statistics as st
import subprocess
import sys
import tempfile
from pathlib import Path

from placement import parse, write_csv


def compare(exe, a, b, corpus, label, out):
    path = out / f"{corpus}-{label}-{b.name}.csv"
    with path.open("w") as log:
        subprocess.run([exe, a, b], stdout=log, check=True)
    with path.open() as log:
        rows = list(csv.DictReader(log))
    batch = int(b.name.split("-")[0])
    scored = [r for r in rows if int(r["target"]) >= 0]
    if len(rows) != batch*128 or len(scored) != batch*127:
        sys.exit(f"Truncated capture for {path}")
    delta = st.mean(float(r["nll_b"]) - float(r["nll_a"]) for r in scored)
    return dict(corpus=corpus, comparison=label, case=b.name, positions=len(rows),
                changed=sum(float(r["max_abs"]) > 0 for r in rows),
                top1_changes=sum(r["top1_match"] == "0" for r in rows),
                mean_kl=st.mean(float(r["kl"]) for r in rows),
                max_kl=max(float(r["kl"]) for r in rows),
                rmse=math.sqrt(st.mean(float(r["rmse"])**2 for r in rows)),
                max_abs=max(float(r["max_abs"]) for r in rows),
                delta_nll=delta, relative_ppl_pct=100*math.expm1(delta))


def run(directory, model, out, corpus, variant, plan, dump=None, repeat=None):
    cmd = [directory / variant, model, "36", "matrix", corpus]
    if dump is not None:
        dump.mkdir()
        cmd.append(dump)
    name = "capture" if repeat is None else f"speed-{repeat}"
    path = out / f"{name}-{corpus}-{variant}.log"
    print(path.name, flush=True)
    with path.open("w") as log:
        proc = subprocess.run(cmd, input="".join(f"{n} {s} 4096\n" for n, s in plan),
                              text=True, stdout=log, stderr=subprocess.STDOUT)
    runs = parse(path.read_text(errors="replace"), 36)
    if proc.returncode or [(r.get("batch"), round(r["share"]*100)) for r in runs] != plan or any(
            r["status"] != "ok" or r["observed"] != "graph" or bool(r["share"]) != bool(r["cpu"]) for r in runs):
        sys.exit(f"Check CUDA lookup, CPU activity and free memory in {path}. Pack partial results.")
    for row in runs:
        row.update(corpus=corpus, variant=variant, repeat=repeat)
    return runs


def main(directory, model, out):
    if shutil.disk_usage(directory).free < 7*2**30:
        sys.exit("Need 7 GiB of temporary space for paired Qwen3 captures")
    results = []
    for corpus in ("original", "alternate"):
        plan = [(8, 0), (8, 90), (8, 100), (8, 50), (1, 90)]
        with tempfile.TemporaryDirectory(dir=directory) as tmp:
            base, routes = Path(tmp)/"base", Path(tmp)/"routes"
            for variant in (base, routes):
                run(directory, model, out, corpus, variant.name, plan, variant)
            for batch, share in plan:
                case = f"{batch}-{share}"
                pair = compare(directory/"compare", base/case, routes/case, corpus, "routes", out)
                results.append(pair)
                if (share == 0 or batch == 1) and pair["changed"]:
                    print(f"WARNING: control logits differ for {corpus} {case}", flush=True)
                if batch == 8 and share:
                    results.append(compare(directory/"compare", base/"8-0", base/case, corpus, "base-vs-zero", out))
                write_csv(out/"quality.csv", results)
    speeds = []
    for i in range(3):
        order = ["base", "routes"] if i != 1 else ["routes", "base"]
        for variant in order:
            speeds.extend(run(directory, model, out, "alternate", variant, [(8, 90), (4, 90)], repeat=i))
            write_csv(out/"speed.csv", speeds)
    print("Quality checks recorded. Pack results.")


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]))
