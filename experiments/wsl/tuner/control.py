"""Check tuner choices on new seeds, then verify device work separately."""
import json
import re
import runpy
import shlex
import sys
from pathlib import Path


def instrument(path):
    code = path.read_text()
    marker = "        stats_small.hits   += counts[0] - g.dev.counts[0];"
    if code.count(marker) != 1:
        sys.exit("Unexpected upstream counter code")
    line = r'        LLAMA_LOG_INFO("control device hits=%lld copies=%lld\n", (long long) (counts[0] - g.dev.counts[0]), (long long) (counts[1] - g.dev.counts[1]));'
    path.write_text(code.replace(marker, line + "\n" + marker))


def check(log, share, probe):
    layers = re.findall(r"(\d+) layers: ubatches of up to [1-9]\d* tokens look up and fill the cache within the graph", log)
    stats = re.findall(r"ubatch <= 8: hits = (\d+), misses = (\d+) \((\d+) on the CPU\)", log)
    moved = re.findall(r"moved (\d+) layers .* to the compute buffer", log)
    if sum(map(int, layers)) != 36 + sum(map(int, moved)) or len(stats) != 1:
        sys.exit("Graph initialization or cache statistics incomplete. Pack the logs.")
    hits, misses, cpu = map(int, stats[0])
    if not hits + misses or (cpu > 0) != (share > 0):
        sys.exit("Unexpected CPU work. Pack the logs.")
    if probe:
        pairs = re.findall(r"control device hits=(\d+) copies=(\d+)", log)
        dh = sum(int(h) for h, _ in pairs)
        dc = sum(int(c) for _, c in pairs)
        if not dh + dc or (dh, dc + cpu) != (hits, misses):
            sys.exit("Device work not confirmed. Pack the logs.")
        print(f"Confirmed share {share}: {dh} device hits, {dc} copies, {cpu} CPU misses")


def main(script, directory, mode, *cmd):
    if mode == "instrument":
        instrument(Path(cmd[0]))
        return
    root = Path(directory)
    calib = root / "calibration"
    args = list(cmd)
    if (calib / "command.txt").read_text() != shlex.join(args):
        sys.exit("Calibration used a different server command. Run control without a previous ID.")
    choices = {}
    for variant in ("source", "patched"):
        text = (root / f"{variant}.txt").read_text()
        match = re.search(r"recommended: .*?--moe-cache-mib (\d+) --moe-cache-cpu-share ([0-9.]+)", text)
        if not match:
            sys.exit(f"No {variant} recommendation. Pack the logs.")
        choices[variant] = (int(match[1]), float(match[2]))
    mib = choices["source"][0]
    files = sorted(calib.glob("verify-*.json"))
    if choices["patched"][0] != mib or len(files) != 2 or len(list(calib.glob("run-*.json"))) != 6:
        sys.exit("Expected shared calibration and two untraced candidates")
    shares = sorted(json.loads(f.read_text())["share"] for f in files)
    if shares[0] != 0 or shares[1] <= 0 or any(s not in shares for _, s in choices.values()):
        sys.exit("Unexpected candidate shares")
    for f in files:
        check(f.with_suffix(".log").read_text(errors="replace"), json.loads(f.read_text())["share"], False)
    print("Recommendations", choices, flush=True)
    probe = mode == "probe"
    tuner = runpy.run_path(script)
    speeds = {s: [] for s in shares}
    for i, share in enumerate(shares if probe else shares + shares[::-1]):
        out = root / f"{mode}-{i}"
        out.mkdir()
        seed = 41 if probe else 21 + 2 * (i // 2)
        print(f"{mode} {i + 1}, share {share}, seed {seed}", flush=True)
        run = tuner["run_server"](args, str(out), mib, share, 64 if probe else 512, seed, mode, lambda: None, trace=False)
        log = (out / f"verify-{mib}-{share:g}.log").read_text(errors="replace")
        check(log, share, probe)
        speeds[share].append(1000 * run["tokens"] / run["ms"])
    if not probe:
        result = dict(choices=choices, repeat_tps=speeds)
        (root / "control.json").write_text(json.dumps(result, indent=2) + "\n")
        print(result)
    else:
        print("Control complete. Pack results.")


if __name__ == "__main__":
    main(*sys.argv[1:])
