import concurrent.futures, hashlib, json, os, signal, statistics, subprocess, threading, time, urllib.request
from pathlib import Path
import sys, runpy, re, socket
server, model, directory, mode = sys.argv[1:]
root = Path(directory)
root.mkdir(parents=True, exist_ok=False)
tune = runpy.run_path("scripts/moe-cache-tune.py")
with socket.socket() as sock:
    sock.bind(("127.0.0.1", 0))
    port = str(sock.getsockname()[1])
url = "http://127.0.0.1:" + port
prompts = ["Describe how to bake bread at home.", "Write Python code to sort records.", "Describe the geography of Iceland.", "Explain how batteries store energy."]
def run(seq, variant, n, share="0.5", cpu_layers=None):
    args = [server, "-lm", "none", "--host", "127.0.0.1", "-m",model,"-ngl","99","-cmoe","-nr","--moe-cache-mib","512","--moe-cache-cpu-share",share,"-c","2048","-np",str(n),"-t","4","-tb","4","--no-warmup","--port",port,"-lv","4"]
    if cpu_layers is not None:
        i = args.index("-cmoe")
        args[i:i+1] = ["-ncmoe", str(cpu_layers)]
    tokens = 24 if mode == "probe" else 64
    if mode == "probe":
        args[args.index("-lv") + 1] = "5"
    barrier = threading.Barrier(n)
    def request(prompt):
        data = dict(prompt=prompt,n_predict=tokens,temperature=0,ignore_eos=True,cache_prompt=False,stream=True)
        req = urllib.request.Request(url+"/completion",json.dumps(data).encode(),{"Content-Type":"application/json"})
        barrier.wait()
        stamps, parts = [], []
        with urllib.request.urlopen(req,timeout=180) as resp:
            for line in resp:
                if not line.startswith(b"data: "): continue
                ev=json.loads(line[6:])
                if ev.get("stop"):
                    assert ev["tokens_predicted"]==tokens
                    break
                stamps.append(time.monotonic())
                parts.append(ev["content"])
        assert len(stamps)==tokens, len(stamps)
        return stamps, hashlib.sha256(''.join(parts).encode()).hexdigest()[:12]
    with (root/f"{seq}-{variant}-{n}.log").open("w") as log:
        proc=subprocess.Popen(args,stdout=log,stderr=log,creationflags=tune["NEW_GROUP"])
        try:
            for i in range(960):
                if proc.poll() is not None: raise RuntimeError("server exited")
                try:
                    if json.load(urllib.request.urlopen(url+"/health", timeout=1))["status"]=="ok":break
                except OSError: pass
                time.sleep(.25)
            else: raise TimeoutError("server startup")
            with concurrent.futures.ThreadPoolExecutor(n) as pool:
                results=list(pool.map(request,prompts[:n]))
        finally:
            if proc.poll() is None: proc.send_signal(tune["STOP_SIGNAL"])
            proc.wait(timeout=45)
    if mode == "probe":
        return
    # Discard the first 16 tokens in each stream to exclude prompt scheduling.
    times=[x[0][16:] for x in results]
    gaps=[1000*(b-a) for ts in times for a,b in zip(ts,ts[1:])]
    return dict(seq=seq,variant=variant,n=n,tps=sum(len(t)-1 for t in times)/(max(t[-1] for t in times)-min(t[0] for t in times)),p50=statistics.median(gaps),p95=statistics.quantiles(gaps,n=100)[94],outputs=[x[1] for x in results])

if mode == "probe":
    os.environ["LLAMA_MOE_CACHE_DIAG"] = "1"
    for key in ("LLAMA_MOE_CACHE_TRACE", "LLAMA_MOE_CACHE_IN_GRAPH", "LLAMA_ARG_CPU_MOE", "LLAMA_ARG_N_CPU_MOE"):
        os.environ.pop(key, None)
    if "GGML_CUDA_NO_PINNED" in os.environ:
        sys.exit("Unset GGML_CUDA_NO_PINNED before probing")

    def probe(name, share, layers=None):
        print(f"Testing {name}: cpu-share={share}, CPU MoE layers={layers or 'all'}", flush=True)
        run("probe", name, 4, share, layers)
        log = (root / f"probe-{name}-4.log").read_text(errors="replace")
        for line in log.splitlines():
            if any(key in line for key in ("moe-diag:", "within the graph", "of pinned memory", "MoE cache size")):
                print(line)
        if "moe-diag:" not in log and "within the graph" not in log:
            sys.exit("No cache diagnostics. Check the build and server log.")
        active = "moe-diag: device lookup" in log
        print(f"{name}: device lookup observed = {active}", flush=True)
        return active, log

    active, log = probe("all", "0.5")
    if not active:
        probe("zero", "0")
    if "Qwen3-30B-A3B" in log and (not active or "moe-diag: group " in log):
        probe("partial", "0.5", 32)
    sys.exit(0)

if mode not in ("verify", "bench"):
    raise ValueError("use verify or bench")
os.environ.pop("LLAMA_MOE_CACHE_TRACE", None)
if mode == "bench":
    metrics = run("bench", "server", 4)
    print(metrics)
    log = (root / "bench-server-4.log").read_text()
    metrics["graph_available"] = "the CPU computes its share of the misses while the graph runs" in log
    print("In-graph CPU share available:", metrics["graph_available"])
    if not metrics["graph_available"] and os.getenv("LLAMA_MOE_CACHE_IN_GRAPH") != "0":
        print("No in-graph CPU share reported. Run the probe before comparing with bench-host.")
    (root / "metrics.json").write_text(json.dumps(metrics) + "\n")
    sys.exit(0)
trace=root/'verify.mct'
os.environ['LLAMA_MOE_CACHE_TRACE']=str(trace)
run('verify','trial',4)
trace=tune['read_trace'](trace)
original=tune['ClassLRU'].plan
tot=[0,0,0]
batches=[]
def plan(self,il,ids,k,zero,n_cpu):
    batches.append(len(ids)//k)
    fill,cpu=original(self,il,ids,k,zero,n_cpu)
    tot[0]+=len(set(ids))-fill-cpu
    tot[1]+=fill+cpu
    tot[2]+=cpu
    return fill,cpu
tune['ClassLRU'].plan=plan
tune['replay'](trace,512,.5,0)
log=(root/'verify-trial-4.log').read_text()
values=re.findall(r'ubatch\s+[<>]=? 8: hits = (\d+), misses = (\d+) \((\d+) on the CPU\)',log)
actual=list(map(sum,zip(*[tuple(map(int,v)) for v in values])))
print('hits/misses/cpu: replay',tot,'actual',actual)
print('largest batch:', max(batches))
assert actual==tot and max(batches)>1
