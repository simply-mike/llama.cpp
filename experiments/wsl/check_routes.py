import concurrent.futures, hashlib, json, os, signal, statistics, subprocess, threading, time, urllib.request
from pathlib import Path
import sys, runpy, socket
server, model, directory, mode = sys.argv[1:]
root = Path(directory)
root.mkdir(parents=True, exist_ok=False)
tune = runpy.run_path("scripts/moe-cache-tune.py")
with socket.socket() as sock:
    sock.bind(("127.0.0.1", 0))
    port = str(sock.getsockname()[1])
url = "http://127.0.0.1:" + port
prompts = ["Describe how to bake bread at home.", "Write Python code to sort records.", "Describe the geography of Iceland.", "Explain how batteries store energy."]
def run(seq, variant, n):
    args = [server, "-lm", "none", "--host", "127.0.0.1", "-m",model,"-ngl","99","-cmoe","-nr","--moe-cache-mib","512","--moe-cache-cpu-share","0.5","-c","2048","-np",str(n),"-t","4","-tb","4","--no-warmup","--port",port,"-lv","4"]
    barrier = threading.Barrier(n)
    def request(prompt):
        data = dict(prompt=prompt,n_predict=64,temperature=0,ignore_eos=True,cache_prompt=False,stream=True)
        req = urllib.request.Request(url+"/completion",json.dumps(data).encode(),{"Content-Type":"application/json"})
        barrier.wait()
        stamps, parts = [], []
        with urllib.request.urlopen(req,timeout=180) as resp:
            for line in resp:
                if not line.startswith(b"data: "): continue
                ev=json.loads(line[6:])
                if ev.get("stop"):
                    assert ev["tokens_predicted"]==64
                    break
                stamps.append(time.monotonic())
                parts.append(ev["content"])
        assert len(stamps)==64, len(stamps)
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
    # Discard the first 16 tokens in each stream to exclude prompt scheduling.
    times=[x[0][16:] for x in results]
    gaps=[1000*(b-a) for ts in times for a,b in zip(ts,ts[1:])]
    return dict(seq=seq,variant=variant,n=n,tps=sum(len(t)-1 for t in times)/(max(t[-1] for t in times)-min(t[0] for t in times)),p50=statistics.median(gaps),p95=statistics.quantiles(gaps,n=100)[94],outputs=[x[1] for x in results])

os.environ.pop("LLAMA_MOE_CACHE_TRACE", None)
if mode != "bench":
    sys.exit("use bench")
metrics = run("bench", "server", 4)
print(metrics)
log = (root / "bench-server-4.log").read_text()
metrics["graph_available"] = "the CPU computes its share of the misses while the graph runs" in log
print("In-graph CPU share available:", metrics["graph_available"])
(root / "metrics.json").write_text(json.dumps(metrics) + "\n")
