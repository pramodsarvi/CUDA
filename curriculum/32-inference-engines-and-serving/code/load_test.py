#!/usr/bin/env python3
# RUN_SKIP: needs a live OpenAI-compatible server (--url, --model)
"""Open-loop load generator for an OpenAI-compatible streaming endpoint (stdlib only).
Run:  python3 load_test.py --url http://localhost:8000/v1/completions --model MODEL \
        --rate 4 --duration 30 --prompt-tokens 512 --max-tokens 128
Measures per request: TTFT, TPOT (mean inter-chunk gap), E2E; prints p50/p95/p99 + goodput.
Open-loop = arrivals follow a Poisson process regardless of server speed (realistic; avoids
coordinated omission). Assumes the server streams SSE lines 'data: {...}' and ends with
'data: [DONE]'. Endpoint/field names follow the OpenAI-style API that vLLM/SGLang expose;
verify against your server's docs. UNTESTED here. Each SSE chunk ~ one token (approximation).
"""
import argparse, json, random, threading, time, urllib.request

def one_request(args, results):
    prompt = " ".join(random.choice(["alpha", "beta", "gamma", "delta"]) for _ in range(args.prompt_tokens))
    body = json.dumps({"model": args.model, "prompt": prompt, "max_tokens": args.max_tokens,
                       "stream": True, "temperature": 0}).encode()
    req = urllib.request.Request(args.url, body, {"Content-Type": "application/json"})
    t0 = time.perf_counter(); stamps = []
    try:
        with urllib.request.urlopen(req, timeout=300) as r:
            for line in r:
                line = line.decode().strip()
                if not line.startswith("data:"): continue
                if line.endswith("[DONE]"): break
                stamps.append(time.perf_counter())
    except Exception as e:
        results.append({"err": str(e)}); return
    if not stamps: results.append({"err": "no tokens"}); return
    gaps = [b - a for a, b in zip(stamps, stamps[1:])]
    results.append({"ttft": stamps[0] - t0, "tpot": sum(gaps) / len(gaps) if gaps else 0.0,
                    "e2e": stamps[-1] - t0, "n": len(stamps)})

def pct(xs, q):
    xs = sorted(xs); return xs[min(len(xs) - 1, int(q * len(xs)))] if xs else float("nan")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True); ap.add_argument("--model", required=True)
    ap.add_argument("--rate", type=float, default=2.0, help="requests/sec (Poisson)")
    ap.add_argument("--duration", type=float, default=20.0)
    ap.add_argument("--prompt-tokens", type=int, default=256)
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--slo-ttft", type=float, default=1.0); ap.add_argument("--slo-tpot", type=float, default=0.05)
    a = ap.parse_args()
    results, threads, start = [], [], time.perf_counter()
    while time.perf_counter() - start < a.duration:
        th = threading.Thread(target=one_request, args=(a, results)); th.start(); threads.append(th)
        time.sleep(random.expovariate(a.rate))          # exponential inter-arrival
    for th in threads: th.join()
    ok = [r for r in results if "err" not in r]; wall = time.perf_counter() - start
    print(f"sent={len(results)} ok={len(ok)} errors={len(results)-len(ok)} wall={wall:.1f}s")
    for k in ("ttft", "tpot", "e2e"):
        xs = [r[k] for r in ok]
        print(f"{k}: p50={pct(xs,.5)*1e3:.1f}ms p95={pct(xs,.95)*1e3:.1f}ms p99={pct(xs,.99)*1e3:.1f}ms")
    good = sum(1 for r in ok if r["ttft"] <= a.slo_ttft and r["tpot"] <= a.slo_tpot)
    print(f"output tok/s={sum(r['n'] for r in ok)/wall:.1f}  goodput={good/wall:.2f} req/s "
          f"(SLO ttft<={a.slo_ttft}s tpot<={a.slo_tpot}s)")
if __name__ == "__main__": main()
