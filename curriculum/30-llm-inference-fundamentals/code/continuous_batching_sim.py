#!/usr/bin/env python3
"""
continuous_batching_sim.py -- Toy simulator: static batching vs continuous batching.

Run:   python3 continuous_batching_sim.py
       python3 continuous_batching_sim.py --requests 400 --max-batch 16 --seed 1
Needs: Python 3.8+, stdlib only. UNTESTED here. It is a TOY: time is counted in
       "decode steps", every step costs the same, prefill is charged as a number of
       extra steps. It demonstrates the SCHEDULING effect, not real GPU timings.

STATIC batching : take up to max_batch requests, run until the LONGEST finishes,
                  only then admit new ones. Finished slots sit idle ("bubbles").
CONTINUOUS      : after EVERY step, finished sequences leave and waiting ones join
                  immediately (iteration-level scheduling, as in the Orca paper).
"""
import argparse
import random


def make_requests(n, seed, arrival_rate):
    rng = random.Random(seed)
    t, reqs = 0.0, []
    for i in range(n):
        t += rng.expovariate(arrival_rate)               # Poisson arrivals (steps)
        out_len = max(1, int(rng.lognormvariate(4.0, 0.9)))  # heavy-tailed output lengths
        prompt = int(rng.uniform(32, 512))
        reqs.append({"id": i, "arrive": t, "out": out_len, "prompt": prompt})
    return reqs


def prefill_cost(prompt_tokens, chunk=512):
    """Charge ceil(prompt/chunk) steps for prefill (crude)."""
    return max(1, -(-prompt_tokens // chunk))


def run(reqs, max_batch, continuous):
    pending = sorted(reqs, key=lambda r: r["arrive"])
    waiting, running = [], []
    t, done, tokens, busy_slots, steps = 0.0, [], 0, 0, 0
    first_token = {}
    while pending or waiting or running:
        while pending and pending[0]["arrive"] <= t:
            waiting.append(pending.pop(0))
        can_admit = continuous or not running            # static: only when batch is empty
        if can_admit:
            while waiting and len(running) < max_batch:
                r = waiting.pop(0)
                t += prefill_cost(r["prompt"])           # prefill stalls the step loop (simplified)
                r["left"] = r["out"]
                running.append(r)
        if not running:                                  # idle: jump to next arrival
            if pending:
                t = max(t, pending[0]["arrive"])
            continue
        t += 1.0                                         # one decode step for the whole batch
        steps += 1
        busy_slots += len(running)
        for r in running:
            if r["id"] not in first_token:
                first_token[r["id"]] = t
            r["left"] -= 1
            tokens += 1
        for r in [r for r in running if r["left"] <= 0]:
            r["finish"] = t
            done.append(r)
        running = [r for r in running if r["left"] > 0]
    lat = sorted(r["finish"] - r["arrive"] for r in done)
    ttft = sorted(first_token[r["id"]] - r["arrive"] for r in done)
    p = lambda xs, q: xs[min(len(xs) - 1, int(q * len(xs)))]
    return {
        "total_time": t, "tok_per_step_time": tokens / t,
        "slot_util": busy_slots / (steps * max_batch),
        "lat_p50": p(lat, .5), "lat_p99": p(lat, .99),
        "ttft_p50": p(ttft, .5), "ttft_p99": p(ttft, .99),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--requests", type=int, default=300)
    ap.add_argument("--max-batch", type=int, default=16)
    ap.add_argument("--arrival-rate", type=float, default=0.25, help="requests per step")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    reqs = make_requests(a.requests, a.seed, a.arrival_rate)
    print(f"{'policy':<12}{'time':>9}{'tok/step':>10}{'slot util':>11}{'lat p50':>9}{'lat p99':>9}{'TTFT p50':>10}{'TTFT p99':>10}")
    for name, cont in (("static", False), ("continuous", True)):
        m = run([dict(r) for r in reqs], a.max_batch, cont)
        print(f"{name:<12}{m['total_time']:9.0f}{m['tok_per_step_time']:10.2f}{m['slot_util']:11.2f}"
              f"{m['lat_p50']:9.0f}{m['lat_p99']:9.0f}{m['ttft_p50']:10.0f}{m['ttft_p99']:10.0f}")
    print("\nExpected qualitative result: continuous > static in tok/step and slot utilisation, and far lower")
    print("TTFT/latency tails, because short requests no longer wait for the longest one in their batch.")


if __name__ == "__main__":
    main()
