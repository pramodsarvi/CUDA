#!/usr/bin/env python3
"""Continuous batching + chunked prefill simulator (pure Python).
Run:  python3 scheduler_sim.py
Step-time model (ILLUSTRATIVE, not measured): t = FIXED + PER_TOKEN * tokens_in_step.
Compares: (A) whole-prompt prefill scheduled first vs (B) token-budget chunked prefill.
Watch: decode stalls (inter-token latency spikes) when a long prompt arrives.
"""
FIXED_MS, PER_TOKEN_MS = 8.0, 0.05

def simulate(chunked, budget=512, long_prompt=8000, n_decoders=16, steps=60):
    # n_decoders requests already decoding; a long prompt arrives at step 5.
    prefill_left, t, last_tok_time, itl, ttft_done = 0, 0.0, [0.0]*n_decoders, [], None
    arrive_step = 5; arrive_t = 0.0
    for s in range(steps):
        tokens = n_decoders                       # every decoder emits 1 token this step
        if s == arrive_step: prefill_left = long_prompt; arrive_t = t
        if prefill_left > 0:
            if chunked: take = min(prefill_left, max(0, budget - n_decoders))
            else:       take = prefill_left       # whole prompt in one step
            tokens += take; prefill_left -= take
        t += FIXED_MS + PER_TOKEN_MS * tokens
        if arrive_step <= s and prefill_left == 0 and ttft_done is None: ttft_done = t
        for i in range(n_decoders):
            itl.append(t - last_tok_time[i]); last_tok_time[i] = t
    itl.sort()
    p = lambda q: itl[int(q * (len(itl)-1))]
    ttft = (ttft_done - arrive_t) if ttft_done else float('nan')
    return p(0.5), p(0.99), max(itl), ttft

if __name__ == "__main__":
    for chunked in (False, True):
        p50, p99, mx, ttft = simulate(chunked)
        print(f"chunked={chunked!s:5}  ITL p50={p50:6.1f}ms p99={p99:6.1f}ms max={mx:6.1f}ms "
              f"| long-prompt TTFT~{ttft:7.1f}ms")
    print("Expect: chunking slashes ITL max (no stall) but lengthens the long prompt's TTFT.")
