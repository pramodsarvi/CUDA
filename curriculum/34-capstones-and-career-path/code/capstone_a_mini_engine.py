#!/usr/bin/env python3
"""
Capstone A - Mini inference engine (CPU/numpy teaching skeleton)
=================================================================
Run:   python3 capstone_a_mini_engine.py        (needs only: pip install numpy)
STATUS: untested in the authoring environment. Expected behaviour is explained
        at the bottom of the file and in README lesson 2.

What this teaches (the 4 pieces every LLM inference engine has):
  1. A model forward pass split into PREFILL (whole prompt) and DECODE (1 token).
  2. A KV cache so decode does not recompute old keys/values.
  3. A paged-style KV allocator (fixed-size blocks, free list).
  4. A continuous-batching scheduler (requests join/leave between steps).

The "model" is one random attention layer + output head. The point is the
ENGINE STRUCTURE, not the text quality. Your capstone replaces the numpy
math with CUDA kernels / PyTorch GPU tensors, step by step.
"""
import numpy as np

rng = np.random.default_rng(0)
D, VOCAB, BLOCK = 32, 50, 4          # model dim, vocab size, tokens per KV block
Wq, Wk, Wv, Wo = (rng.standard_normal((D, D)) / np.sqrt(D) for _ in range(4))
EMB = rng.standard_normal((VOCAB, D)) / np.sqrt(D)
HEAD = rng.standard_normal((D, VOCAB)) / np.sqrt(D)


def softmax(x):
    x = x - x.max(-1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(-1, keepdims=True)


def full_forward(tokens):
    """Reference: recompute everything (no cache). Returns logits of last token."""
    x = EMB[tokens]                       # [T, D]
    q, k, v = x @ Wq, x @ Wk, x @ Wv
    T = len(tokens)
    s = q @ k.T / np.sqrt(D)
    s[np.triu_indices(T, 1)] = -np.inf    # causal mask
    h = softmax(s) @ v @ Wo
    return (h[-1] + x[-1]) @ HEAD


class BlockPool:
    """Paged KV storage: a big pool of fixed-size blocks + a free list."""
    def __init__(self, n_blocks):
        self.k = np.zeros((n_blocks, BLOCK, D))
        self.v = np.zeros((n_blocks, BLOCK, D))
        self.free = list(range(n_blocks))

    def alloc(self):
        if not self.free:
            return None                   # out of memory -> scheduler must wait
        return self.free.pop()

    def release(self, blocks):
        self.free.extend(blocks)


class Request:
    def __init__(self, rid, prompt, max_new):
        self.rid, self.tokens, self.max_new = rid, list(prompt), max_new
        self.n_prompt = len(prompt)
        self.blocks, self.n_cached = [], 0     # block table + tokens in cache

    @property
    def done(self):
        return len(self.tokens) - self.n_prompt >= self.max_new


def append_kv(pool, req, k_row, v_row):
    """Write one token's K/V into the request's block table (allocating)."""
    if req.n_cached % BLOCK == 0:
        b = pool.alloc()
        if b is None:
            return False
        req.blocks.append(b)
    b = req.blocks[req.n_cached // BLOCK]
    pool.k[b, req.n_cached % BLOCK] = k_row
    pool.v[b, req.n_cached % BLOCK] = v_row
    req.n_cached += 1
    return True


def gather_kv(pool, req):
    """Read the request's K/V back (a real kernel does this gather inline)."""
    ks = np.concatenate([pool.k[b] for b in req.blocks])[: req.n_cached]
    vs = np.concatenate([pool.v[b] for b in req.blocks])[: req.n_cached]
    return ks, vs


def prefill(pool, req):
    """Process the whole prompt at once; fill cache; return last-token logits."""
    x = EMB[req.tokens]
    for i in range(len(req.tokens)):
        if not append_kv(pool, req, x[i] @ Wk, x[i] @ Wv):
            return None
    return step_logits(pool, req, x[-1])


def decode_one(pool, req):
    """One decode step: only the NEWEST token is processed."""
    x = EMB[req.tokens[-1]]
    if not append_kv(pool, req, x @ Wk, x @ Wv):
        return None
    return step_logits(pool, req, x)


def step_logits(pool, req, x_last):
    ks, vs = gather_kv(pool, req)
    q = x_last @ Wq
    p = softmax(q @ ks.T / np.sqrt(D))          # [n_cached]
    return (p @ vs @ Wo + x_last) @ HEAD


def serve(requests, n_blocks=12, max_batch=3):
    """Continuous batching: after EVERY step, finished requests leave and
    waiting requests join. (Static batching would wait for the whole batch.)"""
    pool, waiting, running, finished = BlockPool(n_blocks), list(requests), [], []
    step = 0
    while waiting or running:
        # admit new requests while there is batch room AND at least 1 free block
        while waiting and len(running) < max_batch and pool.free:
            r = waiting.pop(0)
            logits = prefill(pool, r)
            if logits is None:                  # OOM during prefill: undo, retry later
                pool.release(r.blocks)
                r.blocks, r.n_cached = [], 0
                waiting.insert(0, r)
                break
            r.tokens.append(int(logits.argmax()))
            running.append(r)
        # one decode step for every running request
        for r in list(running):
            if r.done:
                running.remove(r); pool.release(r.blocks); finished.append(r)
                continue
            logits = decode_one(pool, r)
            if logits is None:                  # TODO(exercise 9): preemption policy
                raise RuntimeError("KV pool exhausted - implement preemption")
            r.tokens.append(int(logits.argmax()))
        step += 1
        print(f"step {step:2d}  running={[r.rid for r in running]} "
              f"waiting={[r.rid for r in waiting]} free_blocks={len(pool.free)}")
    return finished


if __name__ == "__main__":
    # Correctness check 1: cached decode == full recompute (greedy).
    pool = BlockPool(16)
    r = Request(0, [3, 7, 1], max_new=5)
    lg = prefill(pool, r); r.tokens.append(int(lg.argmax()))
    for _ in range(4):
        lg = decode_one(pool, r); r.tokens.append(int(lg.argmax()))
    ref = list(r.tokens[:3])
    for _ in range(5):
        ref.append(int(full_forward(ref).argmax()))
    print("cached  :", r.tokens)
    print("recompute:", ref)
    assert r.tokens == ref, "KV cache path diverged from reference!"
    # Correctness check 2: scheduler runs several requests of different length.
    reqs = [Request(i, rng.integers(0, VOCAB, 3 + i).tolist(), 3 + 2 * i) for i in range(5)]
    for f in serve(reqs):
        print("req", f.rid, "->", f.tokens[f.n_prompt:])
# EXPECTED: first two lines identical and the assert passes (same math, only
# the caching differs; tiny float differences could in principle flip an
# argmax tie, which is very unlikely with random weights). Then a step log
# where short requests leave early and waiting ones join without the batch
# draining - that is continuous batching.
# NOTE: on macOS/Accelerate numpy builds you may see spurious RuntimeWarning
# 'overflow/divide by zero in matmul' lines; the results are still correct.
# NOTE: only layer-1 attention is modelled, so "cache == recompute" holds
# because K/V depend only on the token embedding. With multiple layers the
# cache must hold per-layer K/V (see README).
