#!/usr/bin/env python3
"""
inference_algos.py  --  Module 40: inference-side algorithms, pure Python (stdlib only).

Run:   python3 inference_algos.py          (no GPU, no numpy needed)
Every section prints a small trace and asserts correctness. These are the
*design* references; the CUDA files in this folder implement the numeric ones.

Sections:
  1 online softmax          5 speculative decoding (exact distribution check)
  2 flash-attention tiling  6 beam search
  3 paged-attention table   7 KV eviction (LRU / sliding window + sinks)
  4 radix-tree prefix cache 8 MoE top-k routing + load-balancing loss
                            9 continuous-batching scheduler
"""
import math, random
from collections import OrderedDict

def close(a, b, tol=1e-9):
    return abs(a - b) <= tol * max(1.0, abs(a), abs(b))

# ---------------------------------------------------------------- 1
def softmax_3pass(x):
    m = max(x); e = [math.exp(v - m) for v in x]; s = sum(e)
    return [v / s for v in e]

def online_softmax_stats(x):
    """One pass: maintain running max m and running denominator d."""
    m, d = -math.inf, 0.0
    for v in x:
        m_new = max(m, v)
        d = d * math.exp(m - m_new) + math.exp(v - m_new)   # rescale old sum
        m = m_new
    return m, d

def online_softmax(x):
    m, d = online_softmax_stats(x)
    return [math.exp(v - m) / d for v in x]

def merge_stats(a, b):
    """Associative combine of (m,d) pairs -> usable as a parallel reduction."""
    (ma, da), (mb, db) = a, b
    m = max(ma, mb)
    return m, da * math.exp(ma - m) + db * math.exp(mb - m)

def demo_online_softmax():
    x = [1.0, 3.0, 2.0]
    m, d = online_softmax_stats(x)
    print("[1] x=%s -> m=%.4f d=%.4f (hand: 3, 1.5032)" % (x, m, d))
    assert m == 3.0 and abs(d - 1.5032) < 1e-4
    for a, b in zip(softmax_3pass(x), online_softmax(x)):
        assert close(a, b)
    # parallel merge of halves equals sequential
    big = [random.uniform(-5, 5) for _ in range(64)]
    s = merge_stats(online_softmax_stats(big[:20]), online_softmax_stats(big[20:]))
    t = online_softmax_stats(big)
    assert close(s[0], t[0]) and close(s[1], t[1])
    print("    softmax probs", [round(p, 4) for p in online_softmax(x)])

# ---------------------------------------------------------------- 2
def attention_ref(q, K, V):
    s = [sum(a * b for a, b in zip(q, k)) for k in K]       # (no 1/sqrt(d) here)
    p = softmax_3pass(s)
    return [sum(p[j] * V[j][c] for j in range(len(V))) for c in range(len(V[0]))]

def flash_attention_one_query(q, K, V, Bc):
    """Stream K/V in tiles of Bc keys; never materialise all scores."""
    dv = len(V[0])
    m, l, o = -math.inf, 0.0, [0.0] * dv
    for j0 in range(0, len(K), Bc):
        Kt, Vt = K[j0:j0 + Bc], V[j0:j0 + Bc]
        s = [sum(a * b for a, b in zip(q, k)) for k in Kt]
        m_new = max(m, max(s))
        alpha = math.exp(m - m_new)                          # rescale factor
        p = [math.exp(v - m_new) for v in s]
        l = l * alpha + sum(p)
        o = [o[c] * alpha + sum(p[j] * Vt[j][c] for j in range(len(Vt))) for c in range(dv)]
        m = m_new
    return [v / l for v in o]

def demo_flash():
    # the hand trace in README: scores [1,3,2,0], V=[10,20,30,40], d=1
    # emulate with q=[1], K=[[1],[3],[2],[0]] so scores = k.
    q = [1.0]; K = [[1.0], [3.0], [2.0], [0.0]]; V = [[10.0], [20.0], [30.0], [40.0]]
    out = flash_attention_one_query(q, K, V, 2)[0]
    ref = attention_ref(q, K, V)[0]
    print("[2] flash tiled out=%.3f  reference=%.3f (hand: ~22.14)" % (out, ref))
    assert abs(out - 22.14) < 1e-2 and close(out, ref)
    for _ in range(20):
        N, d = random.randint(1, 40), 4
        q = [random.gauss(0, 2) for _ in range(d)]
        K = [[random.gauss(0, 2) for _ in range(d)] for _ in range(N)]
        V = [[random.gauss(0, 1) for _ in range(d)] for _ in range(N)]
        a = flash_attention_one_query(q, K, V, random.randint(1, 8)); b = attention_ref(q, K, V)
        assert all(close(x, y, 1e-9) for x, y in zip(a, b))

# ---------------------------------------------------------------- 3
class BlockAllocator:
    def __init__(self, n_blocks): self.free = list(range(n_blocks)); self.ref = {}
    def alloc(self):
        if not self.free: raise MemoryError("out of KV blocks")
        b = self.free.pop(0); self.ref[b] = 1; return b
    def share(self, b): self.ref[b] += 1
    def release(self, b):
        self.ref[b] -= 1
        if self.ref[b] == 0: del self.ref[b]; self.free.append(b)

class PagedSeq:
    def __init__(self, alloc, bs): self.a, self.bs, self.table, self.len = alloc, bs, [], 0
    def append_token(self):
        if self.len % self.bs == 0: self.table.append(self.a.alloc())   # new block
        else:
            b = self.table[-1]
            if self.a.ref[b] > 1:                                       # copy-on-write
                self.a.release(b); self.table[-1] = self.a.alloc()
        self.len += 1
    def locate(self, pos):  # logical -> (physical block, offset)
        return self.table[pos // self.bs], pos % self.bs
    def fork(self):
        c = PagedSeq(self.a, self.bs); c.table = list(self.table); c.len = self.len
        for b in c.table: self.a.share(b)
        return c

def demo_paged():
    a = BlockAllocator(8); s = PagedSeq(a, 4)
    for _ in range(10): s.append_token()
    assert s.table == [0, 1, 2] and s.locate(9) == (2, 1)
    print("[3] len 10, bs 4 -> table", s.table, " pos 9 ->", s.locate(9))
    c = s.fork(); assert a.ref[0] == 2 and a.ref[2] == 2
    c.append_token()                    # len 10 -> 11, last block shared -> copy-on-write
    assert c.table[:2] == [0, 1] and c.table[2] != 2 and a.ref[2] == 1
    print("    after fork+append: parent", s.table, "child", c.table, "(block 2 CoW'd)")
    waste_paged = (-s.len) % 4
    print("    internal waste <= bs-1 tokens; here %d" % waste_paged)

# ---------------------------------------------------------------- 4
class RNode:
    def __init__(self): self.edges = {}   # first token -> (label list, child)
class RadixCache:
    def __init__(self): self.root = RNode()
    def match(self, toks):
        n, i = self.root, 0
        while i < len(toks) and toks[i] in n.edges:
            lab, ch = n.edges[toks[i]]
            k = 0
            while k < len(lab) and i + k < len(toks) and lab[k] == toks[i + k]: k += 1
            i += k
            if k < len(lab): break
            n = ch
        return i
    def insert(self, toks):
        n, i = self.root, 0
        while i < len(toks):
            t = toks[i]
            if t not in n.edges:
                n.edges[t] = (list(toks[i:]), RNode()); return
            lab, ch = n.edges[t]
            k = 0
            while k < len(lab) and i + k < len(toks) and lab[k] == toks[i + k]: k += 1
            if k < len(lab):                      # split edge
                mid = RNode(); mid.edges[lab[k]] = (lab[k:], ch)
                n.edges[t] = (lab[:k], mid); ch = mid
            n, i = ch, i + k
    def count_edges(self):
        def rec(n): return sum(1 + rec(c) for _, c in n.edges.values())
        return rec(self.root)

def demo_radix():
    r = RadixCache()
    r.insert([1, 2, 3, 4]); r.insert([1, 2, 5]); r.insert([7])
    assert r.match([1, 2, 3, 4, 9]) == 4 and r.match([1, 2, 5, 6]) == 3
    assert r.match([1, 2, 8]) == 2 and r.match([9]) == 0
    print("[4] radix: match([1,2,3,4,9])=4 match([1,2,8])=2 edges=%d (hand: 4)" % r.count_edges())
    assert r.count_edges() == 4   # [1,2] -> {[3,4], [5]}, plus [7]

# ---------------------------------------------------------------- 5
def spec_step(p, q, rng):
    """p = target dist, q = draft dist over same vocab. Returns one token."""
    x = rng.choices(range(len(q)), weights=q)[0]
    if rng.random() < min(1.0, p[x] / q[x]):
        return x
    resid = [max(0.0, pi - qi) for pi, qi in zip(p, q)]
    z = sum(resid)
    return rng.choices(range(len(p)), weights=[r / z for r in resid])[0]

def spec_exact(p, q):
    """Closed-form output distribution of spec_step."""
    resid = [max(0.0, pi - qi) for pi, qi in zip(p, q)]; z = sum(resid)
    rej = sum(qi * (1 - min(1.0, pi / qi)) for pi, qi in zip(p, q) if qi > 0)
    return [q[i] * min(1.0, p[i] / q[i]) + rej * (resid[i] / z if z > 0 else 0.0)
            if q[i] > 0 else rej * (resid[i] / z) for i in range(len(p))]

def demo_spec():
    p = [0.5, 0.5]; q = [0.8, 0.2]
    out = spec_exact(p, q); print("[5] p=%s q=%s exact output=%s" % (p, q, out))
    assert all(close(a, b) for a, b in zip(out, p))
    for _ in range(200):
        V = random.randint(2, 6)
        p = [random.random() + 1e-3 for _ in range(V)]; q = [random.random() + 1e-3 for _ in range(V)]
        p = [x / sum(p) for x in p]; q = [x / sum(q) for x in q]
        assert all(close(a, b, 1e-9) for a, b in zip(spec_exact(p, q), p))
    rng = random.Random(0); cnt = [0, 0]
    for _ in range(40000): cnt[spec_step([0.5, 0.5], [0.8, 0.2], rng)] += 1
    print("    empirical freq of token0 = %.3f (expect 0.5)" % (cnt[0] / 40000))
    assert abs(cnt[0] / 40000 - 0.5) < 0.02
    # expected accepted fraction alpha = sum min(p,q)
    print("    acceptance alpha = sum_i min(p_i,q_i) = %.2f" % sum(map(min, [.5, .5], [.8, .2])))

# ---------------------------------------------------------------- 6
def beam_search(step_logp, vocab, width, steps, bos=0):
    beams = [([bos], 0.0)]
    for _ in range(steps):
        cand = []
        for seq, sc in beams:
            lp = step_logp(seq)
            for t in range(vocab): cand.append((seq + [t], sc + lp[t]))
        cand.sort(key=lambda c: -c[1]); beams = cand[:width]
    return beams

def demo_beam():
    table = {(0,): [0.6, 0.4], (0, 0): [0.5, 0.5], (0, 1): [0.9, 0.1]}
    f = lambda s: [math.log(x) for x in table.get(tuple(s), [0.5, 0.5])]
    b = beam_search(f, 2, 1, 2)    # greedy
    b2 = beam_search(f, 2, 2, 2)
    print("[6] greedy best", b[0][0], round(math.exp(b[0][1]), 3), "| beam2 best", b2[0][0], round(math.exp(b2[0][1]), 3))
    assert b[0][0] == [0, 0, 0] and close(math.exp(b[0][1]), 0.3)
    assert b2[0][0] == [0, 1, 0] and close(math.exp(b2[0][1]), 0.36)   # beam beats greedy

# ---------------------------------------------------------------- 7
class LRUKV:
    def __init__(self, cap): self.cap, self.d = cap, OrderedDict()
    def touch(self, k):
        if k in self.d: self.d.move_to_end(k)
        else:
            self.d[k] = 1
            if len(self.d) > self.cap: self.d.popitem(last=False)

def window_with_sinks(n_tokens, n_sink, window):
    """Token positions kept by StreamingLLM-style policy."""
    keep = set(range(min(n_sink, n_tokens)))
    keep |= set(range(max(n_sink, n_tokens - window), n_tokens))
    return sorted(keep)

def demo_evict():
    c = LRUKV(3)
    for k in "ABCADE": c.touch(k)      # A B C A -> order B C A ; D evicts B ; E evicts C
    print("[7] LRU cap3 after A B C A D E ->", list(c.d))
    assert list(c.d) == ["A", "D", "E"]
    kept = window_with_sinks(12, 2, 4); print("    sinks=2 window=4 of 12 tokens keeps", kept)
    assert kept == [0, 1, 8, 9, 10, 11]

# ---------------------------------------------------------------- 8
def moe_route(logits, k):
    """Top-k gating: softmax over all experts, keep k, renormalise over kept."""
    out = []
    for row in logits:
        p = softmax_3pass(row)
        idx = sorted(range(len(p)), key=lambda i: -p[i])[:k]
        z = sum(p[i] for i in idx)
        out.append([(i, p[i] / z) for i in idx])
    return out

def load_balance_loss(logits, k):
    """Switch/GShard-style aux loss: E * sum_e f_e * P_e."""
    T, E = len(logits), len(logits[0])
    f = [0.0] * E; P = [0.0] * E
    for row in logits:
        p = softmax_3pass(row)
        for i in sorted(range(E), key=lambda i: -p[i])[:k]: f[i] += 1.0 / (T * k)
        for i in range(E): P[i] += p[i] / T
    return E * sum(fe * pe for fe, pe in zip(f, P))

def capacity_drop(assign, E, cap):
    """assign: list of expert id per token (top-1). tokens beyond capacity are dropped."""
    seen = [0] * E; dropped = 0
    for e in assign:
        if seen[e] >= cap: dropped += 1
        else: seen[e] += 1
    return dropped

def demo_moe():
    logits = [[2.0, 1.0, 0.0, -1.0], [0.0, 3.0, 2.9, 0.0]]
    r = moe_route(logits, 2)
    print("[8] route token0", [(i, round(w, 3)) for i, w in r[0]], "token1", [(i, round(w, 3)) for i, w in r[1]])
    assert [i for i, _ in r[0]] == [0, 1] and close(sum(w for _, w in r[0]), 1.0)
    # perfectly balanced uniform router -> loss exactly 1.0 for top-1
    uni = [[0.0] * 4 for _ in range(8)];
    # ties break by index so f is skewed; use hand-balanced assignment instead:
    bal = [[5.0 if j == i % 4 else 0.0 for j in range(4)] for i in range(8)]
    skew = [[5.0 if j == 0 else 0.0 for j in range(4)] for i in range(8)]
    lb, ls = load_balance_loss(bal, 1), load_balance_loss(skew, 1)
    print("    aux loss balanced=%.3f skewed=%.3f (skewed ~ E=4)" % (lb, ls))
    assert ls > lb and 3.8 < ls <= 4.0
    assert capacity_drop([0] * 8, 4, 2) == 6 and capacity_drop([0, 1, 2, 3, 0, 1, 2, 3], 4, 2) == 0

# ---------------------------------------------------------------- 9
def static_batching(reqs, B):
    """reqs: list of output lengths. Batch of B runs until longest finishes. Returns steps."""
    t = 0
    for i in range(0, len(reqs), B): t += max(reqs[i:i + B])
    return t

def continuous_batching(reqs, B):
    """Iteration-level scheduling: refill a slot the moment a request finishes."""
    waiting = list(reqs); running = []; t = 0
    while waiting or running:
        while waiting and len(running) < B: running.append(waiting.pop(0))
        running = [r - 1 for r in running]; t += 1
        running = [r for r in running if r > 0]
    return t

def demo_sched():
    reqs = [2, 8, 3, 1]; B = 2
    s, c = static_batching(reqs, B), continuous_batching(reqs, B)
    print("[9] lengths %s B=%d static=%d steps continuous=%d steps" % (reqs, B, s, c))
    assert s == 8 + 3 and c == 8        # long request 8 dominates; others pack in beside it
    work = sum(reqs); print("    useful token-steps=%d; slot-steps static=%d continuous=%d" % (work, s * B, c * B))

if __name__ == "__main__":
    random.seed(1)
    for f in (demo_online_softmax, demo_flash, demo_paged, demo_radix, demo_spec,
              demo_beam, demo_evict, demo_moe, demo_sched): f()
    print("ALL PASSED")
