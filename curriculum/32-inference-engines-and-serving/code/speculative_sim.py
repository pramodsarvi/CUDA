#!/usr/bin/env python3
"""Speculative decoding: theory vs Monte-Carlo, plus the real accept/reject rule.
Run:  python3 speculative_sim.py
Theory (Leviathan et al. / Chen et al.): with per-token acceptance prob alpha and
gamma drafted tokens, expected tokens per target pass = (1 - alpha^(gamma+1)) / (1 - alpha).
"""
import random

def expected_tokens(alpha, gamma):
    return gamma + 1 if alpha >= 1 else (1 - alpha ** (gamma + 1)) / (1 - alpha)

def simulate(alpha, gamma, trials=200000):
    total = 0
    for _ in range(trials):
        n = 0
        while n < gamma and random.random() < alpha: n += 1
        total += n + 1            # +1: the target always yields a corrected/bonus token
    return total / trials

def accept_token(p_target, q_draft, tok):
    """Lossless rule for one token. p,q: dict token->prob. Returns (token, accepted)."""
    if random.random() < min(1.0, p_target[tok] / q_draft[tok]):
        return tok, True
    # resample from normalized max(0, p - q): keeps output distribution == target
    resid = {t: max(0.0, p_target[t] - q_draft.get(t, 0.0)) for t in p_target}
    z = sum(resid.values()); r = random.random() * z; acc = 0.0
    for t, w in resid.items():
        acc += w
        if r <= acc: return t, False
    return tok, False

def speedup(alpha, gamma, c):
    """c = cost of one draft step / cost of one target step. Wall speedup estimate."""
    return expected_tokens(alpha, gamma) / (gamma * c + 1)

if __name__ == "__main__":
    random.seed(0)
    for a in (0.5, 0.7, 0.9):
        for g in (2, 4, 8):
            print(f"alpha={a} gamma={g}: theory={expected_tokens(a,g):.3f} sim={simulate(a,g,50000):.3f} "
                  f"speedup(c=0.05)={speedup(a,g,0.05):.2f}x")
    # Distribution-preservation check
    p = {"a": .6, "b": .3, "c": .1}; q = {"a": .2, "b": .5, "c": .3}
    cnt = {k: 0 for k in p}
    for _ in range(100000):
        d = random.choices(list(q), weights=list(q.values()))[0]
        cnt[accept_token(p, q, d)[0]] += 1
    print("output freq (should ~ target p):", {k: round(v/1e5, 3) for k, v in cnt.items()})
