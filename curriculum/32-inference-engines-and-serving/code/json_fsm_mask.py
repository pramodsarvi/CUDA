#!/usr/bin/env python3
"""Toy structured output: a finite-state machine masks illegal tokens at each step.
Run:  python3 json_fsm_mask.py
Grammar: {"ok": true|false}  -- tiny, char-level 'tokens' to show the mechanism.
Real engines (outlines, xgrammar, llguidance) precompute token masks per FSM/PDA state.
"""
import math, random
VOCAB = list('{}":, ok truefals') + ["<eos>"]
# state -> {allowed token: next state}
FSM = {}
def chain(text, start, end):
    s = start
    for i, ch in enumerate(text):
        FSM.setdefault(s, {})[ch] = (end if i == len(text)-1 else f"{start}_{i}")
        s = f"{start}_{i}"
chain('{"ok":', "S0", "S1")
FSM["S1"] = {"t": "T1", "f": "F1"}
for nm, w in (("T", "rue"), ("F", "alse")):
    for i, ch in enumerate(w):
        FSM[f"{nm}{i+1}"] = {ch: (f"{nm}{i+2}" if i < len(w)-1 else "E")}
FSM["E"] = {"}": "DONE"}; FSM["DONE"] = {"<eos>": "DONE"}

def masked_sample(logits, state):
    allowed = FSM[state]
    # mask: -inf for illegal tokens (this is the whole trick; GPU version in mask_logits.cu)
    m = [l if v in allowed else -math.inf for v, l in zip(VOCAB, logits)]
    mx = max(m); ex = [math.exp(x - mx) for x in m]; z = sum(ex)
    tok = random.choices(VOCAB, weights=[e / z for e in ex])[0]
    return tok, allowed[tok]

if __name__ == "__main__":
    random.seed(1); out, st = "", "S0"
    while st != "DONE":
        logits = [random.gauss(0, 1) for _ in VOCAB]   # stand-in for model output
        tok, st = masked_sample(logits, st); out += "" if tok == "<eos>" else tok
    print("generated:", out)
    assert out in ('{"ok":true}', '{"ok":false}'); print("always valid by construction")
