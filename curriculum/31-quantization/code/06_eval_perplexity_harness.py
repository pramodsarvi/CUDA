#!/usr/bin/env python3
"""
06_eval_perplexity_harness.py -- accuracy-evaluation harness for quantized models.

Run:   python3 06_eval_perplexity_harness.py                 (self-test on a toy bigram LM, numpy only)
       python3 06_eval_perplexity_harness.py --hf MODEL_ID   (optional; needs torch + transformers
                                                              and a downloaded model; see notes)
UNTESTED in the authoring environment.

Teaches:
  * perplexity = exp(mean negative log-likelihood per token)
  * comparing baseline vs quantized on the SAME tokens
  * KL divergence between baseline and quantized next-token distributions
    (more sensitive than perplexity alone)
  * top-1 agreement ("flip rate")
The toy section needs no model; the HF section uses standard transformers calls
(AutoModelForCausalLM.from_pretrained, AutoTokenizer.from_pretrained); check the
docs for your installed version. Fake-quantization of Linear weights is done
in-place with round-to-nearest per-output-channel -- a simulation, not a speed test.
"""
import argparse
import numpy as np


def log_softmax(x):
    x = x - x.max(-1, keepdims=True)
    return x - np.log(np.exp(x).sum(-1, keepdims=True))


def metrics(logits_ref, logits_q, targets):
    lp_ref, lp_q = log_softmax(logits_ref), log_softmax(logits_q)
    idx = np.arange(len(targets))
    ppl_ref = float(np.exp(-lp_ref[idx, targets].mean()))
    ppl_q = float(np.exp(-lp_q[idx, targets].mean()))
    kl = float((np.exp(lp_ref) * (lp_ref - lp_q)).sum(-1).mean())
    flip = float((lp_ref.argmax(-1) != lp_q.argmax(-1)).mean())
    return ppl_ref, ppl_q, kl, flip


def toy():
    rng = np.random.default_rng(0)
    V, N = 500, 5000
    table = rng.standard_normal((V, V)).astype(np.float32) * 2       # bigram "model"
    toks = rng.integers(0, V, N + 1)
    # sample targets from the model so perplexity is meaningful
    probs = np.exp(log_softmax(table[toks[:-1]]))
    targets = np.array([rng.choice(V, p=p / p.sum()) for p in probs[:1000]])
    ref = table[toks[:1000]]
    for bits in (8, 6, 4, 3):
        qmax = 2 ** (bits - 1) - 1
        s = np.abs(table).max(axis=1, keepdims=True) / qmax
        tq = np.clip(np.rint(table / s), -qmax, qmax) * s
        r = metrics(ref, tq[toks[:1000]], targets)
        print(f"{bits}-bit table: ppl {r[0]:.2f} -> {r[1]:.2f}   KL {r[2]:.5f}   top1-flip {r[3]:.3%}")


def hf(model_id):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_id)
    text = ("The quick brown fox jumps over the lazy dog. " * 200)  # replace with real eval text (e.g. a held-out corpus)
    ids = tok(text, return_tensors="pt").input_ids[:, :1024]

    def logits_of(model):
        with torch.no_grad():
            return model(ids).logits[0, :-1].float().cpu().numpy()

    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float16)
    ref = logits_of(model)
    tgt = ids[0, 1:].numpy()
    for name, p in model.named_parameters():       # fake-quant 4-bit per-channel RTN
        if p.ndim == 2 and "embed" not in name and "lm_head" not in name:
            w = p.data.float()
            s = w.abs().amax(1, keepdim=True) / 7 + 1e-8
            p.data = ((w / s).round().clamp(-8, 7) * s).to(p.dtype)
    q = logits_of(model)
    print(metrics(ref, q, tgt))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf", default=None)
    a = ap.parse_args()
    hf(a.hf) if a.hf else toy()
