#!/usr/bin/env python3
# RUN_ARGS: --demo
"""
Capstone rubric scorer.
Run:   python3 rubric_scorer.py            (interactive; stdlib only)
       python3 rubric_scorer.py --demo     (prints a sample scoring)
STATUS: untested in the authoring environment; simple arithmetic only.

Scores each criterion 0-4 (see README "Assessment rubrics" for descriptors),
applies weights, prints a weighted percentage and a level label.
"""
import sys

CRITERIA = [  # (name, weight)
    ("Correctness & tests (reference check, edge cases)", 25),
    ("Performance vs a stated baseline (roofline / % of cuBLAS)", 25),
    ("Profiling evidence (Nsight Compute / Systems screenshots or notes)", 20),
    ("Engineering quality (build, structure, comments, error checks)", 15),
    ("Write-up (hypothesis -> change -> measurement -> conclusion)", 15),
]
LEVELS = [(85, "Strong intermediate"), (70, "Solid intermediate"),
          (50, "Advanced beginner"), (0, "Keep iterating")]


def score(vals):
    total_w = sum(w for _, w in CRITERIA)
    pct = sum(v / 4 * w for v, (_, w) in zip(vals, CRITERIA)) / total_w * 100
    label = next(l for t, l in LEVELS if pct >= t)
    return pct, label


if __name__ == "__main__":
    if "--demo" in sys.argv:
        vals = [4, 2, 3, 3, 2]
    else:
        vals = []
        for name, w in CRITERIA:
            while True:
                try:
                    v = int(input(f"{name} (weight {w}) score 0-4: "))
                    if 0 <= v <= 4:
                        break
                except ValueError:
                    pass
            vals.append(v)
    pct, label = score(vals)
    for v, (n, w) in zip(vals, CRITERIA):
        print(f"  {v}/4  w={w:2d}  {n}")
    print(f"Weighted score: {pct:.1f}%  ->  {label}")
# --demo EXPECTED: (1*25 + .5*25 + .75*20 + .75*15 + .5*15)/100 = 71.25% -> Solid intermediate
