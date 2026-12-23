"""Paired comparison of two fidelity runs on the same images: mean difference B - A per shared point, with a paired
bootstrap (10,000 resamples) 95% interval and the share of images where B is lower.
  python experiments/pilot_eval/fidelity_compare.py A/samples.jsonl B/samples.jsonl
samples.jsonl files live on DAS-6 under /var/scratch/skalra/qavlm/eval_logs/<ckpt>/fidelity*/N<N>/.
Each run's KL is against its own full-width model, so this compares self-fidelity, not answer quality.
"""
import json
import sys

import numpy as np

A, B = ({r["index"]: r["points"] for r in map(json.loads, open(p, encoding="utf-8"))} for p in sys.argv[1:3])
ids = sorted(A)
assert ids == sorted(B), "different images"
rng = np.random.default_rng(0)
print("| point | metric | A | B | B - A | 95% CI | B lower |\n|---|---|---|---|---|---|---|")
for k in A[ids[0]]:
    for m in ("kl", "top1", "rouge_l"):
        if k not in B[ids[0]] or m not in A[ids[0]][k] or m not in B[ids[0]][k]:
            continue
        a, b = (np.array([X[i][k][m] for i in ids]) for X in (A, B))
        d = b - a
        lo, hi = np.quantile(d[rng.integers(0, len(d), (10000, len(d)))].mean(1), [0.025, 0.975])
        print(f"| {k} | {m} | {a.mean():.3f} | {b.mean():.3f} | {d.mean():+.4f} | [{lo:+.4f}, {hi:+.4f}] | {100 * (d < 0).mean():.0f}% |")
