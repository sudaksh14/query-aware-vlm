"""Paired comparison per image: full-width prefill (1/w) vs narrow in both phases (w/w), same decode width w.
Paired bootstrap (10,000 resamples) 95% interval of the mean difference; share of images where full prefill is better.
  python experiments/pilot_eval/fidelity_paired.py results/pilot_eval/<ckpt>/fidelity/N<N>/samples.jsonl ...
"""
import json, random, sys

for path in sys.argv[1:]:
    recs = [json.loads(l) for l in open(path, encoding="utf-8")]
    print(f"\n{path}  ({len(recs)} images)")
    print("| w_d | metric | full prefill | narrow both | diff (full - narrow) | 95% CI | full better |")
    print("|---|---|---|---|---|---|---|")
    rng = random.Random(0)
    for w in ("0.75", "0.5", "0.25"):
        a_k, u_k = f"1/{w}", f"{w}/{w}"
        for m, better_low in (("kl", True), ("top1", False), ("rouge_l", False)):
            d = [r["points"][a_k][m] - r["points"][u_k][m] for r in recs]
            n = len(d)
            boots = sorted(sum(d[rng.randrange(n)] for _ in range(n)) / n for _ in range(10000))
            lo, hi = boots[250], boots[9749]
            fb = sum((x < 0) if better_low else (x > 0) for x in d) / n
            ma = sum(r["points"][a_k][m] for r in recs) / n
            mu = sum(r["points"][u_k][m] for r in recs) / n
            print(f"| {w} | {m} | {ma:.3f} | {mu:.3f} | {sum(d)/n:+.3f} | [{lo:+.3f}, {hi:+.3f}] | {100*fb:.0f}% |")
