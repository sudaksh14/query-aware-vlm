"""Teacher gate of the 1.7B elastic stage: prints the checkpoint name to distil from, reasons on stderr.

Candidates, both at (576 tokens, full width), short-answer average (as experiments/pilot_eval/analyze_pilot.py):
  q17-sft-dense576  the planned frozen reference (frozen CLIP)
  q17-sft-m3        the elastic run's own starting point (trained CLIP). At 0.6B this kind of model beat the dense
                    reference by 1.6 points, so distilling from the dense model would pull the student down.
Rule, fixed before the scores exist (2026-12-23): take q17-sft-m3 if its average is at least the dense one, else dense.
Exit 1 (no training) if a score is missing or q17-sft-m3 misses G1 at 576 / 144 / 36 (within 1 / 2 / 5 points of dense).
"""
import glob
import json
import sys

EV = sys.argv[1] if len(sys.argv) > 1 else "/var/scratch/skalra/qavlm/eval_logs"


def avg(ck, n):
    fs = sorted(glob.glob(f"{EV}/{ck}/N{n}_wp1.0_wd1.0_bs1/*/results.json"))
    if not fs:
        sys.exit(f"no results for {ck} N={n}")
    r = json.load(open(fs[-1]))["results"]
    return (100 * (r["gqa"]["exact_match,none"] + r["pope"]["pope_f1_score,none"] + r["scienceqa_img"]["exact_match,none"]
                   + r["textvqa_val"]["exact_match,none"]) + r["mme"]["mme_percetion_score,none"] / 20) / 5


dense = avg("q17-sft-dense576", 576)
m3 = {n: avg("q17-sft-m3", n) for n in (576, 144, 36)}
print(f"dense576 {dense:.2f}; m3 " + ", ".join(f"N{n} {v:.2f} ({v - dense:+.2f})" for n, v in m3.items()), file=sys.stderr)
bad = [n for n, lim in ((576, 1), (144, 2), (36, 5)) if m3[n] < dense - lim]
if bad:
    sys.exit(f"G1 fails at N = {bad}: fix the token axis before the elastic stage")
print("q17-sft-m3" if m3[576] >= dense else "q17-sft-dense576")
