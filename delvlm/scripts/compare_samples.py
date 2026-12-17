"""Compare per-document answers of two lmms-eval runs: python compare_samples.py RUN_DIR_A RUN_DIR_B
(each the eval_das6.sh TAG directory). Prints per-task disagreement counts and the first differing answers."""
import glob, json, os, sys


def load(d):
    out = {}
    for f in glob.glob(f"{d}/*/*.json"):
        if os.path.basename(f) != "results.json":
            out[os.path.basename(f)[:-5]] = {x["doc_id"]: x["filtered_resps"] for x in json.load(open(f))["logs"]}
    return out


a, b = load(sys.argv[1]), load(sys.argv[2])
bad = tot = 0
for t in sorted(a):
    diff = [k for k in a[t] if a[t][k] != b.get(t, {}).get(k)]
    bad += len(diff); tot += len(a[t])
    print(f"{t}: {len(diff)}/{len(a[t])} differ")
    for k in diff[:2]:
        print("   ", k, str(a[t][k])[:100], "|", str(b[t].get(k))[:100])
print(f"TOTAL {bad}/{tot} differ")
