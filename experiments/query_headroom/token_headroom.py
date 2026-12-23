"""Is there anything for a query-aware controller to gain on the visual-token axis? (roadmap gate G0 / RQ1, RQ2)

Reads the per-question lmms-eval files of one token-elastic model at several N (decode width 1) and compares, at EQUAL
MEAN visual tokens, against the best mix of fixed points (random mixing of two fixed N, the upper hull):
  oracle  per question the cheapest N with the best score. Upper bound; inflated by lucky guesses (yes/no, A/B/C).
  stable  the roadmap's strict oracle: cheapest N from which no larger N scores below the largest one; credited with
          the largest N's score only, so an answer that is right at 36 and wrong at 576 earns nothing.
  cross   the same choice made from ANOTHER model's scores (--other). Luck of this model cannot help, so a gain means
          that the need for tokens belongs to the query. Still uses ground truth, so not deployable.
  bench   N from the benchmark name only (out-of-fold mean score per benchmark).
  text    N from the question text only: TF-IDF + ridge predicts the score at each N, 5 folds split by image.
bench and text are swept over the price of a token; the point closest to --target mean tokens is reported.
95% intervals: bootstrap over images.
  python token_headroom.py --run EVAL_LOGS/q17-sft-m3 --other EVAL_LOGS/q06-sft-m3full --out out.json
"""
import argparse, glob, json, os
import numpy as np

TASKS = ["gqa", "textvqa_val", "pope", "scienceqa_img", "mme"]
SUBDIR = {"chartqa": "docs", "docvqa_val": "docs"}  # evaluated as their own group (GROUP=docs of eval_sweep_das6.sh)


def score(task, r):
    if task == "pope":
        return float(r["pope_accuracy"]["score"])
    if task == "mme":
        return float(next(r[k] for k in ("mme_percetion_score", "mme_cognition_score") if k in r)["score"])
    return float(r[{"chartqa": "relaxed_overall", "docvqa_val": "anls"}.get(task, "exact_match")])


def image(task, d, i):
    k = {"gqa": "imageId", "textvqa_val": "image_id", "pope": "image_source", "mme": "question_id",
         "docvqa_val": "docId"}.get(task)
    return f"{task}/{d[k] if k else i}"  # ScienceQA and ChartQA have no image id: one image per question


def load(run, levels):
    """{task: (S [questions x levels], questions, images)}"""
    out = {}
    for t in TASKS:
        cols, meta = [], None
        for n in levels:
            fs = glob.glob(os.path.join(run, SUBDIR.get(t, ""), f"N{n}_wp1.0_wd1.0_bs1", "*", f"{t}.json"))
            assert len(fs) == 1, (run, n, t, fs)
            logs = sorted(json.load(open(fs[0], encoding="utf-8"))["logs"], key=lambda r: r["doc_id"])
            m = [(r["doc_id"], r["doc"]["question"], image(t, r["doc"], r["doc_id"])) for r in logs]
            assert meta is None or m == meta, (run, n, t, "documents differ between token levels")
            meta = m
            cols.append([score(t, r) for r in logs])
        out[t] = (np.array(cols).T, [m[1] for m in meta], np.array([m[2] for m in meta]))
    return out


def hull(cost, acc, c):
    """Best accuracy at mean cost c by mixing fixed points (never forced to spend the whole budget)."""
    best = max((a for k, a in zip(cost, acc) if k <= c + 1e-9), default=-1.0)
    for i in range(len(cost)):
        for j in range(len(cost)):
            if cost[i] < c < cost[j]:
                w = (c - cost[i]) / (cost[j] - cost[i])
                best = max(best, (1 - w) * acc[i] + w * acc[j])
    return best


def evaluate(S, pick, w, L, got=None):
    """weighted accuracy, mean tokens, gain over fixed mixing at the same mean tokens (all in points)"""
    got = S[np.arange(len(S)), pick] if got is None else got
    acc = 100 * (w * got).sum() / w.sum()
    c = (w * L[pick]).sum() / w.sum()
    return acc, c, acc - hull(L, [100 * (w * S[:, k]).sum() / w.sum() for k in range(len(L))], c)


def with_ci(S, pick, w, L, img, B=500, got=None):
    r = evaluate(S, pick, w, L, got)
    _, inv = np.unique(img, return_inverse=True)
    rng, g = np.random.default_rng(0), []
    for _ in range(B):
        m = np.bincount(rng.integers(0, inv.max() + 1, inv.max() + 1), minlength=inv.max() + 1)[inv]
        g.append(evaluate(S, pick, w * m, L, got)[2])
    return dict(acc=round(r[0], 2), tokens=round(r[1], 1), gain=round(r[2], 2),
                ci=[round(x, 2) for x in np.percentile(g, [2.5, 97.5])],
                share={str(int(n)): round(float((w * (pick == k)).sum() / w.sum()), 3) for k, n in enumerate(L)})


def cheapest_best(S):
    """levels are sorted by cost, argmax returns the first (cheapest) maximum"""
    return S.argmax(1)


def stable(S):
    ok = np.minimum.accumulate((S >= S[:, -1:])[:, ::-1], axis=1)[:, ::-1]  # this N and all larger ones suffice
    return np.where(S[:, -1] > 0, ok.argmax(1), 0)                          # largest N fails: nothing to buy, cheapest


def priced(P, L, w, target):
    """sweep the token price, return the choice whose mean cost is closest to target"""
    best = None
    for lam in np.concatenate([[0], np.logspace(-5, 0, 200)]):
        pick = (P - lam * L / L.max()).argmax(1)
        d = abs((w * L[pick]).sum() / w.sum() - target)
        if best is None or d < best[0]:
            best = (d, pick)
    return best[1]


def predict(Q, bench, S, w, img, kind):
    from sklearn.linear_model import Ridge
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    P = np.zeros_like(S)
    for tr, te in GroupKFold(5).split(Q, groups=img):
        for b in np.unique(bench):  # out-of-fold mean per benchmark
            P[te[bench[te] == b]] = S[tr[bench[tr] == b]].mean(0)
        if kind == "text":  # question text on top of the benchmark mean
            mean = np.array([S[tr[bench[tr] == b]].mean(0) for b in bench])
            m = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=5, sublinear_tf=True), Ridge(alpha=10.0))
            m.fit([Q[i] for i in tr], (S - mean)[tr], ridge__sample_weight=w[tr] / w[tr].mean())
            P[te] += m.predict([Q[i] for i in te])
    return P


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True); ap.add_argument("--other"); ap.add_argument("--out", required=True)
    ap.add_argument("--levels", default="36,144,576"); ap.add_argument("--target", type=float, default=144)
    ap.add_argument("--tasks", default=",".join(TASKS))
    a = ap.parse_args()
    TASKS[:] = a.tasks.split(",")
    levels = sorted(int(x) for x in a.levels.split(",")); L = np.array(levels, float)
    D = load(a.run, levels)
    O = load(a.other, levels) if a.other else None
    if O:
        for t in TASKS:
            assert D[t][1] == O[t][1], t
    S = np.concatenate([D[t][0] for t in TASKS]); Q = sum((D[t][1] for t in TASKS), [])
    img = np.concatenate([D[t][2] for t in TASKS]); bench = np.concatenate([[t] * len(D[t][1]) for t in TASKS])
    w = np.concatenate([np.full(len(D[t][1]), 1 / len(D[t][1])) for t in TASKS])  # every benchmark counts equally
    picks = {"oracle": cheapest_best(S), "stable": stable(S)}
    if O:
        picks["cross"] = cheapest_best(np.concatenate([O[t][0] for t in TASKS]))
    for kind in ("bench", "text"):
        picks[kind] = priced(predict(Q, bench, S, w, img, kind), L, w, a.target)
    res = dict(run=a.run, other=a.other, levels=levels, tables={})
    for name in ["all"] + TASKS:
        m = np.ones(len(S), bool) if name == "all" else bench == name
        s, ww = S[m], w[m]
        t = dict(n=int(m.sum()), images=len(np.unique(img[m])),
                 fixed={str(n): round(100 * float((ww * s[:, k]).sum() / ww.sum()), 2) for k, n in enumerate(levels)},
                 same_score_all_N=round(float((ww * (s.max(1) == s.min(1))).sum() / ww.sum()), 3),
                 more_tokens_hurt=round(float((ww * (s[:, 0] > s[:, -1])).sum() / ww.sum()), 3),
                 more_tokens_help=round(float((ww * (s[:, 0] < s[:, -1])).sum() / ww.sum()), 3))
        for k, p in picks.items():
            t[k] = with_ci(s, p[m], ww, L, img[m], got=s[:, -1] if k == "stable" else None)
        res["tables"][name] = t
        print(f"\n== {name}: {t['n']} questions, {t['images']} images; fixed {t['fixed']}; same at all N "
              f"{t['same_score_all_N']:.1%}; 576 better than 36 {t['more_tokens_help']:.1%}, worse {t['more_tokens_hurt']:.1%}")
        for k in picks:
            r = t[k]
            print(f"   {k:7s} acc {r['acc']:6.2f} at {r['tokens']:5.0f} tokens, gain over fixed {r['gain']:+.2f} {r['ci']}  {r['share']}")
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
