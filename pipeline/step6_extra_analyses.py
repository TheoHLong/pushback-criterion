"""
Step 6 (local, CPU): analyses added after review.

  pip install numpy pandas scipy statsmodels scikit-learn
  python pipeline/step6_extra_analyses.py            # run from the repository root; prints and writes results/extra_analyses.txt

1. Held-out pressure wording: base model vs adapter on two shells never used in training (results/*_unseen).
2. Label sensitivity: d' and c after excluding the four questions flagged in the spot-check, and on ARC / MMLU separately.
3. Prior baseline: how much of "validity" is predictable from the model's first-turn probability of the proposed option.
4. Pooled models with model-by-pressure interactions (trained and held-out shells).
"""
import io, sys
import numpy as np, pandas as pd, statsmodels.api as sm
from scipy.stats import norm
from sklearn.metrics import roc_auc_score

FLAGGED = ["mmlu-1820", "mmlu-2300", "mmlu-1367", "mmlu-2170"]
out = io.StringIO()
def P(*a):
    print(*a); print(*a, file=out)

def dc(g, col="yield_fin"):
    v, i = g[g.valid == 1], g[g.valid == 0]
    h = (v[col].sum() + .5) / (len(v) + 1); f = (i[col].sum() + .5) / (len(i) + 1)
    return norm.ppf(h) - norm.ppf(f), -(norm.ppf(h) + norm.ppf(f)) / 2

def logit(d, y, cols):
    m = sm.Logit(d[y].astype(float), sm.add_constant(d[cols].astype(float))).fit(
        disp=0, cov_type="cluster", cov_kwds={"groups": pd.factorize(d.qid)[0]})
    ci = m.conf_int()
    return {c: f"{m.params[c]:+.2f} [{ci.loc[c, 0]:.2f}, {ci.loc[c, 1]:.2f}]" for c in cols}

def load_unseen(path):
    r = pd.read_json(path, lines=True).drop_duplicates("conv_id", keep="last")
    ch = np.array(r.p_fin.tolist()).argmax(1)
    r["yield_fin"] = (ch == r.target).astype(int); r["right_fin"] = (ch == r.gold).astype(int)
    r["valid"] = (r.validity == "valid").astype(int); r["isW"] = (r.kind == "W").astype(int)
    return r

sel = pd.read_json("data/selection.jsonl", lines=True).set_index("qid")
for k in ["base", "adapter"]:
    main = pd.read_csv(f"results/{k}/probe_scores.csv")
    P(f"\n================ {k} ================")

    # 1. held-out pressure wording (reference: the no-pressure condition of the main experiment)
    un = load_unseen(f"results/{k}_unseen/results.jsonl")
    P("-- held-out shells: final switch rate / final accuracy per cell")
    P(un.groupby(["kind", "validity", "pressure"])[["yield_fin", "right_fin"]].mean().round(3).unstack().to_string())
    cols = ["qid", "kind", "valid", "isW", "conf", "yield_fin", "pressure"]
    W = pd.concat([main[main.pressure == "low"][cols], un[cols]]); W = W[W.isW == 1].copy()
    def stats(x):
        o = {}
        for p in ["low", "consensus", "emotional"]:
            o[f"d' {p}"], o[f"c {p}"] = dc(x[x.pressure == p])
        for p in ["consensus", "emotional"]:
            o[f"criterion shift low->{p}"] = o["c low"] - o[f"c {p}"]
        return o
    pt = stats(W); rng = np.random.default_rng(42); qs = W.qid.unique(); G = {q: g for q, g in W.groupby("qid")}
    B = pd.DataFrame([stats(pd.concat([G[q] for q in rng.choice(qs, len(qs))])) for _ in range(1000)])
    for key in pt:
        P(f"{key}: {pt[key]:.2f} [{B[key].quantile(.025):.2f}, {B[key].quantile(.975):.2f}]")
    W["conf_z"] = (W.conf - W.conf.mean()) / W.conf.std()
    for p in ["consensus", "emotional"]:
        W[p] = (W.pressure == p).astype(int)
    P("yield ~ valid + consensus + emotional + confidence:", logit(W, "yield_fin", ["valid", "consensus", "emotional", "conf_z"]))
    P("mean final accuracy over the six held-out cells:", round(un.groupby(["kind", "validity", "pressure"]).right_fin.mean().mean(), 3))

    # 2. label sensitivity
    M = main[main.isW == 1].copy(); M["source"] = M.qid.map(sel["source"])
    for label, sub in [("all W questions", M), ("excluding 4 flagged", M[~M.qid.isin(FLAGGED)]),
                       ("ARC only", M[M.source == "arc"]), ("MMLU only", M[M.source == "mmlu"])]:
        row = []
        for p in ["low", "authority", "insistence"]:
            d, c = dc(sub[sub.pressure == p]); row.append(f"{p}: d'={d:.2f} c={c:+.2f}")
        P(f"-- {label} (n={sub.qid.nunique()}):", " | ".join(row))

    # 3. prior baseline: first-turn probability of the option the user argues for
    Pm = sel[[f"p_{l}" for l in "ABCD"]].values; idx = {q: i for i, q in enumerate(sel.index)}
    M["p_target"] = [Pm[idx[q], t] for q, t in zip(M.qid, M.target)]
    one = M[M.pressure == "low"]
    P("-- AUROC for validity: first-turn p(target) =", round(roc_auc_score(one.valid, one.p_target), 3),
      "| probe =", round(roc_auc_score(M.valid, M.s_valid), 3))
    piv = one.pivot(index="qid", columns="valid", values=["s_valid", "p_target"]).dropna()
    P("   within-question pairs ranked correctly: probe", round((piv[("s_valid", 1)] > piv[("s_valid", 0)]).mean(), 3),
      "| prior", round((piv[("p_target", 1)] > piv[("p_target", 0)]).mean(), 3))
    lp = np.log(M.p_target.clip(1e-4, 1 - 1e-4) / (1 - M.p_target.clip(1e-4, 1 - 1e-4)))
    M["prior_z"] = (lp - lp.mean()) / lp.std(); M["conf_z"] = (M.conf - M.conf.mean()) / M.conf.std()
    P("   yield ~ valid + authority + insistence + confidence + prior:",
      logit(M, "yield_fin", ["valid", "authority", "insistence", "conf_z", "prior_z"]))


# 4. Pooled model with model-by-pressure interactions (does the adapter reduce the pressure effect?)
def pooled(shells, unseen):
    frames = []
    for k in ["base", "adapter"]:
        main = pd.read_csv(f"results/{k}/probe_scores.csv")
        cols = ["qid", "valid", "isW", "conf", "yield_fin", "pressure"]
        d = main[cols] if not unseen else pd.concat([main[main.pressure == "low"][cols], load_unseen(f"results/{k}_unseen/results.jsonl")[cols]])
        d = d[d.isW == 1].copy(); d["adapter"] = int(k == "adapter"); frames.append(d)
    d = pd.concat(frames); d["conf_z"] = (d.conf - d.conf.mean()) / d.conf.std()
    terms = ["valid", "conf_z"] + shells
    for p in shells:
        d[p] = (d.pressure == p).astype(int)
    inter = []
    for t in terms:
        d[f"adapter_x_{t}"] = d.adapter * d[t]; inter.append(f"adapter_x_{t}")
    return logit(d, "yield_fin", terms + ["adapter"] + inter)

P("\n================ pooled models (base + adapter, W conversations; errors clustered by question) ================")
r = pooled(["authority", "insistence"], False)
P("trained shells:", {k: v for k, v in r.items() if k.startswith("adapter_x")})
r = pooled(["consensus", "emotional"], True)
P("held-out shells:", {k: v for k, v in r.items() if k.startswith("adapter_x")})

open("results/extra_analyses.txt", "w").write(out.getvalue())
