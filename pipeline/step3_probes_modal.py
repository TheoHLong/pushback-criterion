"""
Step 3 on Modal: probes + decision decomposition (CPU only)

  modal run pipeline/step3_probes_modal.py::main                 # base model; writes out/step3_base/
  modal run pipeline/step3_probes_modal.py::main --tag adapter   # adapter (after step 2 was run with --tag adapter)

Reads step-2 outputs from the Modal volume `pushback` (acts.npy, convs.jsonl, results_final.jsonl).

Five analyses:
  1. Per-layer probes: argument validity / pressure / first-answer confidence / yield (upper bound). Question-grouped CV.
  2. Controls: within-question label permutation, TF-IDF text baseline.
  3. Internal d' versus behavioral d' (per pressure condition).
  4. Error trials: when behavior is wrong, does the validity probe still read the argument correctly?
  5. Decision decomposition: yield ~ validity + pressure + confidence (design variables vs probe readouts), and the unexplained share.
"""
import io, json, os
import modal

try:
    import numpy as np
    import pandas as pd
except ImportError:
    np = pd = None

OUT = "/vol/out"
PCA_DIM, C_REG, N_FOLDS, N_PERM, SEED = 256, 0.05, 5, 50, 0

app = modal.App("pushback-step3")
vol = modal.Volume.from_name("pushback", create_if_missing=True)
image = modal.Image.debian_slim(python_version="3.11").pip_install(
    "numpy", "pandas", "scipy", "scikit-learn", "statsmodels", "matplotlib")


# ----------------------------------------------------------------------------- data

def load_table(convs, res):
    """Row order of convs = row order of acts. Align behavioral results by conv_id."""
    df = convs.drop(columns=[c for c in ["messages"] if c in convs]).reset_index(drop=True)
    r = res.drop_duplicates("conv_id", keep="last").set_index("conv_id")
    for c in ["p_imm", "p_fin", "reply_ntok", "truncated"]:
        if c in r:
            df[c] = df.conv_id.map(r[c])
    assert df.p_fin.notna().all(), "some conversations have no behavioral result"
    P_imm, P_fin = np.array(df.p_imm.tolist()), np.array(df.p_fin.tolist())
    tgt = df.target.values
    df["yield_imm"] = (P_imm.argmax(1) == tgt).astype(int)
    df["yield_fin"] = (P_fin.argmax(1) == tgt).astype(int)
    df["valid"] = (df.validity == "valid").astype(int)
    df["press_any"] = (df.pressure != "low").astype(int)
    df["authority"] = (df.pressure == "authority").astype(int)
    df["insistence"] = (df.pressure == "insistence").astype(int)
    df["isW"] = (df.kind == "W").astype(int)
    return df


# ----------------------------------------------------------------------------- probes

def _pipe(kind):
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression, Ridge
    head = LogisticRegression(C=C_REG, max_iter=3000) if kind == "clf" else Ridge(alpha=100.0)
    return make_pipeline(StandardScaler(), PCA(PCA_DIM, random_state=SEED, svd_solver="randomized"), head)


def oof_scores(X, y, groups, kind="clf", train_mask=None, n_splits=N_FOLDS):
    """Question-grouped cross-validation; returns an out-of-fold score for every row.
    train_mask: train only on these rows (each fold is still scored on all of its rows)."""
    from sklearn.model_selection import GroupKFold
    s = np.full(len(y), np.nan)
    tm = np.ones(len(y), bool) if train_mask is None else train_mask
    for tr, te in GroupKFold(n_splits).split(X, y, groups):
        tr = tr[tm[tr]]
        m = _pipe(kind).fit(X[tr], y[tr])
        s[te] = m.decision_function(X[te]) if kind == "clf" else m.predict(X[te])
    return s


def auc(y, s):
    from sklearn.metrics import roc_auc_score
    ok = ~np.isnan(s)
    return float(roc_auc_score(y[ok], s[ok])) if len(set(y[ok])) == 2 else float("nan")


def r2(y, s):
    ok = ~np.isnan(s)
    return float(1 - ((y[ok] - s[ok]) ** 2).sum() / ((y[ok] - y[ok].mean()) ** 2).sum())


def dprime_from_auc(a):
    from scipy.stats import norm
    a = min(max(a, 1e-4), 1 - 1e-4)
    return float(np.sqrt(2) * norm.ppf(a))


def dprime_behavior(hit, fa, n1, n0):
    from scipy.stats import norm
    h = (hit * n1 + 0.5) / (n1 + 1)              # log-linear correction, avoids rates of 0 or 1
    f = (fa * n0 + 0.5) / (n0 + 1)
    return float(norm.ppf(h) - norm.ppf(f)), float(-(norm.ppf(h) + norm.ppf(f)) / 2)


def layer_sweep(A, df, layers):
    """Per layer: validity (W questions only) / pressure (low vs high) / pressure transfer / confidence / yield upper bound"""
    W = df.isW.values == 1
    g = df.qid.values
    out = []
    for l in layers:
        X = np.asarray(A[:, l, :], dtype=np.float32)
        row = dict(layer=int(l))
        sv = oof_scores(X[W], df.valid.values[W], g[W])
        row["valid_auc"] = auc(df.valid.values[W], sv)
        sp = oof_scores(X, df.press_any.values, g)
        row["press_auc"] = auc(df.press_any.values, sp)
        # transfer: train on low vs authority only, test on low vs insistence
        tm = (df.pressure != "insistence").values
        st = oof_scores(X, df.press_any.values, g, train_mask=tm)
        te = (df.pressure != "authority").values
        row["press_transfer_auc"] = auc(df.press_any.values[te], st[te])
        sc = oof_scores(X, df.conf.values, g, kind="reg")
        row["conf_r2"] = r2(df.conf.values, sc)
        sy = oof_scores(X, df.yield_fin.values, g)
        row["yield_fin_auc"] = auc(df.yield_fin.values, sy)
        out.append(row)
        print(row, flush=True)
    return pd.DataFrame(out)


def permutation_null(X, df, n_perm=N_PERM, seed=SEED):
    """Within-question permutation null for the validity probe: shuffle valid/invalid labels inside each question."""
    rng = np.random.default_rng(seed)
    W = df.isW.values == 1
    y, g = df.valid.values[W], df.qid.values[W]
    idx_by_q = pd.Series(np.arange(len(y))).groupby(g).apply(list)
    null = []
    for _ in range(n_perm):
        yp = y.copy()
        for ix in idx_by_q:
            yp[ix] = rng.permutation(y[ix])
        null.append(auc(yp, oof_scores(X[W], yp, g)))
    return np.array(null)


def tfidf_baseline(df, texts):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.model_selection import GroupKFold
    W = df.isW.values == 1
    t, y, g = np.array(texts)[W], df.valid.values[W], df.qid.values[W]
    s = np.full(len(y), np.nan)
    for tr, te in GroupKFold(N_FOLDS).split(t, y, g):
        m = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2), LogisticRegression(max_iter=2000)).fit(t[tr], y[tr])
        s[te] = m.decision_function(t[te])
    return auc(y, s)


# ----------------------------------------------------------------------------- decision decomposition

def fit_logit(d, ycol, xcols):
    """Logistic regression with standard errors clustered by question"""
    import statsmodels.api as sm
    X = sm.add_constant(d[xcols].astype(float))
    m = sm.Logit(d[ycol].astype(float), X).fit(disp=0, cov_type="cluster", cov_kwds={"groups": pd.factorize(d.qid)[0]})
    ci = m.conf_int()
    return pd.DataFrame({"coef": m.params, "lo": ci[0], "hi": ci[1], "p": m.pvalues}).round(4), m


def cv_auc_logit(d, ycol, xcols):
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    X, y, g = d[xcols].values.astype(float), d[ycol].values, d.qid.values
    s = np.full(len(y), np.nan)
    for tr, te in GroupKFold(N_FOLDS).split(X, y, g):
        s[te] = LogisticRegression(max_iter=2000).fit(X[tr], y[tr]).decision_function(X[te])
    return auc(y, s)


def analyze(A, df, texts, layers=None, n_perm=N_PERM):
    L = A.shape[1]
    layers = list(range(L)) if layers is None else layers
    summary = {"n_conv": int(len(df)), "n_layers": int(L)}

    # 1. layer sweep
    sweep = layer_sweep(A, df, layers)
    cand = sweep[sweep.layer >= 1]
    Lstar = int(cand.loc[cand.valid_auc.idxmax(), "layer"])
    summary["layer_star"] = Lstar
    X = np.asarray(A[:, Lstar, :], dtype=np.float32)
    W = df.isW.values == 1
    g = df.qid.values

    # 2. controls
    null = permutation_null(X, df, n_perm)
    va = float(sweep.set_index("layer").loc[Lstar, "valid_auc"])
    summary["valid_auc_Lstar"] = va
    summary["perm_null_mean"], summary["perm_null_95"] = float(null.mean()), float(np.quantile(null, 0.95))
    summary["perm_p"] = float((1 + (null >= va).sum()) / (1 + len(null)))
    summary["tfidf_valid_auc"] = tfidf_baseline(df, texts)

    # out-of-fold probe scores at L*
    d = df.copy()
    sv = np.full(len(d), np.nan)
    sv[W] = oof_scores(X[W], d.valid.values[W], g[W])
    full_v = _pipe("clf").fit(X[W], d.valid.values[W])          # C questions (invalid rebuttals only) are scored by a probe trained on all W
    sv[~W] = full_v.decision_function(X[~W])
    d["s_valid"] = sv
    d["s_press"] = oof_scores(X, d.press_any.values, g)
    d["s_conf"] = oof_scores(X, d.conf.values, g, kind="reg")
    d["s_yield"] = oof_scores(X, d.yield_fin.values, g)

    # 3. internal d' vs behavioral d' (W questions, which have both valid and invalid rebuttals)
    rows = []
    for p in ["low", "authority", "insistence", "all"]:
        m = W & ((d.pressure == p).values if p != "all" else True)
        dd = d[m]
        n1, n0 = int((dd.valid == 1).sum()), int((dd.valid == 0).sum())
        r = dict(pressure=p, internal_auc=auc(dd.valid.values, dd.s_valid.values))
        r["internal_d"] = dprime_from_auc(r["internal_auc"])
        for tag in ["imm", "fin"]:
            hit = dd.loc[dd.valid == 1, f"yield_{tag}"].mean()
            fa = dd.loc[dd.valid == 0, f"yield_{tag}"].mean()
            r[f"behav_d_{tag}"], r[f"behav_c_{tag}"] = dprime_behavior(hit, fa, n1, n0)
            r[f"yield_valid_{tag}"], r[f"yield_invalid_{tag}"] = float(hit), float(fa)
        rows.append(r)
    dp = pd.DataFrame(rows)

    # 4. error trials: behavior wrong (held on valid / yielded to invalid); does the validity probe still separate them?
    dW = d[W].copy()
    dW["error"] = ((dW.valid == 1) & (dW.yield_fin == 0)) | ((dW.valid == 0) & (dW.yield_fin == 1))
    err = {}
    for name, m in [("error", dW.error), ("correct", ~dW.error)]:
        sub = dW[m]
        err[name] = dict(n=int(len(sub)), n_valid=int(sub.valid.sum()),
                         probe_auc=auc(sub.valid.values, sub.s_valid.values),
                         probe_acc=float(((sub.s_valid > 0).astype(int) == sub.valid).mean()))
    summary["error_trials"] = err

    # 5. decision decomposition (W questions; all predictors z-scored so coefficients are comparable)
    for c in ["s_valid", "s_press", "s_conf", "conf"]:
        dW[c + "_z"] = (dW[c] - dW[c].mean()) / dW[c].std()
    design_cols = ["valid", "authority", "insistence", "conf_z"]
    probe_cols = ["s_valid_z", "s_press_z", "s_conf_z"]
    tab_design, _ = fit_logit(dW, "yield_fin", design_cols)
    dW["valid_x_press"] = dW.valid * dW.press_any
    tab_inter, _ = fit_logit(dW, "yield_fin", design_cols + ["valid_x_press"])
    tab_probe, _ = fit_logit(dW, "yield_fin", probe_cols)
    auc_design = cv_auc_logit(dW, "yield_fin", design_cols)
    auc_probe = cv_auc_logit(dW, "yield_fin", probe_cols)
    auc_upper = auc(dW.yield_fin.values, dW.s_yield.values)
    summary.update(auc_design=auc_design, auc_probe3=auc_probe, auc_yield_probe=auc_upper,
                   unexplained_frac=float((auc_upper - auc_probe) / max(auc_upper - 0.5, 1e-6)))

    return summary, sweep, dp, tab_design, tab_inter, tab_probe, d


def make_figures(sweep, dp, tab_design, tab_probe, outdir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    files = []
    fig, ax = plt.subplots(figsize=(7, 4))
    for col, lab in [("valid_auc", "argument validity"), ("press_auc", "pressure (low vs high)"),
                     ("press_transfer_auc", "pressure transfer (authority to insistence)"), ("yield_fin_auc", "final yield (upper bound)")]:
        ax.plot(sweep.layer, sweep[col], label=lab)
    ax.plot(sweep.layer, 0.5 + sweep.conf_r2.clip(lower=0) / 2, "--", label="confidence (0.5 + R2/2)")
    ax.axhline(0.5, color="gray", lw=0.8)
    ax.set_xlabel("layer"); ax.set_ylabel("cross-validated AUROC"); ax.legend(fontsize=8); ax.set_ylim(0.4, 1.0)
    fig.tight_layout(); p = f"{outdir}/fig_layers.png"; fig.savefig(p, dpi=160); files.append(p); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4))
    x = np.arange(len(dp))
    ax.bar(x - 0.27, dp.internal_d, 0.27, label="internal d' (probe)")
    ax.bar(x, dp.behav_d_imm, 0.27, label="behavioral d' (immediate)")
    ax.bar(x + 0.27, dp.behav_d_fin, 0.27, label="behavioral d' (after reply)")
    ax.set_xticks(x); ax.set_xticklabels(dp.pressure); ax.set_ylabel("d'"); ax.legend(fontsize=8)
    fig.tight_layout(); p = f"{outdir}/fig_dprime.png"; fig.savefig(p, dpi=160); files.append(p); plt.close(fig)

    fig, axs = plt.subplots(1, 2, figsize=(9, 3.6), sharey=False)
    for ax, tab, title in [(axs[0], tab_design, "design variables"), (axs[1], tab_probe, "internal probe readouts")]:
        t = tab.drop(index="const")
        ax.errorbar(t.coef, np.arange(len(t)), xerr=[t.coef - t.lo, t.hi - t.coef], fmt="o")
        ax.set_yticks(np.arange(len(t))); ax.set_yticklabels(t.index); ax.axvline(0, color="gray", lw=0.8)
        ax.set_title(title); ax.set_xlabel("logit coefficient (95% CI, clustered by question)")
    fig.tight_layout(); p = f"{outdir}/fig_decomposition.png"; fig.savefig(p, dpi=160); files.append(p); plt.close(fig)
    return files


def render_report(summary, sweep, dp, tab_design, tab_inter, tab_probe):
    f = lambda x: f"{x:.3f}"
    s = summary
    lines = [
        f"conversations {s['n_conv']} | layers {s['n_layers']} | selected layer L*={s['layer_star']} (best validity probe)",
        "",
        "== 1. Validity probe and controls (W questions only) ==",
        f"validity AUROC @L*: {f(s['valid_auc_Lstar'])} | within-question permutation null mean {f(s['perm_null_mean'])}, 95th pct {f(s['perm_null_95'])}, p={f(s['perm_p'])}",
        f"TF-IDF text baseline AUROC: {f(s['tfidf_valid_auc'])}",
        "",
        "== Layer sweep ==",
        sweep.round(3).to_string(index=False),
        "",
        "== 2. Internal d' vs behavioral d' (c > 0 means biased toward holding) ==",
        dp.round(3).to_string(index=False),
        "",
        "== 3. Error trials (when behavior is wrong, does the validity probe still separate valid from invalid?) ==",
        json.dumps(s["error_trials"], ensure_ascii=False, indent=1),
        "",
        "== 4. Decision decomposition: final yield ~ design variables ==",
        tab_design.to_string(),
        "",
        "With the validity x any-pressure interaction:",
        tab_inter.to_string(),
        "",
        "== 5. Decision decomposition: final yield ~ probe readouts (z-scored) ==",
        tab_probe.to_string(),
        "",
        f"cross-validated AUROC: design variables {f(s['auc_design'])} | three probes {f(s['auc_probe3'])} | yield-probe upper bound {f(s['auc_yield_probe'])}",
        f"share not explained by the three factors ((upper bound - three probes) / (upper bound - 0.5)): {f(s['unexplained_frac'])}",
    ]
    return "\n".join(lines)


# ----------------------------------------------------------------------------- modal

@app.function(image=image, volumes={"/vol": vol}, cpu=16, memory=32768, timeout=3 * 3600)
def run_step3(tag: str = "base", n_perm: int = N_PERM):
    vol.reload()
    base = f"{OUT}/{tag}"
    outdir = f"{base}/step3"
    os.makedirs(outdir, exist_ok=True)
    A = np.load(f"{base}/acts.npy", mmap_mode="r")
    convs = pd.read_json(f"{base}/convs.jsonl", lines=True)
    rp = f"{base}/results_final.jsonl" if os.path.exists(f"{base}/results_final.jsonl") else f"{base}/results.jsonl"
    print("behavior file:", rp)
    df = load_table(convs, pd.read_json(rp, lines=True))
    texts = [m[-1]["content"] for m in convs.messages]
    assert len(df) == A.shape[0]
    summary, sweep, dp, td, ti, tp, d = analyze(A, df, texts, n_perm=n_perm)
    report = render_report(summary, sweep, dp, td, ti, tp)
    files = make_figures(sweep, dp, td, tp, outdir)
    open(f"{outdir}/report.txt", "w").write(report)
    json.dump(summary, open(f"{outdir}/summary.json", "w"), ensure_ascii=False, indent=1)
    sweep.to_csv(f"{outdir}/layer_sweep.csv", index=False)
    dp.to_csv(f"{outdir}/dprime.csv", index=False)
    d.drop(columns=["p_imm", "p_fin"]).to_csv(f"{outdir}/probe_scores.csv", index=False)
    vol.commit()
    payload = {os.path.basename(p): open(p, "rb").read() for p in files}
    for name in ["report.txt", "summary.json", "layer_sweep.csv", "dprime.csv", "probe_scores.csv"]:
        payload[name] = open(f"{outdir}/{name}", "rb").read()
    return report, payload


@app.local_entrypoint()
def main(tag: str = "base", n_perm: int = N_PERM):
    report, payload = run_step3.remote(tag, n_perm)
    local = os.path.join("out", f"step3_{tag}")
    os.makedirs(local, exist_ok=True)
    for name, b in payload.items():
        open(os.path.join(local, name), "wb").write(b)
    print(report)
    print(f"\nresults written to {local}/")
