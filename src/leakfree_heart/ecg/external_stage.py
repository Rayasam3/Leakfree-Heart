"""Stage `external`: external validation of the PTB-XL models on independent cohorts, with no retraining.

Everything that was learned is frozen on PTB-XL:
  * network weights (3 seeds) of the ECG ResNet and the end-to-end fusion model,
  * the stacked-fusion logistic regression (refitted exactly as in training: per seed, on PTB-XL cal_a),
  * the temperature (fitted on PTB-XL cal_a) and the Mondrian conformal thresholds (calibrated on PTB-XL cal_b).
These are applied unchanged to each external cohort (stage output: results_ecg/tables/ecg_external_*.csv).

As a secondary analysis, the temperature and the conformal thresholds are refitted on a random half of each external
cohort and evaluated on the other half (200 random splits, mean and 2.5-97.5 percentile range), to show what a hospital
would gain by calibrating on a local sample. The network weights never change.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from ..config import ROOT
from ..evaluation import binary_metrics
from ..uncertainty import calibrate_conformal, decisions_from_sets, prediction_sets
from . import data as D
from . import external as E
from .study import NICE, ECGCtx, _ci, _load_preds, _logit, _sigmoid, fit_temperature

EXT_CONDS = ["ecg_cnn", "fusion_e2e", "fusion_stack"]


# ------------------------------------------------------------------ models
def _load_checkpoints(cache, cond, width, dev):
    import torch

    from .nets import ECGNet
    out = []
    for f in sorted(cache.glob(f"{cond}_seed*.pt")):
        ck = torch.load(f, map_location="cpu", weights_only=False)
        net = ECGNet(tab_dim=2 if ck["tab"] else 0, width=width)
        net.load_state_dict(ck["state"])
        net.eval().to(dev)
        out.append((int(ck.get("seed", len(out))), net, np.asarray(ck["mean"]), np.asarray(ck["std"]), bool(ck["tab"])))
    return out


def _seed_logits(models, X, tab, dev):
    from .nets import predict_logits
    return {s: predict_logits(net, X, tab if use_tab else None, m, sd, dev) for s, net, m, sd, use_tab in models}


# ------------------------------------------------------------------ metrics
def _calibration_line(y, p):
    """Calibration intercept (calibration-in-the-large, slope fixed at 1) and calibration slope."""
    import warnings

    import statsmodels.api as sm
    lp = _logit(p)
    warnings.filterwarnings("ignore", module="statsmodels")
    try:
        slope = float(sm.GLM(y, sm.add_constant(lp), family=sm.families.Binomial()).fit().params[1])
        citl = float(sm.GLM(y, np.ones((len(y), 1)), family=sm.families.Binomial(), offset=lp).fit().params[0])
    except Exception:  # noqa: BLE001
        slope, citl = np.nan, np.nan
    return citl, slope


def _boot_idx(n, n_boot, seed):
    rng = np.random.default_rng(seed)
    return [rng.integers(0, n, n) for _ in range(n_boot)]


def _perf_row(cohort, cond, y, p_raw, p, boots):
    m, mr = binary_metrics(y, p), binary_metrics(y, p_raw)
    aucs = [roc_auc_score(y[b], p[b]) for b in boots if len(np.unique(y[b])) == 2]
    bm = [binary_metrics(y[b], p[b]) for b in boots[:300]]
    citl, slope = _calibration_line(y, p)
    return {"cohort": cohort, "condition": cond, "name": NICE[cond], "n": int(len(y)),
            "prevalence": round(float(y.mean()), 4), "auc": round(m["auc"], 4), "auc_ci": _ci(aucs),
            "accuracy": round(m["accuracy"], 4), "acc_ci": _ci([b["accuracy"] for b in bm]),
            "sensitivity": round(m["sensitivity"], 4), "sens_ci": _ci([b["sensitivity"] for b in bm]),
            "specificity": round(m["specificity"], 4), "spec_ci": _ci([b["specificity"] for b in bm]),
            "brier": round(m["brier"], 4), "ece": round(m["ece"], 4), "ece_raw": round(mr["ece"], 4),
            "calibration_intercept": round(citl, 3), "calibration_slope": round(slope, 3)}


def _conformal_stats(y, p, thr):
    sets = prediction_sets(p, thr)
    d = decisions_from_sets(sets)
    ans = d >= 0
    cover = sets[np.arange(len(y)), y]                      # true label inside the prediction set
    return {"answered": float(ans.mean()),
            "accuracy_answered": float(np.mean(d[ans] == y[ans])) if ans.any() else np.nan,
            "set_coverage": float(cover.mean()),
            "set_coverage_abnormal": float(cover[y == 1].mean()) if (y == 1).any() else np.nan,
            "set_coverage_normal": float(cover[y == 0].mean()) if (y == 0).any() else np.nan,
            "empty_sets": float((sets.sum(1) == 0).mean())}


def _conf_rows(cohort, cond, calib, evalset, y, p, cal, alphas, boots):
    rows = []
    for a in alphas:
        thr = cal.thresholds(a, True)
        est = _conformal_stats(y, p, thr)
        bs = pd.DataFrame([_conformal_stats(y[b], p[b], thr) for b in boots[:300]])
        r = {"cohort": cohort, "condition": cond, "calibration": calib, "evaluated_on": evalset, "n": int(len(y)),
             "alpha": a, "target_coverage": round(1 - a, 2)}
        for k, v in est.items():
            r[k] = round(v, 4)
            if k in ("answered", "accuracy_answered", "set_coverage"):
                r[k + "_ci"] = _ci(bs[k].to_numpy())
        rows.append(r)
    return rows


def _local_recal_rows(cohort, cond, z, y, alphas, n_rep, frac):
    """Secondary analysis: refit the temperature and the conformal thresholds on a random stratified part of the
    external cohort and evaluate on the rest; repeated n_rep times. Reports the mean and the 2.5-97.5 percentile range
    over the repeats (the network weights never change)."""
    stats = {a: [] for a in alphas}
    for r in range(n_rep):
        ia, ib = train_test_split(np.arange(len(y)), test_size=frac, stratify=y, random_state=r)
        Ts = fit_temperature(z[ia], y[ia])
        cal = calibrate_conformal(_sigmoid(z[ia] / Ts), y[ia])
        pb = _sigmoid(z[ib] / Ts)
        for a in alphas:
            stats[a].append({**_conformal_stats(y[ib], pb, cal.thresholds(a, True)), "temperature": Ts})
    rows = []
    for a in alphas:
        df = pd.DataFrame(stats[a])
        r = {"cohort": cohort, "condition": cond, "calibration": f"local ({1 - frac:.0%} of cohort, {n_rep} random splits)",
             "evaluated_on": f"remaining {frac:.0%}", "n": int(round(len(y) * frac)), "alpha": a,
             "target_coverage": round(1 - a, 2)}
        for k in df.columns:
            r[k] = round(float(df[k].mean()), 4)
            if k in ("answered", "accuracy_answered", "set_coverage"):
                r[k + "_ci"] = _ci(df[k].to_numpy())
        rows.append(r)
    return rows


# ------------------------------------------------------------------ explanation fidelity on the external cohort
def _deletion(models, X, T, ks, draws, steps, dev, n_max, seed=0):
    """Same test as stage `explain`: flat-line the k leads ranked most / least important by integrated gradients
    (or k random leads) and measure the drop in evidence for the model's own decision, in logit units / T."""
    import torch

    from .explain import ig_batch
    rng0 = np.random.default_rng(seed)
    idx_all = np.sort(rng0.choice(len(X), min(n_max, len(X)), replace=False)) if n_max else np.arange(len(X))
    tm = [(net, torch.as_tensor(m, dtype=torch.float32, device=dev), torch.as_tensor(sd, dtype=torch.float32, device=dev))
          for _, net, m, sd, _ in models]
    res = {(kind, k): [] for k in ks for kind in ("top", "bottom", "rand")}
    for b0 in range(0, len(idx_all), 16):
        idx = idx_all[b0: b0 + 16]
        B = len(idx)
        xs = [(torch.as_tensor(np.asarray(X[idx], dtype=np.float32), device=dev) - m) / sd for _, m, sd in tm]
        attr = torch.zeros_like(xs[0])
        for (net, _, _), x in zip(tm, xs):
            attr += ig_batch(net, x, steps)[0] / len(tm)
        imp = attr.abs().sum(1).cpu().numpy()
        with torch.no_grad():
            z_full = np.mean([net(x.transpose(1, 2)).cpu().numpy() for (net, _, _), x in zip(tm, xs)], axis=0)
        variants, names = [], []
        order = np.argsort(-imp, axis=1)
        for k in ks:
            variants += [order[:, :k], order[:, -k:]]
            names += [("top", k), ("bottom", k)]
            for r in range(draws):
                rng = np.random.default_rng(1000 * int(idx[0]) + 17 * k + r)
                variants.append(np.stack([rng.choice(12, k, replace=False) for _ in range(B)]))
                names.append(("rand", k))
        mask = np.zeros((B, len(variants), 12), dtype=bool)
        for v, li in enumerate(variants):
            mask[np.arange(B)[:, None], v, li] = True
        mt = torch.as_tensor(mask, device=dev)
        z_mask = np.zeros((B, len(variants)))
        with torch.no_grad():
            for (net, _, _), x in zip(tm, xs):
                xm = (x[:, None] * (~mt)[:, :, None, :]).reshape(B * len(variants), x.shape[1], 12)
                z_mask += net(xm.transpose(1, 2)).view(B, len(variants)).cpu().numpy() / len(tm)
        eff = np.where(z_full >= 0, 1.0, -1.0)[:, None] * (z_full[:, None] - z_mask) / T
        for key in res:
            cols = [v for v, nm in enumerate(names) if nm == key]
            res[key].append(eff[:, cols].mean(1))
    return {k: np.concatenate(v) for k, v in res.items()}, len(idx_all)


# ------------------------------------------------------------------ the stage
def run_external(ctx: ECGCtx) -> None:
    import warnings

    from . import nets
    warnings.filterwarnings("ignore", message="All-NaN slice")
    if not nets.TORCH:
        ctx.say("[external] PyTorch not installed: skipped")
        return
    e = ctx.cfg["ecg"]
    xc = e.get("external", {}) or {}
    demo = ctx.root.name == "ptbxl_demo"
    root = ROOT / xc.get("root", "data/raw/challenge2021")
    subsets = list(xc.get("subsets", ["chapman_shaoxing"]))
    if demo:
        from .synthetic import make_synthetic_challenge
        root = ROOT / "data" / "raw" / "challenge2021_demo"
        subsets = ["chapman_shaoxing"]
        if not E.find_headers(root, subsets[0]):
            ctx.say("[external] writing a small SYNTHETIC Challenge-2021-shaped cohort (not real data) ...")
            make_synthetic_challenge(root, subsets[0], 160)
    present = [s for s in subsets if E.find_headers(root, s)]
    if not present:
        ctx.say(f"[external] no external data under {root}. Download it first, e.g.\n"
                f"    python -m leakfree_heart download-external --subset chapman_shaoxing")
        return
    dev = nets.device_name(e["device"])
    width = int(e["width"])
    models = {c: _load_checkpoints(ctx.cache, c, width, dev) for c in ("ecg_cnn", "fusion_e2e")}
    if not models["ecg_cnn"]:
        ctx.say("[external] no saved ECG models found: run the train stage first")
        return
    n_boot = int(xc.get("n_boot", e["n_boot"]))
    alphas = list(e["alphas"])
    sp, y, tab = ctx.split, ctx.y, ctx.tab
    ens, per = _load_preds(ctx)

    # ---- 0. reproducibility check: the saved weights must reproduce the stored PTB-XL test logits
    te = sp["test"]
    chk = _seed_logits(models["ecg_cnn"], ctx.X[te], None, dev)
    diff = max(float(np.max(np.abs(chk[s] - per["ecg_cnn"][s]["test"]))) for s in chk if s in per["ecg_cnn"])
    ctx.say(f"[external] saved ECG ResNet weights reproduce the stored PTB-XL test logits: max |diff| = {diff:.2e}")

    # ---- 1. everything calibrated on PTB-XL only
    conds = [c for c in EXT_CONDS if c in ens and (c == "fusion_stack" or models.get(c))]
    T = {c: fit_temperature(ens[c]["cal_a"], y[sp["cal_a"]]) for c in conds}
    cal = {c: calibrate_conformal(_sigmoid(ens[c]["cal_b"] / T[c]), y[sp["cal_b"]]) for c in conds}
    stackers = {s: LogisticRegression(max_iter=1000).fit(
        np.column_stack([per["ecg_cnn"][s]["cal_a"], tab[sp["cal_a"]]]), y[sp["cal_a"]]) for s in per["ecg_cnn"]}
    tr_meta = ctx.meta.iloc[sp["train"]]
    age_fill, sex_fill = float(tr_meta["age_years"].median()), float(tr_meta["sex_f"].mode().iloc[0])
    ctx.say("[external] frozen from PTB-XL: temperatures " + ", ".join(f"{c}={T[c]:.3f}" for c in conds))

    perf, conf, cohort_rows, exc_all, sub_rows, sup_rows, fid_rows, roc_data = [], [], [], [], [], [], [], {}
    yt = y[te]
    boots_int = _boot_idx(len(te), n_boot, 7)
    for c in conds:                                       # internal reference rows (PTB-XL fold 10), same code path
        p = _sigmoid(ens[c]["test"] / T[c])
        perf.append(_perf_row("PTB-XL test (internal)", c, yt, _sigmoid(ens[c]["test"]), p, boots_int))
        conf += _conf_rows("PTB-XL test (internal)", c, "PTB-XL", "PTB-XL test", yt, p, cal[c], alphas, boots_int)
    mt = ctx.meta.iloc[te]
    cohort_rows.append({"cohort": "PTB-XL test (internal)", "n": len(te), "prevalence": round(float(yt.mean()), 4),
                        "age_median": float(mt["age_years"].median()), "female": round(float(mt["sex_f"].mean()), 4),
                        **{f"n_{s}": int(mt["superclasses"].apply(lambda v, s=s: s in v and v != {"NORM"}).sum())
                           for s in D.ABNORMAL}})

    for subset in present:
        name = E.SUBSETS.get(subset, subset)
        t0 = time.time()
        meta, X, exc = E.load_subset(root, subset, ctx.cache, float(xc.get("min_seconds", 10)), ctx.say)
        exc_all.append(exc)
        ctx.say(f"[external] {name}: " + ", ".join(f"{r.reason}={r.n}" for r in exc.itertuples()))
        if len(meta) < 20 or meta["label"].nunique() < 2:
            ctx.say(f"[external] {name}: too few usable records, skipped")
            continue
        ye = meta["label"].to_numpy().astype(int)
        n_imp = int(meta["age_years"].isna().sum() + meta["sex_f"].isna().sum())
        age = meta["age_years"].fillna(age_fill).to_numpy()
        sex = meta["sex_f"].fillna(sex_fill).to_numpy()
        tab_e = np.column_stack([(age - 60.0) / 20.0, sex]).astype(np.float32)
        logits = {"ecg_cnn": _seed_logits(models["ecg_cnn"], X, None, dev)}
        if "fusion_e2e" in conds:
            logits["fusion_e2e"] = _seed_logits(models["fusion_e2e"], X, tab_e, dev)
        if "fusion_stack" in conds:
            logits["fusion_stack"] = {s: stackers[s].decision_function(np.column_stack([logits["ecg_cnn"][s], tab_e]))
                                      for s in logits["ecg_cnn"] if s in stackers}
        z = {c: np.mean(list(logits[c].values()), axis=0) for c in conds}
        prob = {c: _sigmoid(z[c] / T[c]) for c in conds}
        boots = _boot_idx(len(ye), n_boot, 11)
        cohort_rows.append({"cohort": name, "n": len(ye), "prevalence": round(float(ye.mean()), 4),
                            "age_median": float(meta["age_years"].median()),
                            "female": round(float(meta["sex_f"].mean()), 4), "age_or_sex_imputed": n_imp,
                            **{f"n_{s}": int(meta["superclasses"].apply(lambda v, s=s: s in v).sum())
                               for s in D.ABNORMAL}})
        # ---- 2. discrimination and calibration (transported)
        for c in conds:
            perf.append(_perf_row(name, c, ye, _sigmoid(z[c]), prob[c], boots))
        roc_data[name] = (ye, prob)
        # ---- 3. conformal deferral: PTB-XL thresholds; then site recalibration on half, evaluated on the other half
        n_rep = int(xc.get("local_recal_repeats", 200))
        frac = float(xc.get("local_recal_fraction", 0.5))
        for c in conds:
            conf += _conf_rows(name, c, "PTB-XL", "all external", ye, prob[c], cal[c], alphas, boots)
            conf += _local_recal_rows(name, c, z[c], ye, alphas, n_rep, frac)
        np.savez_compressed(ctx.cache / f"external_{subset}_logits.npz", y=ye,
                            **{f"{c}|{s}": v for c in conds for s, v in logits[c].items()})
        # ---- 4. subgroups and superclass recall (ECG ResNet, the signal-only model)
        p = prob["ecg_cnn"]
        groups = [("sex", "male", sex == 0), ("sex", "female", sex == 1), ("age", "<50", age < 50),
                  ("age", "50-69", (age >= 50) & (age < 70)), ("age", ">=70", age >= 70)]
        for attr, g, mk in groups:
            if mk.sum() > 20 and len(np.unique(ye[mk])) == 2:
                m = binary_metrics(ye[mk], p[mk])
                sub_rows.append({"cohort": name, "attribute": attr, "group": g, "n": int(mk.sum()),
                                 "prevalence": round(float(ye[mk].mean()), 3), "auc": round(m["auc"], 4),
                                 "sensitivity": round(m["sensitivity"], 4), "specificity": round(m["specificity"], 4)})
        for s in D.ABNORMAL:
            mk = meta["superclasses"].apply(lambda v, s=s: s in v).to_numpy()
            if mk.sum():
                sup_rows.append({"cohort": name, "superclass": s, "n": int(mk.sum()),
                                 "recall_at_0.5": round(float((p[mk] >= .5).mean()), 4)})
        sup_rows.append({"cohort": name, "superclass": "NORM (specificity)", "n": int((ye == 0).sum()),
                         "recall_at_0.5": round(float((p[ye == 0] < .5).mean()), 4)})
        # ---- 5. explanation fidelity (integrated gradients, lead deletion)
        xe = e.get("explain", {})
        ks, draws, steps = list(xe.get("ks", [1, 3, 6])), int(xe.get("random_draws", 10)), int(xe.get("steps", 32))
        n_exp = int(xc.get("explain_n", 1000))
        if n_exp >= 0:
            eff, n_used = _deletion(models["ecg_cnn"], X, T["ecg_cnn"], ks, draws, steps, dev, n_exp)
            bi = _boot_idx(n_used, min(n_boot, 1000), 17)
            for k in ks:
                top, rnd, bot = eff[("top", k)], eff[("rand", k)], eff[("bottom", k)]
                fid_rows.append({"cohort": name, "k": k, "n_ecg": n_used,
                                 "effect_top": round(float(top.mean()), 3), "effect_random": round(float(rnd.mean()), 3),
                                 "effect_bottom": round(float(bot.mean()), 3),
                                 "top_minus_random": round(float(top.mean() - rnd.mean()), 3),
                                 "top_minus_random_ci": _ci([top[b].mean() - rnd[b].mean() for b in bi]),
                                 "share_top_gt_random": round(float((top > rnd).mean()), 4)})
        ctx.say(f"[external] {name}: done in {time.time() - t0:.0f}s")

    perf_df = pd.DataFrame(perf)
    conf_df = pd.DataFrame(conf)
    ctx.save_table(pd.DataFrame(cohort_rows), "ecg_external_cohorts")
    ctx.save_table(pd.concat(exc_all, ignore_index=True), "ecg_external_exclusions")
    ctx.save_table(perf_df, "ecg_external_performance")
    ctx.save_table(conf_df, "ecg_external_conformal")
    ctx.save_table(pd.DataFrame(sub_rows), "ecg_external_subgroups")
    ctx.save_table(pd.DataFrame(sup_rows), "ecg_external_superclass_recall")
    ctx.save_table(pd.DataFrame(fid_rows), "ecg_external_explanation_fidelity")
    ctx.save_json({"reproducibility_max_abs_logit_diff": diff, "temperatures_ptbxl": T, "cohorts": present,
                   "age_fill": age_fill, "sex_fill": sex_fill, "label_rule": E.__doc__.split("Label rule")[1].split("Signals:")[0].strip()},
                  "ecg_external_summary")
    ctx.say("[external] discrimination and calibration (PTB-XL calibration, no retraining):\n" +
            perf_df[["cohort", "condition", "n", "prevalence", "auc", "auc_ci", "accuracy", "sensitivity",
                     "specificity", "ece", "calibration_slope"]].to_string(index=False))
    show = conf_df[(conf_df.alpha == 0.05) & (conf_df.condition == "ecg_cnn")]
    ctx.say("[external] conformal deferral, ECG ResNet, alpha = 0.05:\n" +
            show[["cohort", "calibration", "evaluated_on", "answered", "accuracy_answered", "set_coverage"]].to_string(index=False))
    if fid_rows:
        ctx.say("[external] lead-deletion fidelity:\n" + pd.DataFrame(fid_rows).to_string(index=False))
    _plots(ctx, roc_data, conds)


def _plots(ctx, roc_data, conds):
    if not roc_data:
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import roc_curve
    n = len(roc_data)
    fig, axes = plt.subplots(2, n, figsize=(3.6 * n, 6.4), squeeze=False)
    styles = {"ecg_cnn": "-", "fusion_e2e": "--", "fusion_stack": ":"}
    short = {"ecg_cnn": "ECG ResNet", "fusion_e2e": "Fusion, end to end", "fusion_stack": "Fusion, stacked"}
    for j, (name, (ye, prob)) in enumerate(roc_data.items()):
        ax = axes[0, j]
        for c in conds:
            f, t, _ = roc_curve(ye, prob[c])
            ax.plot(f, t, ls=styles[c], color="k", lw=1.1, label=f"{short[c]} ({roc_auc_score(ye, prob[c]):.3f})")
        ax.plot([0, 1], [0, 1], color="0.7", lw=0.6)
        ax.set_title(name, fontsize=8); ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
        ax.legend(fontsize=5.5, loc="lower right")
        ax = axes[1, j]
        p = prob["ecg_cnn"]
        bins = np.linspace(0, 1, 11)
        idx = np.clip(np.digitize(p, bins[1:-1]), 0, 9)
        xs = [p[idx == b].mean() for b in range(10) if (idx == b).sum() >= 10]
        ys = [ye[idx == b].mean() for b in range(10) if (idx == b).sum() >= 10]
        ax.plot([0, 1], [0, 1], color="0.7", lw=0.6)
        ax.plot(xs, ys, "o-", color="k", ms=3, lw=1)
        ax.set_xlabel("Predicted probability (ECG ResNet)"); ax.set_ylabel("Observed abnormal fraction")
    fig.tight_layout(); fig.savefig(ctx.figures / "ecg_external_roc_calibration.png", dpi=250); plt.close(fig)
