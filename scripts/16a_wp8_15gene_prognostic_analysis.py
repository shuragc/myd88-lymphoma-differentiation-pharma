#!/usr/bin/env python3
"""
16a_wp8_15gene_prognostic_analysis.py
================================================================================
Comprehensive Pan-Lymphoma Prognostic Evaluation of the 15-Gene Zero-Homing
Diagnostic Signature (WP8 Model 8.5 -> Prognostic Extension):

Modules:
  P0. Harmonized 7-cohort survival + 2-cohort WM progression data loader:
      - Indolent MALT: Zenodo 19388891 Bulk RNA-seq (PFS, n=88, 13 events)
      - Indolent CLL #1: GSE39671 GPL570 Untreated CLL (TTFT, n=130, 67 events)
      - Indolent CLL #2: GSE22762 GPL570 CLL (OS n=107, 23 deaths; TTFT n=70, 35 events)
      - Indolent CLL #3: PACE BloodCancerMultiOmics2017 Bulk RNA-seq
                         (TTFT/TTNT n=116, 70 events; OS n=122, 21 deaths; DNA IGHV/TP53/MYD88)
      - Aggressive DLBCL #1: Schmitz NEJM 2018 Bulk RNA-seq (OS n=217, PFS n=208; 15/15 genes via HGNC alias map)
      - Aggressive DLBCL #2: Lenz NEJM 2008 GSE10846 GPL570 (OS n=414, R-CHOP + CHOP; 15/15 genes) [auto-loaded]
      - Aggressive DLBCL #3: Chapuy Nat Med 2018 GSE98588 BrainArray (OS/PFS n~125; 6/15 shared genes sensitivity)
      - WM Malignant Progression Axis: GSE171739 (GPL570) & GSE232994 (Bulk RNA-seq)
        (Normal BM B -> IgM-MGUS -> WM_CD19+ -> WM_CD138+)

  P1. Locked Diagnostic Probabilities (P_WM, P_MZL, P_CLL) Survival Stratification
      (ZERO survival parameter fitting -> zero overfitting!).
  P2. Per-Gene Univariate Cox PH Screen across ALL 15 genes + DerSimonian-Laird
      Random-Effects Meta-Analysis (CLL 3-cohort, DLBCL 2-cohort, Pan-B-NHL 6-cohort).
  P3. Leak-Free External Validation of 15-Gene Prognostic Risk Scores (15G-PRS):
      - Track A (15G-CLL-PRS): L2-Ridge Cox trained STRICTLY on GSE39671 (TTFT n=130)
        -> Blind external test on GSE22762 (GPL570 OS & TTFT) AND Cross-platform
           blind test on PACE Bulk RNA-seq (TTFT & OS, plus M-CLL & U-CLL subgroups).
        -> Sensitivity benchmark: 213-gene Blom Rank-Z vs Standalone 15-gene-only Rank-Z!
      - Track B (15G-DLBCL-PRS): L2-Ridge Cox trained STRICTLY on Schmitz Bulk RNA-seq (OS n=217)
        -> Blind cross-platform test on GSE10846 GPL570 (All / R-CHOP / CHOP / ABC / GCB)
           AND cross-entity test on Zenodo MALT PFS & PACE/GSE22762 CLL!
      - Track C (Zenodo MALT PFS, n=88, 13 events): Locked diagnostic probs,
        cross-entity transferred PRS, nested 5-fold OOF Ridge Cox, and single-gene leaders.
      - Track D (WM Malignant Progression Axis): Spearman/Jonckheere trend & Mann-Whitney
        WM vs IgM-MGUS across GSE171739 & GSE232994.
  P4. Multivariable Clinical Independence & Incremental C-Index (+ paired bootstrap p):
      - PACE CLL: 15G-CLL-PRS + DNA IGHV + TP53 + MYD88 + Age + PriorTx (TTFT & OS)
      - Schmitz & GSE10846 DLBCL: 15G-DLBCL-PRS + IPI + COO (+ MCD/MYD88.L265P) (OS & PFS)
      - Zenodo MALT: 15G score / top gene + BIRC3::MALT1 + Ann Arbor Stage + Age (PFS)
================================================================================
"""

from pathlib import Path
import os, io, re, gzip, json, warnings
import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize, check_grad
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from statsmodels.duration.hazard_regression import PHReg
from statsmodels.stats.multitest import multipletests

warnings.filterwarnings("ignore")

PROJ = str(Path(__file__).resolve().parent.parent)
META = os.path.join(PROJ, "data", "metadata")
PROC = os.path.join(PROJ, "data", "processed")
WP8D = os.path.join(PROJ, "data", "wp8_extended")
CLLD = os.path.join(WP8D, "geo_cll")
DLBCL_DIR = os.path.join(PROJ, "data", "raw", "mcd_dlbcl")
OUT  = os.path.join(PROJ, "results", "wp8_prognosis")
os.makedirs(OUT, exist_ok=True)

# ==============================================================================
# 0. EXACT SURVIVAL MATHEMATICS ENGINE (Breslow Cox, Ridge Cox, KM, Log-Rank, C-index, DL Meta)
# ==============================================================================

def blom_rank_z_cols(df):
    """Within-sample Blom Rank-Z across rows (genes) for each column (sample)."""
    out = pd.DataFrame(index=df.index, columns=df.columns, dtype=float)
    n = df.shape[0]
    for c in df.columns:
        vals = df[c].values.astype(float)
        r = stats.rankdata(vals, method="average")
        out[c] = stats.norm.ppf((r - 0.375) / (n + 0.25))
    return out

def harrell_cindex(time, event, risk):
    """Exact Harrell's Concordance Index."""
    t = np.asarray(time, float)
    e = np.asarray(event, int)
    r = np.asarray(risk, float)
    valid = np.isfinite(t) & np.isfinite(e) & np.isfinite(r)
    t, e, r = t[valid], e[valid], r[valid]
    num, den = 0.0, 0.0
    n = len(t)
    for i in range(n):
        if e[i] != 1:
            continue
        # Comparable j: t[j] > t[i], or (t[j] == t[i] and e[j] == 0)
        comp = (t > t[i]) | ((t == t[i]) & (e == 0))
        comp[i] = False
        if not np.any(comp):
            continue
        rj = r[comp]
        den += len(rj)
        num += np.sum(r[i] > rj) + 0.5 * np.sum(r[i] == rj)
    return float(num / den) if den > 0 else np.nan

def bootstrap_cindex_ci(time, event, risk, n_boot=500, seed=42):
    rng = np.random.default_rng(seed)
    t, e, r = np.asarray(time, float), np.asarray(event, int), np.asarray(risk, float)
    valid = np.isfinite(t) & np.isfinite(e) & np.isfinite(r)
    t, e, r = t[valid], e[valid], r[valid]
    c_obs = harrell_cindex(t, e, r)
    n = len(t)
    cs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        if e[idx].sum() >= 2:
            cs.append(harrell_cindex(t[idx], e[idx], r[idx]))
    if len(cs) < 20:
        return c_obs, np.nan, np.nan
    return c_obs, float(np.percentile(cs, 2.5)), float(np.percentile(cs, 97.5))

def bootstrap_cindex_diff(time, event, risk_base, risk_full, n_boot=500, seed=42):
    rng = np.random.default_rng(seed)
    t = np.asarray(time, float); e = np.asarray(event, int)
    rb = np.asarray(risk_base, float); rf = np.asarray(risk_full, float)
    valid = np.isfinite(t) & np.isfinite(e) & np.isfinite(rb) & np.isfinite(rf)
    t, e, rb, rf = t[valid], e[valid], rb[valid], rf[valid]
    c_b = harrell_cindex(t, e, rb)
    c_f = harrell_cindex(t, e, rf)
    diff_obs = c_f - c_b
    n = len(t)
    diffs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        if e[idx].sum() >= 2:
            diffs.append(harrell_cindex(t[idx], e[idx], rf[idx]) - harrell_cindex(t[idx], e[idx], rb[idx]))
    diffs = np.asarray(diffs, float)
    if len(diffs) < 20:
        return c_b, c_f, diff_obs, np.nan, np.nan, np.nan
    lo, hi = float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))
    # Two-sided bootstrap p-value via studentized normal or sign test
    sd = np.std(diffs, ddof=1)
    p_val = float(2.0 * (1.0 - stats.norm.cdf(abs(diff_obs) / (sd + 1e-12)))) if sd > 0 else 1.0
    return c_b, c_f, diff_obs, lo, hi, p_val

def km_curve(time, event):
    """Exact Kaplan-Meier estimator with Greenwood 95% CI."""
    t = np.asarray(time, float); e = np.asarray(event, int)
    valid = np.isfinite(t) & np.isfinite(e)
    t, e = t[valid], e[valid]
    uniq_t = np.sort(np.unique(t))
    times = [0.0]; surv = [1.0]; ci_lo = [1.0]; ci_hi = [1.0]
    n_risk_list = [len(t)]; n_ev_list = [0]
    s = 1.0; var_sum = 0.0
    for ut in uniq_t:
        nr = int(np.sum(t >= ut))
        nd = int(np.sum((t == ut) & (e == 1)))
        if nd > 0 and nr > 0:
            s *= (1.0 - nd / nr)
            if nr > nd:
                var_sum += nd / (nr * (nr - nd))
            se = s * np.sqrt(var_sum)
            times.append(float(ut)); surv.append(float(s))
            ci_lo.append(float(max(0.0, s - 1.96 * se)))
            ci_hi.append(float(min(1.0, s + 1.96 * se)))
            n_risk_list.append(nr); n_ev_list.append(nd)
    # Add max follow-up point for horizontal tail
    if len(t) > 0 and times[-1] < float(t.max()):
        times.append(float(t.max())); surv.append(surv[-1])
        ci_lo.append(ci_lo[-1]); ci_hi.append(ci_hi[-1])
        n_risk_list.append(int(np.sum(t >= t.max()))); n_ev_list.append(0)
    return pd.DataFrame({
        "time": times, "surv": surv, "ci_lo": ci_lo, "ci_hi": ci_hi,
        "n_risk": n_risk_list, "n_event": n_ev_list
    })

def logrank_2group(time, event, group):
    """Exact Mantel-Haenszel two-group log-rank test (group in {0, 1})."""
    t = np.asarray(time, float); e = np.asarray(event, int); g = np.asarray(group, int)
    valid = np.isfinite(t) & np.isfinite(e) & np.isfinite(g)
    t, e, g = t[valid], e[valid], g[valid]
    ev_times = np.sort(np.unique(t[e == 1]))
    O1, E1, V = 0.0, 0.0, 0.0
    for ut in ev_times:
        at_risk = (t >= ut)
        n = int(np.sum(at_risk))
        if n <= 1:
            continue
        n1 = int(np.sum(at_risk & (g == 1)))
        n0 = n - n1
        d = int(np.sum((t == ut) & (e == 1)))
        d1 = int(np.sum((t == ut) & (e == 1) & (g == 1)))
        e1 = n1 * d / n
        v = (n1 * n0 * d * (n - d)) / (n * n * (n - 1))
        O1 += d1; E1 += e1; V += v
    if V <= 1e-12:
        return 0.0, 1.0
    chi2 = float(((O1 - E1) ** 2) / V)
    p = float(1.0 - stats.chi2.cdf(chi2, df=1))
    return chi2, p

def fit_cox_phreg(df, time_col, event_col, predictors):
    """Univariate or Multivariable Cox PH via statsmodels PHReg (Breslow ties)."""
    sub = df[[time_col, event_col] + list(predictors)].dropna().copy()
    sub = sub[sub[time_col] > 0]
    n = len(sub)
    n_ev = int(sub[event_col].sum())
    if n < 15 or n_ev < 5:
        return None
    X = sub[list(predictors)].astype(float).values
    t = sub[time_col].astype(float).values
    e = sub[event_col].astype(int).values
    # Guard zero-variance predictors
    if np.any(np.std(X, axis=0) < 1e-10):
        return None
    try:
        mod = PHReg(t, X, status=e, ties="breslow")
        res = mod.fit(disp=False)
        lp = X @ res.params
        cind = harrell_cindex(t, e, lp)
        rows = []
        for j, pred in enumerate(predictors):
            b = float(res.params[j])
            se = float(res.bse[j])
            z = float(b / se) if se > 0 else np.nan
            pv = float(2.0 * (1.0 - stats.norm.cdf(abs(z)))) if np.isfinite(z) else np.nan
            rows.append({
                "predictor": pred, "n": n, "events": n_ev,
                "coef": b, "se": se,
                "HR": float(np.exp(b)),
                "HR_lo95": float(np.exp(b - 1.96 * se)),
                "HR_hi95": float(np.exp(b + 1.96 * se)),
                "z": z, "p_val": pv, "model_C_index": cind,
                "loglik": float(res.llf),
            })
        return pd.DataFrame(rows), lp, sub.index
    except Exception:
        return None

def _breslow_negloglik_and_grad(w, X, t, e, alpha):
    """Exact negative Breslow partial log-likelihood / N_ev + (alpha/2)*||w||^2 and analytical gradient."""
    n_ev = float(np.sum(e))
    eta = X @ w
    eta_shift = np.max(eta)
    exp_eta = np.exp(eta - eta_shift)
    # Unique event times sorted ascending
    ev_mask = (e == 1)
    uniq_ev_t = np.unique(t[ev_mask])
    ll = 0.0
    H0 = np.zeros_like(t)
    # Accumulate hazard contributions cleanly
    # Because n <= 500, exact vectorized computation is microseconds and 100% tie-exact!
    S_vals = np.empty(len(uniq_ev_t))
    d_vals = np.empty(len(uniq_ev_t))
    for k, tk in enumerate(uniq_ev_t):
        in_D = ev_mask & (t == tk)
        in_R = (t >= tk)
        dk = float(np.sum(in_D))
        Sk = float(np.sum(exp_eta[in_R]))
        d_vals[k] = dk
        S_vals[k] = Sk
        ll += float(np.sum(eta[in_D])) - dk * (np.log(Sk) + eta_shift)
    # For each sample i, H0[i] = sum_{k: tk <= t[i]} dk / Sk
    # Using searchsorted on sorted uniq_ev_t
    cum_h = np.cumsum(d_vals / S_vals)
    pos = np.searchsorted(uniq_ev_t, t, side="right") - 1
    valid_pos = pos >= 0
    H0[valid_pos] = cum_h[pos[valid_pos]]
    grad_eta = e - exp_eta * H0
    loss = -ll / n_ev + 0.5 * alpha * float(np.dot(w, w))
    grad = -(X.T @ grad_eta) / n_ev + alpha * w
    return loss, grad

def fit_ridge_cox(X, t, e, alpha=1.0):
    X = np.asarray(X, float); t = np.asarray(t, float); e = np.asarray(e, int)
    w0 = np.zeros(X.shape[1], dtype=float)
    res = minimize(_breslow_negloglik_and_grad, w0, args=(X, t, e, alpha),
                   method="L-BFGS-B", jac=True, options={"maxiter": 500, "ftol": 1e-12})
    return res.x

def cv_select_ridge_cox(X, t, e, alphas=(0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 25.0, 50.0), n_splits=5, seed=42):
    """Strictly inner-CV L2 penalty tuning maximizing OOF C-index (and returning OOF risk)."""
    X = np.asarray(X, float); t = np.asarray(t, float); e = np.asarray(e, int)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    best_a, best_c, best_oof = alphas[0], -1.0, None
    cv_log = []
    for a in alphas:
        oof = np.zeros(len(t), dtype=float)
        for tr, va in skf.split(X, e):
            mu = X[tr].mean(axis=0); sd = X[tr].std(axis=0, ddof=1) + 1e-12
            Xtr = (X[tr] - mu) / sd
            Xva = (X[va] - mu) / sd
            w = fit_ridge_cox(Xtr, t[tr], e[tr], alpha=a)
            oof[va] = Xva @ w
        c = harrell_cindex(t, e, oof)
        cv_log.append((a, c))
        if np.isfinite(c) and c > best_c:
            best_c, best_a, best_oof = c, a, oof.copy()
    # Fit final model on full training set with training standardization
    mu = X.mean(axis=0); sd = X.std(axis=0, ddof=1) + 1e-12
    w_final = fit_ridge_cox((X - mu) / sd, t, e, alpha=best_a)
    train_lp = ((X - mu) / sd) @ w_final
    return w_final, mu, sd, best_a, best_c, best_oof, train_lp

def dersimonian_laird_meta(coefs, ses):
    """Exact DerSimonian-Laird random-effects meta-analysis on log(HR)."""
    b = np.asarray(coefs, float); se = np.asarray(ses, float)
    valid = np.isfinite(b) & np.isfinite(se) & (se > 0)
    b, se = b[valid], se[valid]
    k = len(b)
    if k < 2:
        return {"k": k, "HR": np.nan, "HR_lo95": np.nan, "HR_hi95": np.nan, "z": np.nan, "p_val": np.nan, "I2": np.nan, "Q_p": np.nan}
    w = 1.0 / (se ** 2)
    b_fe = np.sum(w * b) / np.sum(w)
    Q = float(np.sum(w * (b - b_fe) ** 2))
    df = k - 1
    Q_p = float(1.0 - stats.chi2.cdf(Q, df=df))
    C = float(np.sum(w) - np.sum(w ** 2) / np.sum(w))
    tau2 = max(0.0, (Q - df) / C) if C > 0 else 0.0
    I2 = max(0.0, 100.0 * (Q - df) / Q) if Q > 0 else 0.0
    w_re = 1.0 / (se ** 2 + tau2)
    b_re = float(np.sum(w_re * b) / np.sum(w_re))
    se_re = float(np.sqrt(1.0 / np.sum(w_re)))
    z = b_re / se_re
    p = float(2.0 * (1.0 - stats.norm.cdf(abs(z))))
    return {
        "k": k, "coef": b_re, "se": se_re,
        "HR": float(np.exp(b_re)),
        "HR_lo95": float(np.exp(b_re - 1.96 * se_re)),
        "HR_hi95": float(np.exp(b_re + 1.96 * se_re)),
        "z": z, "p_val": p, "I2": I2, "Q_p": Q_p, "tau2": tau2
    }

# Self-test: verify Ridge Cox analytical gradient & alpha=0 match to statsmodels PHReg!
def verify_survival_engine():
    rng = np.random.default_rng(7)
    X_t = rng.normal(size=(80, 4))
    t_t = rng.exponential(scale=5.0, size=80)
    e_t = rng.binomial(1, 0.65, size=80)
    w_test = rng.normal(scale=0.3, size=4)
    gerr = check_grad(
        lambda w: _breslow_negloglik_and_grad(w, X_t, t_t, e_t, 0.5)[0],
        lambda w: _breslow_negloglik_and_grad(w, X_t, t_t, e_t, 0.5)[1],
        w_test
    )
    assert gerr < 1e-5, f"Gradient error too large: {gerr}"
    w_unp = fit_ridge_cox(X_t, t_t, e_t, alpha=0.0)
    ph_res = PHReg(t_t, X_t, status=e_t, ties="breslow").fit(disp=False)
    max_diff = float(np.max(np.abs(w_unp - ph_res.params)))
    assert max_diff < 1e-4, f"Unpenalized Cox mismatch vs PHReg: {max_diff}"
    print(f"[Engine Verified] Breslow gradient error={gerr:.2e} | PHReg coeff max diff={max_diff:.2e}", flush=True)

verify_survival_engine()

# ==============================================================================
# 1. LOAD LOCKED 15-GENE ZERO-HOMING MODEL (WP8 Model 8.5)
# ==============================================================================
print("\n=== P0. Loading Locked 15-Gene Model & Harmonizing Multi-Cohort Survival Data ===", flush=True)
cand_panel = pd.read_csv(os.path.join(WP8D, "WP8_3Class_CandidatePanel.csv"))["gene"].tolist()
sig15_ref  = pd.read_csv(os.path.join(PROJ, "results", "wp8_factorial_cll", "WP8_Model8_5_3Class_ZeroHoming_Signature.csv"), index_col=0)
GENES_15   = sig15_ref.index.tolist()
assert len(GENES_15) == 15, f"Expected 15 genes, got {len(GENES_15)}"

X_disc = pd.read_csv(os.path.join(WP8D, "WP8_3Class_Discovery_RankZ.csv"), index_col=0)[cand_panel]
y_disc = pd.read_csv(os.path.join(WP8D, "WP8_3Class_Discovery_y.csv"), index_col=0)["y_class"].values
clf_locked = LogisticRegression(l1_ratio=0.85, solver="saga", C=0.15, class_weight="balanced", max_iter=4000, random_state=42)
clf_locked.fit(X_disc.values, y_disc)
coef_chk = pd.DataFrame(clf_locked.coef_.T, index=cand_panel, columns=["Coef_WM", "Coef_MZL", "Coef_CLL"])
active_chk = coef_chk[coef_chk.abs().max(axis=1) > 0.05].index.tolist()
assert set(active_chk) == set(GENES_15), f"Active genes mismatch: {set(active_chk) ^ set(GENES_15)}"
print(f"  Locked 15-gene 3-class model verified (exact 15/15 active genes): {GENES_15}", flush=True)

def predict_locked_probs(expr_gxs, panel=cand_panel):
    """Compute within-sample Blom Rank-Z over 213-gene panel -> locked P_WM, P_MZL, P_CLL + 15-gene Rank-Z matrices."""
    sub = expr_gxs.loc[panel]
    rz213 = blom_rank_z_cols(sub)
    probs = clf_locked.predict_proba(rz213.T.values)
    pred_c = clf_locked.predict(rz213.T.values)
    p_df = pd.DataFrame({
        "P_WM": probs[:, 0], "P_MZL": probs[:, 1], "P_CLL": probs[:, 2],
        "Pred_Class": [["WM", "MZL", "CLL"][k] for k in pred_c],
        "LogOdds_WM_vs_MZL": np.log((probs[:, 0] + 1e-6) / (probs[:, 1] + 1e-6)),
        "LogOdds_WM_vs_CLL": np.log((probs[:, 0] + 1e-6) / (probs[:, 2] + 1e-6)),
    }, index=expr_gxs.columns)
    # Also compute standalone 15-gene-only Rank-Z (zero external genes needed!)
    rz15_only = blom_rank_z_cols(expr_gxs.loc[GENES_15])
    return p_df, rz213.loc[GENES_15].T, rz15_only.T

# ==============================================================================
# 2. UNIFIED CANONICAL GPL570 PARSER (Identical to 15d -> zero probe mismatch!)
# ==============================================================================
p2g_df = pd.read_csv(os.path.join(META, "gpl570_probe2symbol.tsv"), sep="\t")
p2g = dict(zip(p2g_df.iloc[:, 0].astype(str), p2g_df.iloc[:, 1].astype(str).str.upper()))

def parse_geo_matrix_probes(path):
    gse = os.path.basename(path).split("_")[0].split("-")[0]
    sample_cols, char_rows, data_lines = {}, [], []
    in_table = False
    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            s = line.rstrip("\r\n")
            if s.startswith("!series_matrix_table_begin"): in_table = True; continue
            if s.startswith("!series_matrix_table_end"): break
            if not in_table:
                if s.startswith("!Sample_"):
                    parts = [p.strip('"') for p in s.split("\t")]
                    if parts[0] == "!Sample_characteristics_ch1":
                        char_rows.append(parts[1:])
                    elif parts[0] in ("!Sample_geo_accession", "!Sample_title", "!Sample_source_name_ch1"):
                        sample_cols[parts[0]] = parts[1:]
            else:
                data_lines.append(s)
    gsms = sample_cols.get("!Sample_geo_accession", [])
    n = len(gsms)
    meta_df = pd.DataFrame([{
        "gsm": gsms[i], "gse": gse,
        "title": sample_cols.get("!Sample_title", [""]*n)[i],
        "source": sample_cols.get("!Sample_source_name_ch1", [""]*n)[i],
        "chars": " | ".join(r[i] for r in char_rows if i < len(r) and r[i])
    } for i in range(n)]).set_index("gsm")
    raw_df = pd.read_csv(io.StringIO("\n".join(data_lines)), sep="\t", index_col=0)
    raw_df.index = raw_df.index.astype(str).str.strip('"')
    raw_df.columns = [c.strip('"') for c in raw_df.columns]
    raw_df = raw_df.apply(pd.to_numeric, errors="coerce")
    if np.nanpercentile(raw_df.values, 99) > 50:
        raw_df = np.log2(raw_df.clip(lower=1.0))
    return meta_df, raw_df

def collapse_probes_unified(probe_dfs, p2g_map):
    shared_p = sorted(set.intersection(*[set(d.index) for d in probe_dfs]) & set(p2g_map.keys()))
    score_sum = np.zeros(len(shared_p), dtype=float)
    for d in probe_dfs:
        m = d.loc[shared_p].mean(axis=1).values
        r = stats.rankdata(np.nan_to_num(m, nan=-1e9))
        score_sum += r / len(shared_p)
    best_df = pd.DataFrame({"probe": shared_p, "sym": [p2g_map[p] for p in shared_p], "score": score_sum})
    best_probes = best_df.sort_values("score", ascending=False).drop_duplicates("sym")
    probe_list = best_probes["probe"].tolist()
    sym_list   = best_probes["sym"].tolist()
    cmap = dict(zip(sym_list, probe_list))
    out_dfs = []
    for d in probe_dfs:
        sub = d.loc[probe_list].copy()
        sub.index = sym_list
        out_dfs.append(sub)
    return out_dfs, cmap

# Load exact same 11 GPL570 studies as 15d so canonical probe map is 100% bit-identical!
raw_ma_dir = os.path.join(PROJ, "data", "raw", "microarray_gpl570")
gpl_sources = [
    ("GSE171739", os.path.join(raw_ma_dir, "GSE171739_series_matrix.txt.gz")),
    ("GSE9656",   os.path.join(raw_ma_dir, "GSE9656-GPL570_series_matrix.txt.gz")),
    ("GSE25638",  os.path.join(raw_ma_dir, "GSE25638_series_matrix.txt.gz")),
    ("GSE13314",  os.path.join(raw_ma_dir, "GSE13314_series_matrix.txt.gz")),
    ("GSE39577",  os.path.join(raw_ma_dir, "GSE39577_series_matrix.txt.gz")),
    ("GSE35348",  os.path.join(raw_ma_dir, "GSE35348_series_matrix.txt.gz")),
    ("GSE146814", os.path.join(raw_ma_dir, "GSE146814_series_matrix.txt.gz")),
    ("GSE50006",  os.path.join(CLLD, "GSE50006_series_matrix.txt.gz")),
    ("GSE22762",  os.path.join(CLLD, "GSE22762-GPL570_series_matrix.txt.gz")),
    ("GSE39671",  os.path.join(CLLD, "GSE39671_series_matrix.txt.gz")),
    ("GSE31048",  os.path.join(CLLD, "GSE31048_series_matrix.txt.gz")),
]
gpl_metas, gpl_probes = {}, []
gpl_names = []
for gse, fp in gpl_sources:
    if os.path.exists(fp) and os.path.getsize(fp) > 100000:
        mdf, pdf = parse_geo_matrix_probes(fp)
        gpl_metas[gse] = mdf
        gpl_probes.append(pdf)
        gpl_names.append(gse)
gpl_gene_list, canonical_probe_map = collapse_probes_unified(gpl_probes, p2g)
gpl_genes = dict(zip(gpl_names, gpl_gene_list))
print(f"  Unified canonical GPL570 probes built across {len(gpl_names)} studies ({len(canonical_probe_map)} genes).", flush=True)

def apply_canonical_probes(probe_df, cmap):
    syms = [s for s, p in cmap.items() if p in probe_df.index]
    probes = [cmap[s] for s in syms]
    sub = probe_df.loc[probes].copy()
    sub.index = syms
    return sub

# ==============================================================================
# 3. PARSE EVERY SURVIVAL COHORT CLEANLY
# ==============================================================================
cohorts = {}  # name -> dict(entity, platform, expr, meta, X15_213, X15_only, probs, endpoints=[...])

# --- Cohort 1: Zenodo 19388891 MALT Bulk RNA-seq (PFS) ---
z_dir = os.path.join(PROJ, "data", "raw", "zenodo_malt_bulk", "bulk_rnaseq")
z_mat = pd.read_csv(os.path.join(z_dir, "bulk_expression_matrix.txt"), sep=r"\s+")
z_mat.index = z_mat.index.astype(str).str.upper(); z_mat = z_mat.groupby(z_mat.index).mean()
z_log = np.log2(z_mat.clip(lower=0.0) + 1.0)
z_meta = pd.read_csv(os.path.join(z_dir, "bulk_clinical_metadata.txt"), sep="\t").set_index("Bulk_RNA-seq_ID")
z_tum = z_meta[(z_meta["Group"] == "Tumor") & (z_meta.index.isin(z_log.columns))].copy()
z_tum["PFS_years"] = pd.to_numeric(z_tum["PFS_time"], errors="coerce") / 12.0  # months -> years
z_tum["PFS_event"] = pd.to_numeric(z_tum["Progression_status"], errors="coerce")
z_tum["BIRC3_MALT1_pos"] = (z_tum["BIRC3_MALT_fusion"] == "Pos").astype(float)
z_tum.loc[z_tum["BIRC3_MALT_fusion"].isna(), "BIRC3_MALT1_pos"] = np.nan
z_tum["TNFAIP3_mut"] = (z_tum["TNFAIP3_mutation"] == "Pos").astype(float)
z_tum.loc[z_tum["TNFAIP3_mutation"].isna(), "TNFAIP3_mut"] = np.nan
z_tum["Stage_High"] = z_tum["Ann_Arbor_stage"].map({"I": 0.0, "II": 0.0, "III": 1.0, "IV": 1.0})
z_tum["Age_num"] = pd.to_numeric(z_tum["Age"], errors="coerce")
z_tum["Male"] = (z_tum["Sex"].astype(str).str.upper().str.startswith("M")).astype(float)
zp, zx213, zx15 = predict_locked_probs(z_log[z_tum.index])
cohorts["Zenodo_MALT"] = {
    "entity": "MALT/MZL", "platform": "Bulk_RNAseq", "meta": z_tum.join(zp),
    "X15_213": zx213, "X15_only": zx15, "probs": zp,
    "endpoints": [("PFS", "PFS_years", "PFS_event")]
}

# --- Cohort 2: PACE BloodCancerMultiOmics2017 CLL Bulk RNA-seq (TTFT/TTNT & OS) ---
pace_cnt = pd.read_csv(os.path.join(WP8D, "PACE_dds_counts.tsv.gz"), sep="\t", index_col=0)
pace_gm  = pd.read_csv(os.path.join(WP8D, "PACE_dds_gene_meta.csv")).set_index("gene_id")
pace_cd  = pd.read_csv(os.path.join(WP8D, "PACE_dds_colData.csv"))
pace_pm  = pd.read_csv(os.path.join(WP8D, "PACE_patmeta.csv")).set_index("PatID")
pace_mut = pd.read_csv(os.path.join(WP8D, "PACE_mutCOM_binary.csv")).set_index("PatID")
pace_cd["SampleID"] = pace_cd["SampleID"].astype(str)
pace_cnt.columns = [pace_cd.set_index("SampleID")["PatID"].to_dict().get(str(c), str(c)) for c in pace_cnt.columns]
pace_cnt = pace_cnt.loc[:, ~pace_cnt.columns.duplicated()]
syms = pace_gm.reindex(pace_cnt.index)["symbol"].fillna("").astype(str).str.strip().str.upper()
pace_cnt_s = pace_cnt.loc[syms != ""].copy(); pace_cnt_s.index = syms.loc[syms != ""].values
pace_cnt_s = pace_cnt_s.groupby(pace_cnt_s.index).sum()
pace_cnt_s = pace_cnt_s.loc[(pace_cnt_s > 5).sum(axis=1) >= 10]
pace_logcpm = np.log2(pace_cnt_s.div(pace_cnt_s.sum(axis=0), axis=1)*1e6 + 1.0)
pm_sub = pace_pm.reindex(pace_logcpm.columns).copy()
pm_sub["TTFT_years"] = pd.to_numeric(pm_sub["T5"], errors="coerce")
pm_sub["TTFT_event"] = pm_sub["treatedAfter"].map({True: 1.0, False: 0.0, "TRUE": 1.0, "FALSE": 0.0})
pm_sub["OS_years"]   = pd.to_numeric(pm_sub["T6"], errors="coerce")
pm_sub["OS_event"]   = pm_sub["died"].map({True: 1.0, False: 0.0, "TRUE": 1.0, "FALSE": 0.0})
pm_sub["IGHV_U"]     = pm_sub["IGHV"].map({"U": 1.0, "M": 0.0})
pm_sub["PriorTx"]    = pm_sub["IC50beforeTreatment"].map({True: 1.0, False: 0.0, "TRUE": 1.0, "FALSE": 0.0})
pm_sub["Age_num"]    = pd.to_numeric(pm_sub["Age4Main"], errors="coerce")
pm_sub["Male"]       = (pm_sub["Gender"].astype(str).str.upper() == "M").astype(float)
for drv in ["TP53", "MYD88", "NOTCH1", "SF3B1", "ATM", "del17p", "trisomy12"]:
    if drv in pace_mut.columns:
        pm_sub[f"mut_{drv}"] = pd.to_numeric(pace_mut[drv].reindex(pm_sub.index), errors="coerce")
pp, px213, px15 = predict_locked_probs(pace_logcpm)
cohorts["PACE_CLL"] = {
    "entity": "CLL", "platform": "Bulk_RNAseq", "meta": pm_sub.join(pp),
    "X15_213": px213, "X15_only": px15, "probs": pp,
    "endpoints": [("TTFT", "TTFT_years", "TTFT_event"), ("OS", "OS_years", "OS_event")]
}

# Calibrate 40-gene IGHV-U surrogate from DNA-confirmed PACE CLL for GSE39671 & GSE22762 subgroup analyses
p_igh_ids = pm_sub.index[pm_sub["IGHV_U"].notna()]
sh_pg = sorted(set(pace_logcpm.index) & set(gpl_genes["GSE39671"].index))
p_rz_ig = blom_rank_z_cols(pace_logcpm.loc[sh_pg, p_igh_ids])
y_ig = pm_sub.loc[p_igh_ids, "IGHV_U"].astype(int).values
t_ig = np.abs(stats.ttest_ind(p_rz_ig.values[:, y_ig == 1], p_rz_ig.values[:, y_ig == 0], axis=1, equal_var=False)[0])
ighv_top40 = p_rz_ig.index[np.argsort(np.nan_to_num(t_ig))[-40:]].tolist()
ighv_clf = LogisticRegression(C=0.1, max_iter=1000).fit(p_rz_ig.loc[ighv_top40].T.values, y_ig)

# --- Cohort 3: GSE39671 GPL570 Untreated CLL (TTFT, 100% Held-Out from 15G Discovery) ---
m39 = gpl_metas["GSE39671"].copy()
def extract_num(s, pat):
    m = re.search(pat, str(s), flags=re.I)
    return float(m.group(1)) if m else np.nan
m39["TTFT_years"] = m39["chars"].apply(lambda s: extract_num(s, r"sampling time to first treatment \(years\):\s*([0-9\.eE+-]+)"))
m39["TTFT_event"] = m39["chars"].apply(lambda s: extract_num(s, r"treatment event \(1: yes, 0: no\):\s*([01])"))
g39_rz_full = blom_rank_z_cols(gpl_genes["GSE39671"].loc[sh_pg])
m39["IGHV_U_surr"] = (ighv_clf.predict_proba(g39_rz_full.loc[ighv_top40].T.values)[:, 1] >= 0.5).astype(float)
p39, x39_213, x39_15 = predict_locked_probs(gpl_genes["GSE39671"])
cohorts["GSE39671_CLL"] = {
    "entity": "CLL", "platform": "GPL570", "meta": m39.join(p39),
    "X15_213": x39_213, "X15_only": x39_15, "probs": p39,
    "endpoints": [("TTFT", "TTFT_years", "TTFT_event")]
}

# --- Cohort 4: GSE22762 GPL570 CLL (OS & TTFT) ---
m22 = gpl_metas["GSE22762"].copy()
m22["OS_years"]   = m22["chars"].apply(lambda s: extract_num(s, r"overall survival \(days\):\s*([0-9\.eE+-]+)")) / 365.25
m22["OS_event"]   = m22["chars"].apply(lambda s: extract_num(s, r"life status \(censoring day\):\s*([01])"))
m22["TTFT_years"] = m22["chars"].apply(lambda s: extract_num(s, r"time to treatment \(days\):\s*([0-9\.eE+-]+)")) / 365.25
m22["TTFT_event"] = m22["chars"].apply(lambda s: extract_num(s, r"treatment status \(censoring day\):\s*([01])"))
g22_rz_full = blom_rank_z_cols(gpl_genes["GSE22762"].loc[sh_pg])
m22["IGHV_U_surr"] = (ighv_clf.predict_proba(g22_rz_full.loc[ighv_top40].T.values)[:, 1] >= 0.5).astype(float)
p22, x22_213, x22_15 = predict_locked_probs(gpl_genes["GSE22762"])
cohorts["GSE22762_CLL"] = {
    "entity": "CLL", "platform": "GPL570", "meta": m22.join(p22),
    "X15_213": x22_213, "X15_only": x22_15, "probs": p22,
    "endpoints": [("OS", "OS_years", "OS_event"), ("TTFT", "TTFT_years", "TTFT_event")]
}

# --- Cohort 5: Schmitz NEJM 2018 DLBCL Bulk RNA-seq (OS & PFS; 213/213 genes with HGNC alias map!) ---
t1 = pd.read_csv(os.path.join(DLBCL_DIR, "tableS1_classifier_merged.tsv"), sep="\t")
wcol = [c for c in t1.columns if "Wright" in c][0]
t1["LymphGen_Wright"] = t1[wcol].fillna("Other").astype(str).str.strip()
t1_idx = t1.set_index("ID")
gsm_drv = pd.read_csv(os.path.join(DLBCL_DIR, "gsm__DLBCL.699.163drivers.Sep_23_2022.tsv"), sep="\t", index_col=0).drop(columns=["classifier_name"], errors="ignore").apply(pd.to_numeric, errors="coerce")
for drv in ["MYD88.L265P", "CD79B", "TP53", "PRDM1"]:
    if drv in gsm_drv.index:
        t1_idx[f"mut_{drv}"] = (gsm_drv.loc[drv].reindex(t1_idx.index).fillna(0) > 0).astype(int)

sch_raw = pd.read_csv(os.path.join(DLBCL_DIR, "Schmitz2018_RNAseq_gene_expression_562.txt"), sep="\t", low_memory=False)
sch_expr = sch_raw.dropna(subset=["Gene"]).drop(columns=["Accession", "Gene_ID"], errors="ignore")
sch_expr["Gene"] = sch_expr["Gene"].astype(str).str.strip().str.upper()
# Map exact legacy HGNC aliases -> modern HGNC symbols (verified 9/9 = 213/213!)
SCH_ALIAS = {
    "IL8": "CXCL8", "MLL2": "KMT2D", "ARMET": "MANF", "FRAP1": "MTOR",
    "MGC29506": "MZB1", "PKM2": "PKM", "KIAA1303": "RPTOR",
    "MAP3K7IP2": "TAB2", "MAP3K7IP3": "TAB3"
}
sch_expr["Gene"] = sch_expr["Gene"].replace(SCH_ALIAS)
sch_expr = sch_expr.groupby("Gene").mean(numeric_only=True)
assert all(g in sch_expr.index for g in cand_panel), "Schmitz missing candidate genes!"
sch_ids = [i for i in t1_idx.index if i in sch_expr.columns]
sch_meta = t1_idx.loc[sch_ids].copy()
sch_meta["OS_years"]  = pd.to_numeric(sch_meta["OS.time"], errors="coerce")
sch_meta["OS_event"]  = pd.to_numeric(sch_meta["OS.status (1=dead)"], errors="coerce")
sch_meta["PFS_years"] = pd.to_numeric(sch_meta["PFS-years"], errors="coerce")
sch_meta["PFS_event"] = pd.to_numeric(sch_meta["PFS_STAT"], errors="coerce")
sch_meta["IPI_num"]   = pd.to_numeric(sch_meta["IPI"], errors="coerce")
sch_meta["IPI_High"]  = (sch_meta["IPI_num"] >= 3).astype(float)
sch_meta.loc[sch_meta["IPI_num"].isna(), "IPI_High"] = np.nan
sch_meta["COO_ABC"]   = sch_meta["COO"].map({"ABC": 1.0, "GCB": 0.0, "Unclass": 0.0})
sch_meta["MCD_any"]   = sch_meta["LymphGen_Wright"].str.contains("MCD", case=False, na=False).astype(float)
sch_meta["Age_num"]   = pd.to_numeric(sch_meta["Age-at first diagnosis"], errors="coerce")
psch, xsch_213, xsch_15 = predict_locked_probs(sch_expr[sch_ids])
cohorts["Schmitz_DLBCL"] = {
    "entity": "DLBCL", "platform": "Bulk_RNAseq", "meta": sch_meta.join(psch),
    "X15_213": xsch_213, "X15_only": xsch_15, "probs": psch,
    "endpoints": [("OS", "OS_years", "OS_event"), ("PFS", "PFS_years", "PFS_event")]
}

# --- Cohort 6: Lenz NEJM 2008 GSE10846 GPL570 DLBCL (OS, n=414, 15/15 genes) if downloaded ---
g108_path = os.path.join(DLBCL_DIR, "GSE10846_series_matrix.txt.gz")
if os.path.exists(g108_path) and os.path.getsize(g108_path) > 45_000_000:
    print("  Loading GSE10846 (Lenz NEJM 2008 GPL570 DLBCL, n~414)...", flush=True)
    m108, p108_raw = parse_geo_matrix_probes(g108_path)
    g108_expr = apply_canonical_probes(p108_raw, canonical_probe_map)
    # Parse clinical fields from GSE10846 characteristics
    def parse_108_status(s):
        m = re.search(r"follow up status:\s*([^|]+)", str(s), flags=re.I)
        if not m: return np.nan
        v = m.group(1).strip().upper()
        if "DEAD" in v: return 1.0
        if "ALIVE" in v: return 0.0
        return np.nan
    m108["OS_years"] = m108["chars"].apply(lambda s: extract_num(s, r"follow up years:\s*([0-9\.eE+-]+)"))
    m108["OS_event"] = m108["chars"].apply(parse_108_status)
    m108["Age_num"]  = m108["chars"].apply(lambda s: extract_num(s, r"age:\s*([0-9\.eE+-]+)"))
    m108["Stage_num"] = m108["chars"].apply(lambda s: extract_num(s, r"stage:\s*([0-9]+)"))
    m108["ECOG_num"]  = m108["chars"].apply(lambda s: extract_num(s, r"ecog performance status:\s*([0-9]+)"))
    m108["LDH_ratio"] = m108["chars"].apply(lambda s: extract_num(s, r"ldh ratio:\s*([0-9\.eE+-]+)"))
    m108["Extranodal"] = m108["chars"].apply(lambda s: extract_num(s, r"number of extranodal sites:\s*([0-9]+)"))
    # Compute exact IPI (0-5) when all 5 components available
    ipi_parts = pd.DataFrame({
        "age": (m108["Age_num"] > 60).astype(float),
        "stg": (m108["Stage_num"] >= 3).astype(float),
        "ecog": (m108["ECOG_num"] >= 2).astype(float),
        "ldh": (m108["LDH_ratio"] > 1.0).astype(float),
        "ext": (m108["Extranodal"] >= 2).astype(float),
    }, index=m108.index)
    for col_src, col_p in [("Age_num","age"),("Stage_num","stg"),("ECOG_num","ecog"),("LDH_ratio","ldh"),("Extranodal","ext")]:
        ipi_parts.loc[m108[col_src].isna(), col_p] = np.nan
    m108["IPI_num"] = ipi_parts.sum(axis=1, min_count=5)
    m108["IPI_High"] = (m108["IPI_num"] >= 3).astype(float)
    m108.loc[m108["IPI_num"].isna(), "IPI_High"] = np.nan
    def parse_108_coo(s):
        m = re.search(r"final microarray diagnosis:\s*([^|]+)", str(s), flags=re.I)
        if not m: return np.nan
        st = m.group(1).strip().upper()
        if "ABC" in st: return 1.0
        if "GCB" in st or "UNCLASSIFIED" in st: return 0.0
        return np.nan
    def parse_108_rchop(s):
        m = re.search(r"chemotherapy:\s*([^|]+)", str(s), flags=re.I)
        if not m: return np.nan
        st = m.group(1).strip().upper()
        if "R-CHOP" in st or "RITUXIMAB" in st: return 1.0
        if "CHOP" in st: return 0.0
        return np.nan
    m108["COO_ABC"] = m108["chars"].apply(parse_108_coo)
    m108["RCHOP"]   = m108["chars"].apply(parse_108_rchop)
    p108, x108_213, x108_15 = predict_locked_probs(g108_expr)
    cohorts["GSE10846_DLBCL"] = {
        "entity": "DLBCL", "platform": "GPL570", "meta": m108.join(p108),
        "X15_213": x108_213, "X15_only": x108_15, "probs": p108,
        "endpoints": [("OS", "OS_years", "OS_event")]
    }
else:
    print("  [Note] GSE10846_series_matrix.txt.gz not yet complete; running without GSE10846.", flush=True)

# --- Cohort 7: Chapuy Nat Med 2018 GSE98588 (6/15 shared genes partial sensitivity cohort) ---
gp98 = os.path.join(DLBCL_DIR, "GSE98588_series_matrix.txt.gz")
sc98, dl98, in_t = {}, [], False
with gzip.open(gp98, "rt", encoding="utf-8", errors="replace") as f:
    for line in f:
        s = line.rstrip("\r\n")
        if s.startswith("!series_matrix_table_begin"): in_t = True; continue
        if s.startswith("!series_matrix_table_end"): break
        if not in_t:
            if s.startswith("!Sample_geo_accession") or s.startswith("!Sample_title"):
                parts = [p.strip('"') for p in s.split("\t")]
                sc98[parts[0]] = parts[1:]
        else:
            dl98.append(s)
hdr98 = [h.strip('"') for h in dl98[0].split("\t")]
idx98, rows98 = [], []
for dl in dl98[1:]:
    p = dl.split("\t")
    if len(p) == len(hdr98):
        idx98.append(p[0].strip('"').replace("_at", ""))
        rows98.append(p[1:])
e98 = pd.DataFrame(rows98, index=idx98, columns=hdr98[1:]).apply(pd.to_numeric, errors="coerce")
if np.nanpercentile(e98.values, 99) > 50:
    e98 = np.log2(e98.clip(lower=1.0))
e2s = pd.read_csv(os.path.join(META, "gse98588_ensg2symbol.tsv"), sep="\t").set_index("ensg")["symbol"].astype(str).str.upper().to_dict()
e98_m = e98.loc[[g for g in e98.index if g in e2s]].copy()
e98_m["__sym__"] = [e2s[g] for g in e98_m.index]
e98_gene = e98_m.groupby("__sym__").mean()
chap_t1 = t1[t1["Cohort"] == "Chapuy et al."].copy()
chap_lookup = {}
for _, r in chap_t1.iterrows():
    for k in [str(r["ID"]), str(r["MatchID"]), str(r["ID"]).replace("_NULLPAIR", ""), str(r["MatchID"]).replace("-", "_")]:
        chap_lookup[k.upper()] = r
m98_rows = []
for gsm_id, ttl in zip(sc98["!Sample_geo_accession"], sc98["!Sample_title"]):
    rec = chap_lookup.get(ttl.upper())
    if rec is None: rec = chap_lookup.get(ttl.replace("-", "_").upper())
    if rec is not None:
        cid = rec["ID"]
        orig_c = rec.get("OriginalCluster [chapuy et al Nature Med 2018]", np.nan)
        pred_c = rec.get("PredictedCluster", np.nan)
        clust = f"C{int(orig_c)}" if pd.notna(orig_c) else (f"C{int(pred_c)}" if pd.notna(pred_c) else "C_NA")
        m98_rows.append({
            "gsm": gsm_id, "chapuy_id": cid, "DLBclass": clust,
            "COO_ABC": 1.0 if rec["COO"] == "ABC" else (0.0 if rec["COO"] in ("GCB", "Unclass") else np.nan),
            "IPI_num": pd.to_numeric(rec["IPI"], errors="coerce"),
            "OS_years": pd.to_numeric(rec["OS.time"], errors="coerce"),
            "OS_event": pd.to_numeric(rec["OS.status (1=dead)"], errors="coerce"),
            "PFS_years": pd.to_numeric(rec["PFS-years"], errors="coerce"),
            "PFS_event": pd.to_numeric(rec["PFS_STAT"], errors="coerce"),
            "mut_MYD88.L265P": float(t1_idx.loc[cid, "mut_MYD88.L265P"]) if cid in t1_idx.index else np.nan,
        })
m98 = pd.DataFrame(m98_rows).set_index("gsm")
g15_in_98 = [g for g in GENES_15 if g in e98_gene.index]
rz98_all = blom_rank_z_cols(e98_gene[m98.index])
x98_sub = rz98_all.loc[g15_in_98].T

# Print cohort inventory summary
inv_rows = []
for cname, cd in cohorts.items():
    for ep_name, tcol, ecol in cd["endpoints"]:
        sub = cd["meta"][[tcol, ecol]].dropna()
        sub = sub[sub[tcol] > 0]
        inv_rows.append({
            "Cohort": cname, "Entity": cd["entity"], "Platform": cd["platform"],
            "Endpoint": ep_name, "n_valid": len(sub), "n_events": int(sub[ecol].sum()),
            "Event_Rate_pct": round(100.0 * sub[ecol].mean(), 1),
            "Median_FollowUp_yr": round(float(sub[tcol].median()), 2),
            "Genes_15_Present": 15
        })
for ep_name, tcol, ecol in [("OS", "OS_years", "OS_event"), ("PFS", "PFS_years", "PFS_event")]:
    sub = m98[[tcol, ecol]].dropna(); sub = sub[sub[tcol] > 0]
    inv_rows.append({
        "Cohort": "Chapuy_GSE98588_Partial6G", "Entity": "DLBCL", "Platform": "BrainArray_ENSG",
        "Endpoint": ep_name, "n_valid": len(sub), "n_events": int(sub[ecol].sum()),
        "Event_Rate_pct": round(100.0 * sub[ecol].mean(), 1),
        "Median_FollowUp_yr": round(float(sub[tcol].median()), 2),
        "Genes_15_Present": len(g15_in_98)
    })
inv_df = pd.DataFrame(inv_rows)
inv_df.to_csv(os.path.join(OUT, "P0_Survival_Cohort_Inventory.csv"), index=False)
print("\nSurvival Cohort Inventory:")
print(inv_df.to_string(index=False), flush=True)

# ==============================================================================
# P1. LOCKED 15-GENE DIAGNOSTIC PROBABILITIES (P_WM, P_MZL, P_CLL) SURVIVAL TEST
#     (ZERO survival fitting -> zero overfitting!)
# ==============================================================================
print("\n=== P1. Locked 15-Gene Diagnostic Probabilities vs Clinical Survival (Zero Survival Overfitting) ===", flush=True)
p1_rows = []
for cname, cd in cohorts.items():
    mdf = cd["meta"].copy()
    for ep_name, tcol, ecol in cd["endpoints"]:
        for pcol in ["P_WM", "P_MZL", "P_CLL", "LogOdds_WM_vs_MZL", "LogOdds_WM_vs_CLL"]:
            sub = mdf[[tcol, ecol, pcol]].dropna()
            sub = sub[sub[tcol] > 0].copy()
            if len(sub) < 20 or sub[ecol].sum() < 5 or sub[pcol].std() < 1e-6:
                continue
            sub["z_pred"] = (sub[pcol] - sub[pcol].mean()) / sub[pcol].std(ddof=1)
            out_cox = fit_cox_phreg(sub, tcol, ecol, ["z_pred"])
            if out_cox is None:
                continue
            r0 = out_cox[0].iloc[0]
            hi = (sub[pcol] >= sub[pcol].median()).astype(int)
            chi2_lr, p_lr = logrank_2group(sub[tcol], sub[ecol], hi)
            p1_rows.append({
                "Cohort": cname, "Entity": cd["entity"], "Endpoint": ep_name,
                "Predictor": pcol, "n": int(r0["n"]), "events": int(r0["events"]),
                "HR_per_SD": r0["HR"], "HR_lo95": r0["HR_lo95"], "HR_hi95": r0["HR_hi95"],
                "Cox_p": r0["p_val"], "C_index": r0["model_C_index"],
                "MedianSplit_LogRank_p": p_lr
            })
p1_df = pd.DataFrame(p1_rows).sort_values("Cox_p")
p1_df.to_csv(os.path.join(OUT, "P1_Locked_Diagnostic_Probs_Survival.csv"), index=False)
print("Top P1 Associations (Locked Diagnostic Probs, p < 0.10):")
print(p1_df[p1_df["Cox_p"] < 0.10][["Cohort", "Endpoint", "Predictor", "n", "events", "HR_per_SD", "HR_lo95", "HR_hi95", "Cox_p", "C_index", "MedianSplit_LogRank_p"]].round(4).to_string(index=False), flush=True)

# ==============================================================================
# P2. PER-GENE UNIVARIATE COX PH SCREEN + DERSIMONIAN-LAIRD META-ANALYSIS
# ==============================================================================
print("\n=== P2. Per-Gene Univariate Cox PH Screen (All 15 Genes) & Cross-Cohort Meta-Analysis ===", flush=True)
p2_rows = []
for cname, cd in cohorts.items():
    mdf = cd["meta"]
    X15 = cd["X15_213"]
    for ep_name, tcol, ecol in cd["endpoints"]:
        for g in GENES_15:
            df_g = pd.DataFrame({tcol: mdf[tcol], ecol: mdf[ecol], "g": X15[g]}).dropna()
            df_g = df_g[df_g[tcol] > 0]
            if len(df_g) < 20 or df_g[ecol].sum() < 5:
                continue
            df_g["g_z"] = (df_g["g"] - df_g["g"].mean()) / (df_g["g"].std(ddof=1) + 1e-12)
            out_cox = fit_cox_phreg(df_g, tcol, ecol, ["g_z"])
            if out_cox is None: continue
            r0 = out_cox[0].iloc[0]
            p2_rows.append({
                "Cohort": cname, "Entity": cd["entity"], "Platform": cd["platform"],
                "Endpoint": ep_name, "Cohort_EP": f"{cname}_{ep_name}", "Gene": g,
                "n": int(r0["n"]), "events": int(r0["events"]),
                "coef": r0["coef"], "se": r0["se"],
                "HR": r0["HR"], "HR_lo95": r0["HR_lo95"], "HR_hi95": r0["HR_hi95"],
                "z": r0["z"], "p_val": r0["p_val"], "C_index": r0["model_C_index"]
            })

# Also add Chapuy GSE98588 for its 6 present genes!
for ep_name, tcol, ecol in [("OS", "OS_years", "OS_event"), ("PFS", "PFS_years", "PFS_event")]:
    for g in g15_in_98:
        df_g = pd.DataFrame({tcol: m98[tcol], ecol: m98[ecol], "g": x98_sub[g]}).dropna()
        df_g = df_g[df_g[tcol] > 0]
        if len(df_g) < 20 or df_g[ecol].sum() < 5: continue
        df_g["g_z"] = (df_g["g"] - df_g["g"].mean()) / (df_g["g"].std(ddof=1) + 1e-12)
        out_cox = fit_cox_phreg(df_g, tcol, ecol, ["g_z"])
        if out_cox is None: continue
        r0 = out_cox[0].iloc[0]
        p2_rows.append({
            "Cohort": "Chapuy_GSE98588", "Entity": "DLBCL", "Platform": "BrainArray_ENSG",
            "Endpoint": ep_name, "Cohort_EP": f"Chapuy_GSE98588_{ep_name}", "Gene": g,
            "n": int(r0["n"]), "events": int(r0["events"]),
            "coef": r0["coef"], "se": r0["se"],
            "HR": r0["HR"], "HR_lo95": r0["HR_lo95"], "HR_hi95": r0["HR_hi95"],
            "z": r0["z"], "p_val": r0["p_val"], "C_index": r0["model_C_index"]
        })

p2_df = pd.DataFrame(p2_rows)
# BH-FDR within each Cohort_EP
p2_df["FDR"] = np.nan
for cep, grp in p2_df.groupby("Cohort_EP"):
    p2_df.loc[grp.index, "FDR"] = multipletests(grp["p_val"].values, method="fdr_bh")[1]
p2_df.to_csv(os.path.join(OUT, "P2_PerGene_Univariate_Cox_AllCohorts.csv"), index=False)

# Print per-cohort top significant genes (p < 0.05)
print("\nSignificant Single-Gene Univariate Cox Hits (p < 0.05) across Cohorts:")
sig_hits = p2_df[p2_df["p_val"] < 0.05].sort_values(["Cohort_EP", "p_val"])
print(sig_hits[["Cohort_EP", "Gene", "n", "events", "HR", "HR_lo95", "HR_hi95", "p_val", "FDR", "C_index"]].round(4).to_string(index=False), flush=True)

# Cross-cohort Random-Effects Meta-Analysis (ZERO patient overlap in each meta group!)
meta_groups = {
    "CLL_TTFT_3Cohorts": ["GSE39671_CLL_TTFT", "GSE22762_CLL_TTFT", "PACE_CLL_TTFT"],
    "CLL_OS_2Cohorts":   ["GSE22762_CLL_OS", "PACE_CLL_OS"],
    "DLBCL_OS_All":      [c for c in ["Schmitz_DLBCL_OS", "GSE10846_DLBCL_OS", "Chapuy_GSE98588_OS"] if c in set(p2_df["Cohort_EP"])],
    "Pan_BNHL_Primary_NoOverlap": [c for c in ["Zenodo_MALT_PFS", "GSE39671_CLL_TTFT", "GSE22762_CLL_OS", "PACE_CLL_OS", "Schmitz_DLBCL_OS", "GSE10846_DLBCL_OS"] if c in set(p2_df["Cohort_EP"])],
}
meta_rows = []
for mg_name, ceps in meta_groups.items():
    sub_m = p2_df[p2_df["Cohort_EP"].isin(ceps)]
    for g in GENES_15:
        sg = sub_m[sub_m["Gene"] == g]
        res_m = dersimonian_laird_meta(sg["coef"].values, sg["se"].values)
        res_m["Meta_Group"] = mg_name
        res_m["Gene"] = g
        res_m["Direction_Concordance"] = f"{int((sg['coef'] > 0).sum())}+/{int((sg['coef'] < 0).sum())}-"
        meta_rows.append(res_m)
meta_df = pd.DataFrame(meta_rows)
meta_df["FDR"] = np.nan
for mg, grp in meta_df.groupby("Meta_Group"):
    valid = grp["p_val"].notna()
    if valid.sum() > 0:
        meta_df.loc[grp.index[valid], "FDR"] = multipletests(grp.loc[valid, "p_val"].values, method="fdr_bh")[1]
meta_df.to_csv(os.path.join(OUT, "P2_CrossCohort_MetaAnalysis_15Genes.csv"), index=False)

print("\nCross-Cohort DerSimonian-Laird Meta-Analysis (p < 0.05):")
m_sig = meta_df[meta_df["p_val"] < 0.05].sort_values(["Meta_Group", "p_val"])
print(m_sig[["Meta_Group", "Gene", "k", "HR", "HR_lo95", "HR_hi95", "p_val", "FDR", "I2", "Direction_Concordance"]].round(4).to_string(index=False), flush=True)

# ==============================================================================
# P3. LEAK-FREE EXTERNAL VALIDATION OF 15-GENE PROGNOSTIC RISK SCORES (15G-PRS)
# ==============================================================================
print("\n=== P3. Leak-Free External Validation of 15-Gene Prognostic Risk Scores (15G-PRS) ===", flush=True)

def evaluate_prs_cohort(name, entity, platform, ep_name, mdf, tcol, ecol, X_mat, w, mu, sd, train_med, risk_name):
    """Apply locked (w, mu, sd, train_med) strictly out-of-sample and compute Cox HR, C-index + 95% CI, KM Log-Rank."""
    valid_ids = mdf.index[mdf[tcol].notna() & mdf[ecol].notna() & (mdf[tcol] > 0)].intersection(X_mat.index)
    sub_m = mdf.loc[valid_ids].copy()
    X_s = ((X_mat.loc[valid_ids].values - mu) / sd)
    lp = X_s @ w
    sub_m["PRS_raw"] = lp
    # Standardize per SD for comparable HR reporting (using training SD of LP? No, cohort SD is fine for standardized HR, keep raw too!)
    sub_m["PRS_z"] = (lp - np.mean(lp)) / (np.std(lp, ddof=1) + 1e-12)
    # ZERO-LEAKAGE cutoff: training median! Also report cohort median for comparison.
    sub_m["High_TrainMed"] = (lp >= train_med).astype(int)
    sub_m["High_CohMed"]   = (lp >= np.median(lp)).astype(int)
    out_cox = fit_cox_phreg(sub_m, tcol, ecol, ["PRS_z"])
    if out_cox is None:
        return None, sub_m
    r0 = out_cox[0].iloc[0]
    c_obs, c_lo, c_hi = bootstrap_cindex_ci(sub_m[tcol], sub_m[ecol], lp, n_boot=500, seed=42)
    chi2_tr, p_lr_tr = logrank_2group(sub_m[tcol], sub_m[ecol], sub_m["High_TrainMed"])
    chi2_cm, p_lr_cm = logrank_2group(sub_m[tcol], sub_m[ecol], sub_m["High_CohMed"])
    # Binary High vs Low HR (using cohort median & training median)
    hr_tr_res = fit_cox_phreg(sub_m, tcol, ecol, ["High_TrainMed"])
    hr_cm_res = fit_cox_phreg(sub_m, tcol, ecol, ["High_CohMed"])
    row = {
        "Risk_Model": risk_name, "Test_Cohort": name, "Entity": entity, "Platform": platform,
        "Endpoint": ep_name, "n": int(r0["n"]), "events": int(r0["events"]),
        "HR_per_SD": r0["HR"], "HR_lo95": r0["HR_lo95"], "HR_hi95": r0["HR_hi95"],
        "Cox_p": r0["p_val"],
        "C_index": c_obs, "C_lo95": c_lo, "C_hi95": c_hi,
        "TrainMed_nHigh": int(sub_m["High_TrainMed"].sum()),
        "TrainMed_HR": hr_tr_res[0].iloc[0]["HR"] if hr_tr_res is not None else np.nan,
        "TrainMed_LogRank_p": p_lr_tr,
        "CohMed_HR": hr_cm_res[0].iloc[0]["HR"] if hr_cm_res is not None else np.nan,
        "CohMed_LogRank_p": p_lr_cm,
    }
    return row, sub_m

prs_summary_rows = []
prs_weights_rows = []
prs_sample_tables = {}

# --- TRACK A: 15G-CLL-PRS trained STRICTLY on GSE39671 (TTFT, n=130, 67 events) ---
for mode_tag, xkey in [("213RankZ", "X15_213"), ("Standalone15RankZ", "X15_only")]:
    tr_m = cohorts["GSE39671_CLL"]["meta"]
    tr_v = tr_m.index[tr_m["TTFT_years"].notna() & tr_m["TTFT_event"].notna() & (tr_m["TTFT_years"] > 0)]
    X_tr = cohorts["GSE39671_CLL"][xkey].loc[tr_v, GENES_15].values
    t_tr = tr_m.loc[tr_v, "TTFT_years"].values
    e_tr = tr_m.loc[tr_v, "TTFT_event"].astype(int).values
    w_cll, mu_cll, sd_cll, best_a_cll, oof_c_cll, oof_cll, tr_lp_cll = cv_select_ridge_cox(X_tr, t_tr, e_tr)
    tr_med_cll = float(np.median(tr_lp_cll))
    print(f"\n  [15G-CLL-PRS ({mode_tag})] Trained on GSE39671 TTFT (n={len(tr_v)}, ev={e_tr.sum()}): best alpha={best_a_cll}, 5-fold OOF C-index={oof_c_cll:.4f}", flush=True)
    for g, wv in zip(GENES_15, w_cll):
        prs_weights_rows.append({"Model": f"15G_CLL_PRS_{mode_tag}", "Gene": g, "Weight": float(wv), "Train_Alpha": best_a_cll, "Train_OOF_C": oof_c_cll})

    # Record training OOF performance honestly!
    tr_oof_df = tr_m.loc[tr_v, ["TTFT_years", "TTFT_event"]].copy()
    tr_oof_df["PRS_z"] = (oof_cll - oof_cll.mean()) / (oof_cll.std(ddof=1) + 1e-12)
    r_oof = fit_cox_phreg(tr_oof_df, "TTFT_years", "TTFT_event", ["PRS_z"])[0].iloc[0]
    c_oof, clo_oof, chi_oof = bootstrap_cindex_ci(t_tr, e_tr, oof_cll, n_boot=500, seed=42)
    _, p_oof_lr = logrank_2group(t_tr, e_tr, (oof_cll >= np.median(oof_cll)).astype(int))
    prs_summary_rows.append({
        "Risk_Model": f"15G_CLL_PRS_{mode_tag}", "Test_Cohort": "GSE39671_CLL (Train_5Fold_OOF)",
        "Entity": "CLL", "Platform": "GPL570", "Endpoint": "TTFT",
        "n": int(r_oof["n"]), "events": int(r_oof["events"]),
        "HR_per_SD": r_oof["HR"], "HR_lo95": r_oof["HR_lo95"], "HR_hi95": r_oof["HR_hi95"],
        "Cox_p": r_oof["p_val"], "C_index": c_oof, "C_lo95": clo_oof, "C_hi95": chi_oof,
        "TrainMed_nHigh": int((oof_cll >= np.median(oof_cll)).sum()),
        "TrainMed_HR": np.nan, "TrainMed_LogRank_p": p_oof_lr, "CohMed_HR": np.nan, "CohMed_LogRank_p": p_oof_lr
    })

    # Blind external validation across GSE22762 (GPL570), PACE (Bulk RNA-seq), plus cross-entity!
    for cname in ["GSE22762_CLL", "PACE_CLL", "Zenodo_MALT", "Schmitz_DLBCL"] + (["GSE10846_DLBCL"] if "GSE10846_DLBCL" in cohorts else []):
        cd = cohorts[cname]
        for ep_name, tcol, ecol in cd["endpoints"]:
            row, sub_df = evaluate_prs_cohort(cname, cd["entity"], cd["platform"], ep_name, cd["meta"], tcol, ecol, cd[xkey][GENES_15], w_cll, mu_cll, sd_cll, tr_med_cll, f"15G_CLL_PRS_{mode_tag}")
            if row is not None:
                prs_summary_rows.append(row)
                if mode_tag == "213RankZ":
                    prs_sample_tables[f"CLLPRS_{cname}_{ep_name}"] = sub_df
                    # Also check PACE treatment-naive subset and M-CLL / U-CLL subsets!
                    if cname == "PACE_CLL":
                        for sub_lbl, mask in [
                            ("PACE_CLL_UntreatedOnly", cd["meta"]["PriorTx"] == 0),
                            ("PACE_CLL_MCLL_DNA",      cd["meta"]["IGHV_U"] == 0),
                            ("PACE_CLL_UCLL_DNA",      cd["meta"]["IGHV_U"] == 1),
                        ]:
                            sm_ids = cd["meta"].index[mask]
                            r_sub, sdf_sub = evaluate_prs_cohort(sub_lbl, "CLL", "Bulk_RNAseq", ep_name, cd["meta"].loc[sm_ids], tcol, ecol, cd[xkey].loc[sm_ids, GENES_15], w_cll, mu_cll, sd_cll, tr_med_cll, f"15G_CLL_PRS_{mode_tag}")
                            if r_sub is not None:
                                prs_summary_rows.append(r_sub)

# --- TRACK B: 15G-DLBCL-PRS trained STRICTLY on Schmitz Bulk RNA-seq (OS, n=217, 87 deaths) ---
for mode_tag, xkey in [("213RankZ", "X15_213"), ("Standalone15RankZ", "X15_only")]:
    tr_m = cohorts["Schmitz_DLBCL"]["meta"]
    tr_v = tr_m.index[tr_m["OS_years"].notna() & tr_m["OS_event"].notna() & (tr_m["OS_years"] > 0)]
    X_tr = cohorts["Schmitz_DLBCL"][xkey].loc[tr_v, GENES_15].values
    t_tr = tr_m.loc[tr_v, "OS_years"].values
    e_tr = tr_m.loc[tr_v, "OS_event"].astype(int).values
    w_dlb, mu_dlb, sd_dlb, best_a_dlb, oof_c_dlb, oof_dlb, tr_lp_dlb = cv_select_ridge_cox(X_tr, t_tr, e_tr)
    tr_med_dlb = float(np.median(tr_lp_dlb))
    print(f"\n  [15G-DLBCL-PRS ({mode_tag})] Trained on Schmitz OS (n={len(tr_v)}, ev={e_tr.sum()}): best alpha={best_a_dlb}, 5-fold OOF C-index={oof_c_dlb:.4f}", flush=True)
    for g, wv in zip(GENES_15, w_dlb):
        prs_weights_rows.append({"Model": f"15G_DLBCL_PRS_{mode_tag}", "Gene": g, "Weight": float(wv), "Train_Alpha": best_a_dlb, "Train_OOF_C": oof_c_dlb})

    tr_oof_df = tr_m.loc[tr_v, ["OS_years", "OS_event"]].copy()
    tr_oof_df["PRS_z"] = (oof_dlb - oof_dlb.mean()) / (oof_dlb.std(ddof=1) + 1e-12)
    r_oof = fit_cox_phreg(tr_oof_df, "OS_years", "OS_event", ["PRS_z"])[0].iloc[0]
    c_oof, clo_oof, chi_oof = bootstrap_cindex_ci(t_tr, e_tr, oof_dlb, n_boot=500, seed=42)
    _, p_oof_lr = logrank_2group(t_tr, e_tr, (oof_dlb >= np.median(oof_dlb)).astype(int))
    prs_summary_rows.append({
        "Risk_Model": f"15G_DLBCL_PRS_{mode_tag}", "Test_Cohort": "Schmitz_DLBCL (Train_5Fold_OOF)",
        "Entity": "DLBCL", "Platform": "Bulk_RNAseq", "Endpoint": "OS",
        "n": int(r_oof["n"]), "events": int(r_oof["events"]),
        "HR_per_SD": r_oof["HR"], "HR_lo95": r_oof["HR_lo95"], "HR_hi95": r_oof["HR_hi95"],
        "Cox_p": r_oof["p_val"], "C_index": c_oof, "C_lo95": clo_oof, "C_hi95": chi_oof,
        "TrainMed_nHigh": int((oof_dlb >= np.median(oof_dlb)).sum()),
        "TrainMed_HR": np.nan, "TrainMed_LogRank_p": p_oof_lr, "CohMed_HR": np.nan, "CohMed_LogRank_p": p_oof_lr
    })

    # Blind cross-platform validation on GSE10846 (GPL570 All, R-CHOP, CHOP, ABC, GCB) + Schmitz PFS + Zenodo MALT + CLL!
    if "GSE10846_DLBCL" in cohorts:
        cd = cohorts["GSE10846_DLBCL"]
        row, sub_df = evaluate_prs_cohort("GSE10846_DLBCL_All", "DLBCL", "GPL570", "OS", cd["meta"], "OS_years", "OS_event", cd[xkey][GENES_15], w_dlb, mu_dlb, sd_dlb, tr_med_dlb, f"15G_DLBCL_PRS_{mode_tag}")
        if row is not None:
            prs_summary_rows.append(row)
            if mode_tag == "213RankZ":
                prs_sample_tables["DLBCLPRS_GSE10846_OS"] = sub_df
        if mode_tag == "213RankZ":
            for slbl, mask in [
                ("GSE10846_RCHOP", cd["meta"]["RCHOP"] == 1),
                ("GSE10846_CHOP",  cd["meta"]["RCHOP"] == 0),
                ("GSE10846_ABC",   cd["meta"]["COO_ABC"] == 1),
                ("GSE10846_GCB",   cd["meta"]["COO_ABC"] == 0),
            ]:
                sm_ids = cd["meta"].index[mask]
                rs, sdfs = evaluate_prs_cohort(slbl, "DLBCL", "GPL570", "OS", cd["meta"].loc[sm_ids], "OS_years", "OS_event", cd[xkey].loc[sm_ids, GENES_15], w_dlb, mu_dlb, sd_dlb, tr_med_dlb, f"15G_DLBCL_PRS_{mode_tag}")
                if rs is not None:
                    prs_summary_rows.append(rs)
                    prs_sample_tables[f"DLBCLPRS_{slbl}_OS"] = sdfs

    # Also test Schmitz PFS & cross-entity (Zenodo MALT, PACE CLL, GSE22762 CLL)
    for cname in ["Schmitz_DLBCL", "Zenodo_MALT", "PACE_CLL", "GSE22762_CLL"]:
        cd = cohorts[cname]
        for ep_name, tcol, ecol in cd["endpoints"]:
            if cname == "Schmitz_DLBCL" and ep_name == "OS":
                continue  # Already reported via 5-fold OOF above!
            row, sub_df = evaluate_prs_cohort(cname, cd["entity"], cd["platform"], ep_name, cd["meta"], tcol, ecol, cd[xkey][GENES_15], w_dlb, mu_dlb, sd_dlb, tr_med_dlb, f"15G_DLBCL_PRS_{mode_tag}")
            if row is not None:
                prs_summary_rows.append(row)
                if mode_tag == "213RankZ":
                    prs_sample_tables[f"DLBCLPRS_{cname}_{ep_name}"] = sub_df

    # Also test Schmitz MCD/MYD88.L265P subset (using OOF LP so zero leakage!)
    if mode_tag == "213RankZ":
        sch_oof_s = pd.Series(oof_dlb, index=tr_v)
        mcd_ids = tr_v[(tr_m.loc[tr_v, "MCD_any"] == 1) | (tr_m.loc[tr_v, "mut_MYD88.L265P"] == 1)]
        if len(mcd_ids) >= 20:
            sub_mcd = tr_m.loc[mcd_ids, ["OS_years", "OS_event"]].copy()
            lp_m = sch_oof_s.loc[mcd_ids].values
            sub_mcd["PRS_z"] = (lp_m - lp_m.mean()) / (lp_m.std(ddof=1) + 1e-12)
            r_mcd = fit_cox_phreg(sub_mcd, "OS_years", "OS_event", ["PRS_z"])
            if r_mcd is not None:
                rm0 = r_mcd[0].iloc[0]
                c_m, clo_m, chi_m = bootstrap_cindex_ci(sub_mcd["OS_years"], sub_mcd["OS_event"], lp_m, n_boot=500, seed=42)
                _, p_mlr = logrank_2group(sub_mcd["OS_years"], sub_mcd["OS_event"], (lp_m >= np.median(lp_m)).astype(int))
                prs_summary_rows.append({
                    "Risk_Model": "15G_DLBCL_PRS_213RankZ", "Test_Cohort": "Schmitz_MCD_MYD88L265P (OOF)",
                    "Entity": "DLBCL_MCD", "Platform": "Bulk_RNAseq", "Endpoint": "OS",
                    "n": int(rm0["n"]), "events": int(rm0["events"]),
                    "HR_per_SD": rm0["HR"], "HR_lo95": rm0["HR_lo95"], "HR_hi95": rm0["HR_hi95"],
                    "Cox_p": rm0["p_val"], "C_index": c_m, "C_lo95": clo_m, "C_hi95": chi_m,
                    "TrainMed_nHigh": int((lp_m >= np.median(lp_m)).sum()),
                    "TrainMed_HR": np.nan, "TrainMed_LogRank_p": p_mlr, "CohMed_HR": np.nan, "CohMed_LogRank_p": p_mlr
                })

# --- TRACK C: Zenodo MALT PFS (n=88, 13 events) Nested 5-Fold OOF Ridge Cox (15 genes) ---
zm_m = cohorts["Zenodo_MALT"]["meta"]
zm_v = zm_m.index[zm_m["PFS_years"].notna() & zm_m["PFS_event"].notna() & (zm_m["PFS_years"] > 0)]
X_zm = cohorts["Zenodo_MALT"]["X15_213"].loc[zm_v, GENES_15].values
t_zm = zm_m.loc[zm_v, "PFS_years"].values
e_zm = zm_m.loc[zm_v, "PFS_event"].astype(int).values
w_zm, mu_zm, sd_zm, best_a_zm, oof_c_zm, oof_zm, _ = cv_select_ridge_cox(X_zm, t_zm, e_zm, alphas=(1.0, 5.0, 10.0, 25.0, 50.0, 100.0), n_splits=5)
zm_oof_df = zm_m.loc[zm_v].copy()
zm_oof_df["PRS_raw"] = oof_zm
zm_oof_df["PRS_z"] = (oof_zm - oof_zm.mean()) / (oof_zm.std(ddof=1) + 1e-12)
r_zm = fit_cox_phreg(zm_oof_df, "PFS_years", "PFS_event", ["PRS_z"])[0].iloc[0]
c_zm, clo_zm, chi_zm = bootstrap_cindex_ci(t_zm, e_zm, oof_zm, n_boot=500, seed=42)
_, p_zm_lr = logrank_2group(t_zm, e_zm, (oof_zm >= np.median(oof_zm)).astype(int))
prs_summary_rows.append({
    "Risk_Model": "15G_MALT_PRS_NestedOOF", "Test_Cohort": "Zenodo_MALT (5Fold_OOF)",
    "Entity": "MALT/MZL", "Platform": "Bulk_RNAseq", "Endpoint": "PFS",
    "n": int(r_zm["n"]), "events": int(r_zm["events"]),
    "HR_per_SD": r_zm["HR"], "HR_lo95": r_zm["HR_lo95"], "HR_hi95": r_zm["HR_hi95"],
    "Cox_p": r_zm["p_val"], "C_index": c_zm, "C_lo95": clo_zm, "C_hi95": chi_zm,
    "TrainMed_nHigh": int((oof_zm >= np.median(oof_zm)).sum()),
    "TrainMed_HR": np.nan, "TrainMed_LogRank_p": p_zm_lr, "CohMed_HR": np.nan, "CohMed_LogRank_p": p_zm_lr
})
prs_sample_tables["MALTPRS_Zenodo_PFS"] = zm_oof_df

# Also save Schmitz OOF table for multivariable analysis
sch_oof_full = cohorts["Schmitz_DLBCL"]["meta"].loc[cohorts["Schmitz_DLBCL"]["meta"]["OS_years"].notna() & cohorts["Schmitz_DLBCL"]["meta"]["OS_event"].notna() & (cohorts["Schmitz_DLBCL"]["meta"]["OS_years"] > 0)].copy()
tr_m_s = cohorts["Schmitz_DLBCL"]["meta"]
tr_v_s = tr_m_s.index[tr_m_s["OS_years"].notna() & tr_m_s["OS_event"].notna() & (tr_m_s["OS_years"] > 0)]
_, _, _, _, _, oof_sch_213, _ = cv_select_ridge_cox(cohorts["Schmitz_DLBCL"]["X15_213"].loc[tr_v_s, GENES_15].values, tr_m_s.loc[tr_v_s, "OS_years"].values, tr_m_s.loc[tr_v_s, "OS_event"].astype(int).values)
sch_oof_full["PRS_raw"] = oof_sch_213
sch_oof_full["PRS_z"] = (oof_sch_213 - oof_sch_213.mean()) / (oof_sch_213.std(ddof=1) + 1e-12)
prs_sample_tables["DLBCLPRS_Schmitz_OOF_OS"] = sch_oof_full

prs_df = pd.DataFrame(prs_summary_rows)
prs_df.to_csv(os.path.join(OUT, "P3_15G_PRS_External_Validation_Summary.csv"), index=False)
pd.DataFrame(prs_weights_rows).to_csv(os.path.join(OUT, "P3_15G_PRS_Weights.csv"), index=False)

print("\nP3 Summary (15-Gene Prognostic Risk Score External & Cross-Platform Validation):")
print(prs_df[["Risk_Model", "Test_Cohort", "Endpoint", "n", "events", "HR_per_SD", "Cox_p", "C_index", "TrainMed_LogRank_p", "CohMed_LogRank_p"]].round(4).to_string(index=False), flush=True)

# ==============================================================================
# P4. MULTIVARIABLE CLINICAL INDEPENDENCE & INCREMENTAL DELTA C-INDEX
# ==============================================================================
print("\n=== P4. Multivariable Cox PH (Adjusting for Clinical Gold Standards) & Delta C-Index ===", flush=True)
mv_rows = []
dc_rows = []

def run_mv_and_delta_c(tag, df_in, tcol, ecol, prs_col, clin_cols):
    need = [tcol, ecol, prs_col] + list(clin_cols)
    sub = df_in[need].dropna().copy()
    sub = sub[sub[tcol] > 0]
    if len(sub) < 25 or sub[ecol].sum() < 8:
        print(f"  [Skip MV {tag}] n={len(sub)}, ev={int(sub[ecol].sum()) if len(sub)>0 else 0}", flush=True)
        return
    # Standardize continuous covariates (PRS_z, Age_num, IPI_num)
    for col in [prs_col, "Age_num", "IPI_num"]:
        if col in sub.columns and sub[col].std() > 0:
            sub[col] = (sub[col] - sub[col].mean()) / sub[col].std(ddof=1)
    # Fit Clinical-only vs Clinical + PRS
    res_clin = fit_cox_phreg(sub, tcol, ecol, clin_cols)
    res_full = fit_cox_phreg(sub, tcol, ecol, [prs_col] + list(clin_cols))
    if res_clin is None or res_full is None:
        return
    df_full, lp_full, _ = res_full
    df_clin, lp_clin, _ = res_clin
    df_full["Model_Tag"] = tag
    df_full["Endpoint"] = ecol
    mv_rows.append(df_full)
    # Paired bootstrap Delta C-index + Likelihood Ratio test!
    c_b, c_f, d_c, d_lo, d_hi, p_dc = bootstrap_cindex_diff(sub[tcol], sub[ecol], lp_clin, lp_full, n_boot=500, seed=42)
    lr_stat = max(0.0, 2.0 * (float(df_full["loglik"].iloc[0]) - float(df_clin["loglik"].iloc[0])))
    lr_p = float(1.0 - stats.chi2.cdf(lr_stat, df=1))
    prs_row = df_full[df_full["predictor"] == prs_col].iloc[0]
    dc_rows.append({
        "Model_Tag": tag, "n": int(len(sub)), "events": int(sub[ecol].sum()),
        "PRS_Adj_HR": prs_row["HR"], "PRS_Adj_HR_lo95": prs_row["HR_lo95"], "PRS_Adj_HR_hi95": prs_row["HR_hi95"],
        "PRS_Adj_p": prs_row["p_val"],
        "C_Clinical_Only": c_b, "C_Clinical_Plus_15G": c_f,
        "Delta_C": d_c, "Delta_C_lo95": d_lo, "Delta_C_hi95": d_hi,
        "Delta_C_Boot_p": p_dc, "LRT_chi2": lr_stat, "LRT_p": lr_p
    })
    print(f"  [{tag}] n={len(sub)}, ev={int(sub[ecol].sum())} | Adj HR={prs_row['HR']:.2f} ({prs_row['HR_lo95']:.2f}-{prs_row['HR_hi95']:.2f}), p={prs_row['p_val']:.4g} | C: {c_b:.3f} -> {c_f:.3f} (dC={d_c:+.3f}, LRT p={lr_p:.4g})", flush=True)

# 1. PACE CLL TTFT & OS (Blind 15G-CLL-PRS trained on GSE39671 -> DNA IGHV + TP53 + MYD88 + Age + PriorTx!)
if "CLLPRS_PACE_CLL_TTFT" in prs_sample_tables:
    run_mv_and_delta_c("PACE_CLL_TTFT_FullClin", prs_sample_tables["CLLPRS_PACE_CLL_TTFT"],
                       "TTFT_years", "TTFT_event", "PRS_z", ["IGHV_U", "mut_TP53", "mut_MYD88", "Age_num", "PriorTx"])
    run_mv_and_delta_c("PACE_CLL_TTFT_IGHV_TP53", prs_sample_tables["CLLPRS_PACE_CLL_TTFT"],
                       "TTFT_years", "TTFT_event", "PRS_z", ["IGHV_U", "mut_TP53"])
    sub_untr = prs_sample_tables["CLLPRS_PACE_CLL_TTFT"]
    sub_untr = sub_untr[sub_untr["PriorTx"] == 0]
    run_mv_and_delta_c("PACE_CLL_TTFT_UntreatedOnly_IGHV_TP53", sub_untr,
                       "TTFT_years", "TTFT_event", "PRS_z", ["IGHV_U", "mut_TP53"])
if "CLLPRS_PACE_CLL_OS" in prs_sample_tables:
    run_mv_and_delta_c("PACE_CLL_OS_FullClin", prs_sample_tables["CLLPRS_PACE_CLL_OS"],
                       "OS_years", "OS_event", "PRS_z", ["IGHV_U", "mut_TP53", "Age_num", "PriorTx"])
if "CLLPRS_GSE22762_CLL_OS" in prs_sample_tables:
    run_mv_and_delta_c("GSE22762_CLL_OS_IGHVsurr", prs_sample_tables["CLLPRS_GSE22762_CLL_OS"],
                       "OS_years", "OS_event", "PRS_z", ["IGHV_U_surr"])
if "CLLPRS_GSE22762_CLL_TTFT" in prs_sample_tables:
    run_mv_and_delta_c("GSE22762_CLL_TTFT_IGHVsurr", prs_sample_tables["CLLPRS_GSE22762_CLL_TTFT"],
                       "TTFT_years", "TTFT_event", "PRS_z", ["IGHV_U_surr"])

# 2. GSE10846 DLBCL OS (Blind 15G-DLBCL-PRS trained on Schmitz -> IPI + COO + R-CHOP!)
if "DLBCLPRS_GSE10846_OS" in prs_sample_tables:
    run_mv_and_delta_c("GSE10846_DLBCL_OS_All_IPI_COO_Tx", prs_sample_tables["DLBCLPRS_GSE10846_OS"],
                       "OS_years", "OS_event", "PRS_z", ["IPI_num", "COO_ABC", "RCHOP"])
if "DLBCLPRS_GSE10846_RCHOP_OS" in prs_sample_tables:
    run_mv_and_delta_c("GSE10846_DLBCL_RCHOP_OS_IPI_COO", prs_sample_tables["DLBCLPRS_GSE10846_RCHOP_OS"],
                       "OS_years", "OS_event", "PRS_z", ["IPI_num", "COO_ABC"])

# 3. Schmitz DLBCL OS (OOF 15G-DLBCL-PRS -> IPI + COO + MCD + MYD88.L265P!)
if "DLBCLPRS_Schmitz_OOF_OS" in prs_sample_tables:
    run_mv_and_delta_c("Schmitz_DLBCL_OOF_OS_IPI_COO_MCD", prs_sample_tables["DLBCLPRS_Schmitz_OOF_OS"],
                       "OS_years", "OS_event", "PRS_z", ["IPI_num", "COO_ABC", "MCD_any", "mut_MYD88.L265P"])

# 4. Zenodo MALT PFS (n=88, 13 events): test top single gene from 15G + transferred DLBCL-PRS + OOF MALT-PRS + P_WM adjusting for BIRC3::MALT1 + Stage!
zm_mv = cohorts["Zenodo_MALT"]["meta"].join(cohorts["Zenodo_MALT"]["X15_213"][GENES_15])
if "DLBCLPRS_Zenodo_MALT_PFS" in prs_sample_tables:
    zm_mv["DLBCL_PRS_z"] = prs_sample_tables["DLBCLPRS_Zenodo_MALT_PFS"]["PRS_z"]
    run_mv_and_delta_c("Zenodo_MALT_PFS_DLBCLPRS_Stage_Fusion", zm_mv, "PFS_years", "PFS_event",
                       "DLBCL_PRS_z", ["Stage_High", "BIRC3_MALT1_pos"])
if "MALTPRS_Zenodo_PFS" in prs_sample_tables:
    zm_mv["MALT_OOF_PRS_z"] = prs_sample_tables["MALTPRS_Zenodo_PFS"]["PRS_z"]
    run_mv_and_delta_c("Zenodo_MALT_PFS_OOFPRS_Stage_Fusion", zm_mv, "PFS_years", "PFS_event",
                       "MALT_OOF_PRS_z", ["Stage_High", "BIRC3_MALT1_pos"])
# Find strongest univariate gene in Zenodo MALT from the 15 genes and test its multivariable independence!
zm_p2 = p2_df[p2_df["Cohort"] == "Zenodo_MALT"].sort_values("p_val")
if len(zm_p2) > 0:
    top_zm_gene = zm_p2.iloc[0]["Gene"]
    zm_mv["TopGene_z"] = (zm_mv[top_zm_gene] - zm_mv[top_zm_gene].mean()) / (zm_mv[top_zm_gene].std(ddof=1) + 1e-12)
    run_mv_and_delta_c(f"Zenodo_MALT_PFS_{top_zm_gene}_Stage_Fusion", zm_mv, "PFS_years", "PFS_event",
                       "TopGene_z", ["Stage_High", "BIRC3_MALT1_pos"])

if mv_rows:
    pd.concat(mv_rows, ignore_index=True).to_csv(os.path.join(OUT, "P4_Multivariable_Cox_FullTables.csv"), index=False)
if dc_rows:
    pd.DataFrame(dc_rows).to_csv(os.path.join(OUT, "P4_Incremental_Delta_CIndex_Summary.csv"), index=False)

# ==============================================================================
# P5. WM MALIGNANT PROGRESSION CONTINUUM (Normal BM B -> IgM-MGUS -> WM_CD19 -> WM_CD138)
# ==============================================================================
print("\n=== P5. WM Malignant Progression Continuum (GSE171739 GPL570 & GSE232994 RNA-seq) ===", flush=True)
gpl_base_meta = pd.read_csv(os.path.join(PROC, "GPL570_meta_samples.csv"), index_col=0)
m17 = gpl_base_meta[gpl_base_meta["gse"] == "GSE171739"].copy()
p17, x17_213, _ = predict_locked_probs(gpl_genes["GSE171739"][m17.index])
df17 = m17[["label"]].join(p17[["P_WM", "P_MZL", "P_CLL"]]).join(x17_213[GENES_15])

# Also compute GSE232994 (HD_BM -> IgM-MGUS -> WM)
g232_raw = pd.read_csv(os.path.join(PROJ, "data", "raw", "GSE232994_Processed-Counts.txt.gz"), sep="\t", index_col=0)
g232_raw.index = [idx.split("@")[2].upper() if "@" in str(idx) and len(str(idx).split("@")) >= 3 else str(idx).upper() for idx in g232_raw.index]
g232_raw = g232_raw.groupby(g232_raw.index).sum()
g232_log = np.log2(g232_raw.div(g232_raw.sum(axis=0), axis=1)*1e6 + 1.0)
geo_m = pd.read_csv(os.path.join(META, "geo_samples_parsed.tsv"), sep="\t")
g232_m = geo_m[geo_m["gse"] == "GSE232994"].copy()
g232_m["sid"] = g232_m["title"].str.replace("RNA-Seq ", "", regex=False).str.strip()
g232_m["stage_lbl"] = np.where(g232_m["characteristics"].str.contains("genotype: control", case=False, na=False), "HD_BM",
                      np.where(g232_m["characteristics"].str.contains("genotype: MGUS", case=False, na=False), "IgM_MGUS",
                      np.where(g232_m["characteristics"].str.contains("genotype: WM", case=False, na=False), "WM", "Other")))
g232_m = g232_m[g232_m["sid"].isin(g232_log.columns) & (g232_m["stage_lbl"] != "Other")].set_index("sid")
p232, x232_213, _ = predict_locked_probs(g232_log[g232_m.index])
df232 = g232_m[["stage_lbl"]].join(p232[["P_WM", "P_MZL", "P_CLL"]]).join(x232_213[GENES_15])

wm_prog_rows = []
# GSE171739 ordinal axis: Normal_B_BM (0) -> IgM_MGUS_CD19 (1) -> WM_CD19 (2) -> WM_CD138 (3)
ord17_map = {"Normal_B_BM": 0, "IgM_MGUS_CD19": 1, "WM_CD19": 2, "WM_CD138": 3}
sub17 = df17[df17["label"].isin(ord17_map.keys())].copy()
sub17["stage_ord"] = sub17["label"].map(ord17_map)
for feat in ["P_WM", "P_MZL", "P_CLL"] + GENES_15:
    rho, p_tr = stats.spearmanr(sub17["stage_ord"], sub17[feat])
    v_wm = sub17.loc[sub17["label"] == "WM_CD19", feat].values
    v_mg = sub17.loc[sub17["label"] == "IgM_MGUS_CD19", feat].values
    v_138 = sub17.loc[sub17["label"] == "WM_CD138", feat].values
    _, p_wm_mg = stats.mannwhitneyu(v_wm, v_mg)
    _, p_138_19 = stats.mannwhitneyu(v_138, v_wm)
    wm_prog_rows.append({
        "Cohort": "GSE171739_GPL570", "Feature": feat,
        "Mean_NormalB": float(sub17.loc[sub17["label"] == "Normal_B_BM", feat].mean()),
        "Mean_IgM_MGUS": float(v_mg.mean()), "Mean_WM_CD19": float(v_wm.mean()), "Mean_WM_CD138": float(v_138.mean()),
        "Trend_Spearman_rho": float(rho), "Trend_p": float(p_tr),
        "WM19_vs_MGUS_diff": float(v_wm.mean() - v_mg.mean()), "WM19_vs_MGUS_p": float(p_wm_mg),
        "WM138_vs_WM19_p": float(p_138_19)
    })

ord232_map = {"HD_BM": 0, "IgM_MGUS": 1, "WM": 2}
df232["stage_ord"] = df232["stage_lbl"].map(ord232_map)
for feat in ["P_WM", "P_MZL", "P_CLL"] + GENES_15:
    rho, p_tr = stats.spearmanr(df232["stage_ord"], df232[feat])
    v_wm = df232.loc[df232["stage_lbl"] == "WM", feat].values
    v_mg = df232.loc[df232["stage_lbl"] == "IgM_MGUS", feat].values
    _, p_wm_mg = stats.mannwhitneyu(v_wm, v_mg)
    wm_prog_rows.append({
        "Cohort": "GSE232994_RNAseq", "Feature": feat,
        "Mean_NormalB": float(df232.loc[df232["stage_lbl"] == "HD_BM", feat].mean()),
        "Mean_IgM_MGUS": float(v_mg.mean()), "Mean_WM_CD19": float(v_wm.mean()), "Mean_WM_CD138": np.nan,
        "Trend_Spearman_rho": float(rho), "Trend_p": float(p_tr),
        "WM19_vs_MGUS_diff": float(v_wm.mean() - v_mg.mean()), "WM19_vs_MGUS_p": float(p_wm_mg),
        "WM138_vs_WM19_p": np.nan
    })

wm_prog_df = pd.DataFrame(wm_prog_rows)
wm_prog_df["Trend_FDR"] = np.nan
for coh, grp in wm_prog_df.groupby("Cohort"):
    wm_prog_df.loc[grp.index, "Trend_FDR"] = multipletests(grp["Trend_p"].values, method="fdr_bh")[1]
wm_prog_df.to_csv(os.path.join(OUT, "P5_WM_Progression_Axis_15Genes.csv"), index=False)
sub17.to_csv(os.path.join(OUT, "P5_GSE171739_SampleLevel_15Genes.csv"))
df232.to_csv(os.path.join(OUT, "P5_GSE232994_SampleLevel_15Genes.csv"))

print("\nWM Malignant Progression Axis (Trend p < 0.05):")
print(wm_prog_df[wm_prog_df["Trend_p"] < 0.05].sort_values(["Cohort", "Trend_p"])[
    ["Cohort", "Feature", "Mean_NormalB", "Mean_IgM_MGUS", "Mean_WM_CD19", "Mean_WM_CD138", "Trend_Spearman_rho", "Trend_p", "WM19_vs_MGUS_p"]
].round(4).to_string(index=False), flush=True)

# Save sample-level survival + PRS tables for Figure 10 KM plotting!
for k, sdf in prs_sample_tables.items():
    sdf.to_csv(os.path.join(OUT, f"SampleLevel_{k}.csv"))
# Also save Zenodo MALT + 15G expression for single-gene KM curves
zm_mv.to_csv(os.path.join(OUT, "SampleLevel_Zenodo_MALT_With15G.csv"))

print("\n[DONE] All WP8 15-gene prognostic analyses completed and saved to:", OUT, flush=True)
