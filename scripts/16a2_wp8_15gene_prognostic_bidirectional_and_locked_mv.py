#!/usr/bin/env python3
"""
16a2_wp8_15gene_prognostic_bidirectional_and_locked_mv.py
================================================================================
Deep-Dive Verification & Bidirectional Symmetry Extension for WP8 15-Gene Prognosis:
  1. Multivariable independence & Delta C-index of ZERO-OVERFITTING Locked
     Diagnostic Probabilities (LogOdds_WM_vs_MZL, LogOdds_WM_vs_CLL, P_CLL, P_MZL)
     across PACE CLL, GSE39671 CLL, GSE22762 CLL, Schmitz DLBCL, and GSE10846 DLBCL.
  2. Symmetric Bidirectional Cross-Platform 15G-PRS Transfer:
     - CLL: Train on CD19+-purified PACE Bulk RNA-seq (TTFT) -> blind test on
            GPL570 GSE39671 (TTFT) & GSE22762 (OS & TTFT) + MV Cox!
     - CLL: Train on GPL570 GSE22762 (OS) -> blind test on GSE39671 & PACE!
     - DLBCL: Train on high-power GPL570 GSE10846 (OS, n=412, 163 events, EPV=10.9)
              -> blind cross-platform test on Schmitz Bulk RNA-seq (OS & PFS) + MV Cox!
  3. Mechanistic Audit of PBMC vs CD19+-Purified Compartment Confounding:
     - Quantify correlation of each of the 15 genes with Monocyte/Myeloid markers
       (CD14, LYZ, S100A8, S100A9, CSF1R) and T-cell markers (CD3D, CD3E) in PBMC
       cohorts (GSE39671, GSE22762) vs CD19+-purified PACE CLL.
  4. Multivariable Clinical Independence of Pan-Lymphoma Single-Gene Anchors:
     - PKM across Zenodo MALT, PACE CLL, GSE22762 CLL, and GSE10846 DLBCL.
     - EBF1 across Schmitz DLBCL and GSE10846 DLBCL (adjusting for IPI + COO + MCD).
     - HES1 & CRY1 across PACE CLL and GSE10846 DLBCL.
================================================================================
"""

from pathlib import Path
import os, sys, warnings
import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore")

PROJ = str(Path(__file__).resolve().parent.parent)
sys.path.insert(0, os.path.join(PROJ, "scripts"))
OUT = os.path.join(PROJ, "results", "wp8_prognosis")

# Reuse exact harmonized loaders & survival engine from 16a (without re-running everything cleanly?
# Better: import helper functions or re-load fast saved CSVs + expression matrices!)
# Actually, let's import the clean math functions and reload only what's needed quickly (~12s).
import importlib.util

# Parse only functions + cohorts cleanly by running minimal loader
META = os.path.join(PROJ, "data", "metadata")
PROC = os.path.join(PROJ, "data", "processed")
WP8D = os.path.join(PROJ, "data", "wp8_extended")
CLLD = os.path.join(WP8D, "geo_cll")
DLBCL_DIR = os.path.join(PROJ, "data", "raw", "mcd_dlbcl")

# Load helper math directly by exec'ing up to verify_survival_engine() from 16a
with open(os.path.join(PROJ, "scripts", "16a_wp8_15gene_prognostic_analysis.py"), "r", encoding="utf-8") as f:
    src_16a = f.read()

# Execute only the engine + P0 data loading block (up to "# Print cohort inventory summary")
cut_marker = "# Print cohort inventory summary"
idx_cut = src_16a.index(cut_marker)
ns = {}
exec(src_16a[:idx_cut], ns)

cohorts = ns["cohorts"]
GENES_15 = ns["GENES_15"]
fit_cox_phreg = ns["fit_cox_phreg"]
logrank_2group = ns["logrank_2group"]
harrell_cindex = ns["harrell_cindex"]
bootstrap_cindex_ci = ns["bootstrap_cindex_ci"]
bootstrap_cindex_diff = ns["bootstrap_cindex_diff"]
cv_select_ridge_cox = ns["cv_select_ridge_cox"]
evaluate_prs_cohort = ns.get("evaluate_prs_cohort")
gpl_genes = ns["gpl_genes"]
pace_logcpm = ns["pace_logcpm"]

def eval_prs(name, entity, platform, ep_name, mdf, tcol, ecol, X_mat, w, mu, sd, train_med, risk_name):
    valid_ids = mdf.index[mdf[tcol].notna() & mdf[ecol].notna() & (mdf[tcol] > 0)].intersection(X_mat.index)
    sub_m = mdf.loc[valid_ids].copy()
    lp = ((X_mat.loc[valid_ids].values - mu) / sd) @ w
    sub_m["PRS_raw"] = lp
    sub_m["PRS_z"] = (lp - np.mean(lp)) / (np.std(lp, ddof=1) + 1e-12)
    sub_m["High_TrainMed"] = (lp >= train_med).astype(int)
    sub_m["High_CohMed"] = (lp >= np.median(lp)).astype(int)
    out_cox = fit_cox_phreg(sub_m, tcol, ecol, ["PRS_z"])
    if out_cox is None:
        return None, sub_m
    r0 = out_cox[0].iloc[0]
    c_obs, c_lo, c_hi = bootstrap_cindex_ci(sub_m[tcol], sub_m[ecol], lp, n_boot=500, seed=42)
    _, p_lr_tr = logrank_2group(sub_m[tcol], sub_m[ecol], sub_m["High_TrainMed"])
    _, p_lr_cm = logrank_2group(sub_m[tcol], sub_m[ecol], sub_m["High_CohMed"])
    return {
        "Risk_Model": risk_name, "Test_Cohort": name, "Entity": entity, "Platform": platform,
        "Endpoint": ep_name, "n": int(r0["n"]), "events": int(r0["events"]),
        "HR_per_SD": r0["HR"], "HR_lo95": r0["HR_lo95"], "HR_hi95": r0["HR_hi95"],
        "Cox_p": r0["p_val"], "C_index": c_obs, "C_lo95": c_lo, "C_hi95": c_hi,
        "TrainMed_LogRank_p": p_lr_tr, "CohMed_LogRank_p": p_lr_cm,
    }, sub_m

def mv_test(tag, df_in, tcol, ecol, target_col, clin_cols):
    need = [tcol, ecol, target_col] + list(clin_cols)
    sub = df_in[need].dropna().copy()
    sub = sub[sub[tcol] > 0]
    if len(sub) < 25 or sub[ecol].sum() < 8:
        return None, None
    for col in [target_col, "Age_num", "IPI_num"]:
        if col in sub.columns and sub[col].std() > 0:
            sub[col] = (sub[col] - sub[col].mean()) / sub[col].std(ddof=1)
    rc = fit_cox_phreg(sub, tcol, ecol, clin_cols)
    rf = fit_cox_phreg(sub, tcol, ecol, [target_col] + list(clin_cols))
    if rc is None or rf is None:
        return None, None
    df_f, lp_f, _ = rf
    df_c, lp_c, _ = rc
    df_f["Model_Tag"] = tag
    c_b, c_f, d_c, d_lo, d_hi, p_dc = bootstrap_cindex_diff(sub[tcol], sub[ecol], lp_c, lp_f, n_boot=500, seed=42)
    lr_stat = max(0.0, 2.0 * (float(df_f["loglik"].iloc[0]) - float(df_c["loglik"].iloc[0])))
    lr_p = float(1.0 - stats.chi2.cdf(lr_stat, df=1))
    r0 = df_f[df_f["predictor"] == target_col].iloc[0]
    summ = {
        "Model_Tag": tag, "Predictor": target_col, "n": int(len(sub)), "events": int(sub[ecol].sum()),
        "Adj_HR": r0["HR"], "Adj_HR_lo95": r0["HR_lo95"], "Adj_HR_hi95": r0["HR_hi95"], "Adj_p": r0["p_val"],
        "C_ClinOnly": c_b, "C_ClinPlus": c_f, "Delta_C": d_c, "Delta_C_lo95": d_lo, "Delta_C_hi95": d_hi,
        "LRT_chi2": lr_stat, "LRT_p": lr_p
    }
    print(f"  [{tag}] n={len(sub)}, ev={int(sub[ecol].sum())} | {target_col} Adj HR={r0['HR']:.2f} ({r0['HR_lo95']:.2f}-{r0['HR_hi95']:.2f}), p={r0['p_val']:.4g} | C: {c_b:.3f}->{c_f:.3f} (dC={d_c:+.3f}, LRT p={lr_p:.4g})", flush=True)
    return summ, df_f

# ==============================================================================
# 1. MULTIVARIABLE CLINICAL INDEPENDENCE OF ZERO-OVERFITTING LOCKED DIAGNOSTIC AXIS
# ==============================================================================
print("\n=== 1. Multivariable Clinical Independence of ZERO-OVERFITTING Locked Diagnostic Probabilities ===", flush=True)
locked_mv_summ, locked_mv_full = [], []
for tag, cname, tcol, ecol, pred, clins in [
    ("PACE_CLL_OS_LogOddsWMvsMZL_FullClin",    "PACE_CLL",       "OS_years",   "OS_event",   "LogOdds_WM_vs_MZL", ["IGHV_U", "mut_TP53", "Age_num", "PriorTx"]),
    ("PACE_CLL_OS_LogOddsWMvsMZL_IGHV_TP53",   "PACE_CLL",       "OS_years",   "OS_event",   "LogOdds_WM_vs_MZL", ["IGHV_U", "mut_TP53"]),
    ("PACE_CLL_TTFT_LogOddsWMvsMZL_FullClin",  "PACE_CLL",       "TTFT_years", "TTFT_event", "LogOdds_WM_vs_MZL", ["IGHV_U", "mut_TP53", "mut_MYD88", "Age_num", "PriorTx"]),
    ("GSE39671_CLL_TTFT_LogOddsWMvsMZL_IGHV",  "GSE39671_CLL",   "TTFT_years", "TTFT_event", "LogOdds_WM_vs_MZL", ["IGHV_U_surr"]),
    ("GSE22762_CLL_OS_LogOddsWMvsMZL_IGHV",    "GSE22762_CLL",   "OS_years",   "OS_event",   "LogOdds_WM_vs_MZL", ["IGHV_U_surr"]),
    ("GSE22762_CLL_TTFT_LogOddsWMvsMZL_IGHV",  "GSE22762_CLL",   "TTFT_years", "TTFT_event", "LogOdds_WM_vs_MZL", ["IGHV_U_surr"]),
    ("GSE10846_DLBCL_OS_LogOddsWMvsCLL_IPI_COO","GSE10846_DLBCL","OS_years",   "OS_event",   "LogOdds_WM_vs_CLL", ["IPI_num", "COO_ABC", "RCHOP"]),
    ("GSE10846_DLBCL_OS_P_CLL_IPI_COO",        "GSE10846_DLBCL", "OS_years",   "OS_event",   "P_CLL",             ["IPI_num", "COO_ABC", "RCHOP"]),
    ("Schmitz_DLBCL_PFS_P_MZL_IPI_COO_MCD",    "Schmitz_DLBCL",  "PFS_years",  "PFS_event",  "P_MZL",             ["IPI_num", "COO_ABC", "MCD_any"]),
    ("Schmitz_DLBCL_PFS_P_CLL_IPI_COO_MCD",    "Schmitz_DLBCL",  "PFS_years",  "PFS_event",  "P_CLL",             ["IPI_num", "COO_ABC", "MCD_any"]),
    ("Schmitz_DLBCL_OS_P_MZL_IPI_COO_MCD",     "Schmitz_DLBCL",  "OS_years",   "OS_event",   "P_MZL",             ["IPI_num", "COO_ABC", "MCD_any"]),
]:
    s, d = mv_test(tag, cohorts[cname]["meta"], tcol, ecol, pred, clins)
    if s is not None:
        locked_mv_summ.append(s); locked_mv_full.append(d)

pd.DataFrame(locked_mv_summ).to_csv(os.path.join(OUT, "P1b_Locked_Diagnostic_Axis_Multivariable_Summary.csv"), index=False)
pd.concat(locked_mv_full, ignore_index=True).to_csv(os.path.join(OUT, "P1b_Locked_Diagnostic_Axis_Multivariable_Full.csv"), index=False)

# ==============================================================================
# 2. BIDIRECTIONAL SYMMETRIC CROSS-PLATFORM 15G-PRS TRANSFER
# ==============================================================================
print("\n=== 2. Bidirectional Cross-Platform 15G-PRS Validation ===", flush=True)
bi_rows, bi_weights = [], []

# --- 2A. CLL: Train STRICTLY on CD19+-purified PACE Bulk RNA-seq (TTFT, n=116) -> Blind test on GPL570 GSE39671 & GSE22762! ---
pm = cohorts["PACE_CLL"]["meta"]
pv = pm.index[pm["TTFT_years"].notna() & pm["TTFT_event"].notna() & (pm["TTFT_years"] > 0)]
w_p, mu_p, sd_p, a_p, oof_c_p, oof_p, tr_lp_p = cv_select_ridge_cox(
    cohorts["PACE_CLL"]["X15_213"].loc[pv, GENES_15].values,
    pm.loc[pv, "TTFT_years"].values, pm.loc[pv, "TTFT_event"].astype(int).values
)
print(f"  [PACE-Trained 15G-CLL-PRS (CD19+ RNA-seq)] alpha={a_p}, 5-fold OOF C={oof_c_p:.4f}", flush=True)
for g, wv in zip(GENES_15, w_p):
    bi_weights.append({"Model": "15G_CLL_PRS_TrainPACE_CD19", "Gene": g, "Weight": float(wv), "Alpha": a_p, "OOF_C": oof_c_p})
for cname, ep_name, tcol, ecol in [
    ("GSE39671_CLL", "TTFT", "TTFT_years", "TTFT_event"),
    ("GSE22762_CLL", "OS",   "OS_years",   "OS_event"),
    ("GSE22762_CLL", "TTFT", "TTFT_years", "TTFT_event"),
    ("Zenodo_MALT",  "PFS",  "PFS_years",  "PFS_event"),
    ("GSE10846_DLBCL","OS",  "OS_years",   "OS_event"),
]:
    r, sdf = eval_prs(cname, cohorts[cname]["entity"], cohorts[cname]["platform"], ep_name,
                      cohorts[cname]["meta"], tcol, ecol, cohorts[cname]["X15_213"][GENES_15],
                      w_p, mu_p, sd_p, float(np.median(tr_lp_p)), "15G_CLL_PRS_TrainPACE_CD19")
    if r is not None:
        bi_rows.append(r)
        sdf.to_csv(os.path.join(OUT, f"SampleLevel_PACEPRS_{cname}_{ep_name}.csv"))

# Also save PACE OOF for PACE OS test (since trained on TTFT, evaluate on PACE OS + TTFT OOF)
pace_oof_m = pm.loc[pv].copy()
pace_oof_m["PRS_raw"] = oof_p
pace_oof_m["PRS_z"] = (oof_p - oof_p.mean()) / (oof_p.std(ddof=1) + 1e-12)
pace_oof_m.to_csv(os.path.join(OUT, "SampleLevel_PACEPRS_PACE_TTFT_OOF.csv"))

# --- 2B. CLL: Train STRICTLY on GPL570 GSE22762 (OS, n=107) -> Blind test on GSE39671 & PACE ---
m22 = cohorts["GSE22762_CLL"]["meta"]
v22 = m22.index[m22["OS_years"].notna() & m22["OS_event"].notna() & (m22["OS_years"] > 0)]
w_22, mu_22, sd_22, a_22, oof_c_22, oof_22, tr_lp_22 = cv_select_ridge_cox(
    cohorts["GSE22762_CLL"]["X15_213"].loc[v22, GENES_15].values,
    m22.loc[v22, "OS_years"].values, m22.loc[v22, "OS_event"].astype(int).values
)
print(f"  [GSE22762-Trained 15G-CLL-PRS (GPL570 OS)] alpha={a_22}, 5-fold OOF C={oof_c_22:.4f}", flush=True)
for cname, ep_name, tcol, ecol in [
    ("GSE39671_CLL", "TTFT", "TTFT_years", "TTFT_event"),
    ("PACE_CLL",     "TTFT", "TTFT_years", "TTFT_event"),
    ("PACE_CLL",     "OS",   "OS_years",   "OS_event"),
]:
    r, _ = eval_prs(cname, cohorts[cname]["entity"], cohorts[cname]["platform"], ep_name,
                    cohorts[cname]["meta"], tcol, ecol, cohorts[cname]["X15_213"][GENES_15],
                    w_22, mu_22, sd_22, float(np.median(tr_lp_22)), "15G_CLL_PRS_TrainGSE22762_OS")
    if r is not None: bi_rows.append(r)

# --- 2C. DLBCL: Train STRICTLY on high-power GPL570 GSE10846 (OS, n=412, 163 events, EPV=10.9!) -> Blind cross-platform test on Schmitz Bulk RNA-seq (OS & PFS) + MALT + CLL! ---
m108 = cohorts["GSE10846_DLBCL"]["meta"]
v108 = m108.index[m108["OS_years"].notna() & m108["OS_event"].notna() & (m108["OS_years"] > 0)]
for mode_tag, xkey in [("213RankZ", "X15_213"), ("Standalone15RankZ", "X15_only")]:
    w_108, mu_108, sd_108, a_108, oof_c_108, oof_108, tr_lp_108 = cv_select_ridge_cox(
        cohorts["GSE10846_DLBCL"][xkey].loc[v108, GENES_15].values,
        m108.loc[v108, "OS_years"].values, m108.loc[v108, "OS_event"].astype(int).values
    )
    print(f"  [GSE10846-Trained 15G-DLBCL-PRS ({mode_tag}, n=412, ev=163)] alpha={a_108}, 5-fold OOF C={oof_c_108:.4f}", flush=True)
    if mode_tag == "213RankZ":
        for g, wv in zip(GENES_15, w_108):
            bi_weights.append({"Model": "15G_DLBCL_PRS_TrainGSE10846_OS", "Gene": g, "Weight": float(wv), "Alpha": a_108, "OOF_C": oof_c_108})
        # Record GSE10846 OOF
        g108_oof = m108.loc[v108].copy()
        g108_oof["PRS_raw"] = oof_108
        g108_oof["PRS_z"] = (oof_108 - oof_108.mean()) / (oof_108.std(ddof=1) + 1e-12)
        g108_oof.to_csv(os.path.join(OUT, "SampleLevel_GSE10846PRS_GSE10846_OOF_OS.csv"))
        r_oof = fit_cox_phreg(g108_oof, "OS_years", "OS_event", ["PRS_z"])[0].iloc[0]
        c_o, clo_o, chi_o = bootstrap_cindex_ci(g108_oof["OS_years"], g108_oof["OS_event"], oof_108, n_boot=500, seed=42)
        _, p_olr = logrank_2group(g108_oof["OS_years"], g108_oof["OS_event"], (oof_108 >= np.median(oof_108)).astype(int))
        bi_rows.append({
            "Risk_Model": f"15G_DLBCL_PRS_TrainGSE10846_{mode_tag}", "Test_Cohort": "GSE10846_DLBCL (Train_5Fold_OOF)",
            "Entity": "DLBCL", "Platform": "GPL570", "Endpoint": "OS", "n": int(r_oof["n"]), "events": int(r_oof["events"]),
            "HR_per_SD": r_oof["HR"], "HR_lo95": r_oof["HR_lo95"], "HR_hi95": r_oof["HR_hi95"],
            "Cox_p": r_oof["p_val"], "C_index": c_o, "C_lo95": clo_o, "C_hi95": chi_o,
            "TrainMed_LogRank_p": p_olr, "CohMed_LogRank_p": p_olr
        })
    for cname, ep_name, tcol, ecol in [
        ("Schmitz_DLBCL", "OS",   "OS_years",   "OS_event"),
        ("Schmitz_DLBCL", "PFS",  "PFS_years",  "PFS_event"),
        ("Zenodo_MALT",   "PFS",  "PFS_years",  "PFS_event"),
        ("PACE_CLL",      "OS",   "OS_years",   "OS_event"),
        ("PACE_CLL",      "TTFT", "TTFT_years", "TTFT_event"),
        ("GSE22762_CLL",  "OS",   "OS_years",   "OS_event"),
    ]:
        r, sdf = eval_prs(cname, cohorts[cname]["entity"], cohorts[cname]["platform"], ep_name,
                          cohorts[cname]["meta"], tcol, ecol, cohorts[cname][xkey][GENES_15],
                          w_108, mu_108, sd_108, float(np.median(tr_lp_108)), f"15G_DLBCL_PRS_TrainGSE10846_{mode_tag}")
        if r is not None:
            bi_rows.append(r)
            if mode_tag == "213RankZ":
                sdf.to_csv(os.path.join(OUT, f"SampleLevel_GSE10846PRS_{cname}_{ep_name}.csv"))

bi_df = pd.DataFrame(bi_rows)
bi_df.to_csv(os.path.join(OUT, "P3b_Bidirectional_CrossPlatform_PRS_Summary.csv"), index=False)
pd.DataFrame(bi_weights).to_csv(os.path.join(OUT, "P3b_Bidirectional_PRS_Weights.csv"), index=False)
print("\nBidirectional Cross-Platform 15G-PRS Summary:")
print(bi_df[["Risk_Model", "Test_Cohort", "Endpoint", "n", "events", "HR_per_SD", "Cox_p", "C_index", "TrainMed_LogRank_p", "CohMed_LogRank_p"]].round(4).to_string(index=False), flush=True)

# Multivariable Cox for Bidirectional PRS models!
print("\n=== 2D. Multivariable Independence of Bidirectional 15G-PRS Models ===", flush=True)
bi_mv_summ, bi_mv_full = [], []
for tag, fp, tcol, ecol, clins in [
    ("GSE10846PRS_on_Schmitz_OS_IPI_COO_MCD",   "SampleLevel_GSE10846PRS_Schmitz_DLBCL_OS.csv",  "OS_years",   "OS_event",   ["IPI_num", "COO_ABC", "MCD_any"]),
    ("GSE10846PRS_on_Schmitz_PFS_IPI_COO_MCD",  "SampleLevel_GSE10846PRS_Schmitz_DLBCL_PFS.csv", "PFS_years",  "PFS_event",  ["IPI_num", "COO_ABC", "MCD_any"]),
    ("GSE10846PRS_OOF_on_GSE10846_OS_IPI_COO",  "SampleLevel_GSE10846PRS_GSE10846_OOF_OS.csv",   "OS_years",   "OS_event",   ["IPI_num", "COO_ABC", "RCHOP"]),
    ("GSE10846PRS_on_ZenodoMALT_PFS_Stg_Fus",   "SampleLevel_GSE10846PRS_Zenodo_MALT_PFS.csv",   "PFS_years",  "PFS_event",  ["Stage_High", "BIRC3_MALT1_pos"]),
    ("PACEPRS_OOF_on_PACE_TTFT_FullClin",       "SampleLevel_PACEPRS_PACE_TTFT_OOF.csv",         "TTFT_years", "TTFT_event", ["IGHV_U", "mut_TP53", "mut_MYD88", "Age_num", "PriorTx"]),
    ("PACEPRS_on_GSE22762_OS_IGHVsurr",         "SampleLevel_PACEPRS_GSE22762_CLL_OS.csv",       "OS_years",   "OS_event",   ["IGHV_U_surr"]),
    ("PACEPRS_on_GSE22762_TTFT_IGHVsurr",       "SampleLevel_PACEPRS_GSE22762_CLL_TTFT.csv",     "TTFT_years", "TTFT_event", ["IGHV_U_surr"]),
    ("PACEPRS_on_GSE39671_TTFT_IGHVsurr",       "SampleLevel_PACEPRS_GSE39671_CLL_TTFT.csv",     "TTFT_years", "TTFT_event", ["IGHV_U_surr"]),
    ("PACEPRS_on_ZenodoMALT_PFS_Stg_Fus",       "SampleLevel_PACEPRS_Zenodo_MALT_PFS.csv",       "PFS_years",  "PFS_event",  ["Stage_High", "BIRC3_MALT1_pos"]),
]:
    df_tmp = pd.read_csv(os.path.join(OUT, fp), index_col=0)
    s, d = mv_test(tag, df_tmp, tcol, ecol, "PRS_z", clins)
    if s is not None:
        bi_mv_summ.append(s); bi_mv_full.append(d)
pd.DataFrame(bi_mv_summ).to_csv(os.path.join(OUT, "P4b_Bidirectional_PRS_Multivariable_Summary.csv"), index=False)
if bi_mv_full:
    pd.concat(bi_mv_full, ignore_index=True).to_csv(os.path.join(OUT, "P4b_Bidirectional_PRS_Multivariable_Full.csv"), index=False)

# ==============================================================================
# 3. MECHANISTIC AUDIT: PBMC (GSE39671/GSE22762) vs CD19+-PURIFIED (PACE) MYELOID/T-CELL DILUTION!
# ==============================================================================
print("\n=== 3. Mechanistic Audit: Monocyte/Myeloid & T-Cell Dilution in PBMC vs CD19+ PACE CLL ===", flush=True)
myeloid_markers = ["CD14", "LYZ", "S100A8", "S100A9", "CSF1R", "FCN1"]
tcell_markers   = ["CD3D", "CD3E", "CD2", "CD8A"]
bcell_markers   = ["CD19", "MS4A1", "CD79A", "CD79B"]

def get_purity_corrs(expr_gxs, coh_name):
    mm = [g for g in myeloid_markers if g in expr_gxs.index]
    tm = [g for g in tcell_markers if g in expr_gxs.index]
    bm = [g for g in bcell_markers if g in expr_gxs.index]
    # Standardize markers across samples
    def score(gs):
        sub = expr_gxs.loc[gs]
        z = sub.sub(sub.mean(axis=1), axis=0).div(sub.std(axis=1, ddof=1) + 1e-12, axis=0)
        return z.mean(axis=0)
    m_sc, t_sc, b_sc = score(mm), score(tm), score(bm)
    rows = []
    for g in GENES_15:
        if g not in expr_gxs.index: continue
        gv = expr_gxs.loc[g]
        rm, pm_ = stats.spearmanr(gv, m_sc)
        rt, pt_ = stats.spearmanr(gv, t_sc)
        rb, pb_ = stats.spearmanr(gv, b_sc)
        rows.append({"Cohort": coh_name, "Gene": g, "Rho_Myeloid": rm, "p_Myeloid": pm_, "Rho_Tcell": rt, "Rho_Bcell": rb})
    # Also test whether Myeloid score itself predicts survival in this cohort!
    return pd.DataFrame(rows), m_sc, t_sc

pur_dfs = []
for cname, expr_mat in [
    ("GSE39671_PBMC", gpl_genes["GSE39671"]),
    ("GSE22762_PBMC", gpl_genes["GSE22762"]),
    ("PACE_CD19Pure", pace_logcpm),
]:
    pdf_, m_sc, t_sc = get_purity_corrs(expr_mat, cname)
    pur_dfs.append(pdf_)
    # Check Myeloid score univariate Cox in this cohort!
    c_key = "GSE39671_CLL" if "39671" in cname else ("GSE22762_CLL" if "22762" in cname else "PACE_CLL")
    mdf = cohorts[c_key]["meta"].copy()
    mdf["Myeloid_z"] = (m_sc.reindex(mdf.index) - m_sc.mean()) / (m_sc.std() + 1e-12)
    mdf["Tcell_z"]   = (t_sc.reindex(mdf.index) - t_sc.mean()) / (t_sc.std() + 1e-12)
    for ep_name, tcol, ecol in cohorts[c_key]["endpoints"]:
        rm_c = fit_cox_phreg(mdf, tcol, ecol, ["Myeloid_z"])
        rt_c = fit_cox_phreg(mdf, tcol, ecol, ["Tcell_z"])
        if rm_c is not None and rt_c is not None:
            print(f"  [{cname} {ep_name}] Myeloid_Score HR={rm_c[0].iloc[0]['HR']:.3f} (p={rm_c[0].iloc[0]['p_val']:.4g}) | Tcell_Score HR={rt_c[0].iloc[0]['HR']:.3f} (p={rt_c[0].iloc[0]['p_val']:.4g})", flush=True)

pur_all = pd.concat(pur_dfs, ignore_index=True)
pur_all.to_csv(os.path.join(OUT, "P3c_PBMC_vs_CD19Pure_Compartment_Purity_Audit.csv"), index=False)
print("\nMyeloid Signature Correlation (Spearman rho) of Key 15G Genes across PBMC vs CD19+ Purified PACE:")
print(pur_all.pivot(index="Gene", columns="Cohort", values="Rho_Myeloid").round(3).to_string(), flush=True)

# ==============================================================================
# 4. MULTIVARIABLE INDEPENDENCE OF TOP SINGLE-GENE ANCHORS (PKM, EBF1, HES1, CRY1)
# ==============================================================================
print("\n=== 4. Multivariable Clinical Independence of Core Single-Gene Anchors (PKM, EBF1, HES1, CRY1) ===", flush=True)
sg_summ, sg_full = [], []
for tag, cname, tcol, ecol, gene, clins in [
    ("Zenodo_MALT_PFS_PKM_Stg_Fus",          "Zenodo_MALT",    "PFS_years",  "PFS_event",  "PKM",  ["Stage_High", "BIRC3_MALT1_pos"]),
    ("Zenodo_MALT_PFS_TOP2A_Stg_Fus",        "Zenodo_MALT",    "PFS_years",  "PFS_event",  "TOP2A",["Stage_High", "BIRC3_MALT1_pos"]),
    ("PACE_CLL_TTFT_PKM_FullClin",           "PACE_CLL",       "TTFT_years", "TTFT_event", "PKM",  ["IGHV_U", "mut_TP53", "mut_MYD88", "Age_num", "PriorTx"]),
    ("PACE_CLL_OS_HES1_FullClin",            "PACE_CLL",       "OS_years",   "OS_event",   "HES1", ["IGHV_U", "mut_TP53", "Age_num", "PriorTx"]),
    ("PACE_CLL_OS_CRY1_FullClin",            "PACE_CLL",       "OS_years",   "OS_event",   "CRY1", ["IGHV_U", "mut_TP53", "Age_num", "PriorTx"]),
    ("GSE22762_CLL_OS_PKM_IGHVsurr",         "GSE22762_CLL",   "OS_years",   "OS_event",   "PKM",  ["IGHV_U_surr"]),
    ("GSE10846_DLBCL_OS_PKM_IPI_COO_Tx",     "GSE10846_DLBCL", "OS_years",   "OS_event",   "PKM",  ["IPI_num", "COO_ABC", "RCHOP"]),
    ("GSE10846_DLBCL_OS_EBF1_IPI_COO_Tx",    "GSE10846_DLBCL", "OS_years",   "OS_event",   "EBF1", ["IPI_num", "COO_ABC", "RCHOP"]),
    ("GSE10846_DLBCL_OS_CRY1_IPI_COO_Tx",    "GSE10846_DLBCL", "OS_years",   "OS_event",   "CRY1", ["IPI_num", "COO_ABC", "RCHOP"]),
    ("GSE10846_DLBCL_OS_CD9_IPI_COO_Tx",     "GSE10846_DLBCL", "OS_years",   "OS_event",   "CD9",  ["IPI_num", "COO_ABC", "RCHOP"]),
    ("Schmitz_DLBCL_OS_EBF1_IPI_COO_MCD",    "Schmitz_DLBCL",  "OS_years",   "OS_event",   "EBF1", ["IPI_num", "COO_ABC", "MCD_any"]),
    ("Schmitz_DLBCL_PFS_EBF1_IPI_COO_MCD",   "Schmitz_DLBCL",  "PFS_years",  "PFS_event",  "EBF1", ["IPI_num", "COO_ABC", "MCD_any"]),
]:
    df_j = cohorts[cname]["meta"].join(cohorts[cname]["X15_213"][[gene]])
    s, d = mv_test(tag, df_j, tcol, ecol, gene, clins)
    if s is not None:
        sg_summ.append(s); sg_full.append(d)

pd.DataFrame(sg_summ).to_csv(os.path.join(OUT, "P4c_SingleGene_Anchors_Multivariable_Summary.csv"), index=False)
if sg_full:
    pd.concat(sg_full, ignore_index=True).to_csv(os.path.join(OUT, "P4c_SingleGene_Anchors_Multivariable_Full.csv"), index=False)
print("\n[DONE] 16a2 bidirectional & locked multivariable verification finished!", flush=True)
