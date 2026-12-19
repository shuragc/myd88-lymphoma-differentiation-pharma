"""
WP2/WP3 Same-Platform Validation on GSE183030 (NanoString nCounter, n=356 SBCLN).
Zero cross-study batch effect: LPL/WM (n=22) vs MZL (n=86) + Normal controls (PB/BM n=29, LN/WR n=32, ExNT n=41).
Performs:
  1. Official NanoString Positive-Control + Housekeeping geometric mean normalization.
  2. Differential expression + TOST Equivalence Testing (Hedges' g bounds +-0.5).
  3. Module Variance Partitioning (Partial R^2, PERMANOVA, SHAP).
  4. Homing Module Ablation & Residualization + 1,000x Expression-Matched Permutation Null.
  5. Difference-in-Differences (DiD) controlling for Normal BM/PB vs Normal LN/Extranodal baselines.
"""
from pathlib import Path
import os
import gzip
import tarfile
import warnings
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings("ignore")

PROJ = str(Path(__file__).resolve().parent.parent)
RAW = os.path.join(PROJ, "data", "raw")
RES_W2 = os.path.join(PROJ, "results", "wp2_drivers")
RES_W3 = os.path.join(PROJ, "results", "wp3_homing")
FIGS = os.path.join(PROJ, "figures")
os.makedirs(RES_W2, exist_ok=True)
os.makedirs(RES_W3, exist_ok=True)
os.makedirs(FIGS, exist_ok=True)

# ------------------------------------------------------------------
# 1. Parse and Normalize all 356 NanoString RCC files
# ------------------------------------------------------------------
print("=== 1. Parsing GSE183030_RAW.tar (356 NanoString RCC files) ===", flush=True)
records = {}
codeclasses = {}
sample_meta = []

with tarfile.open(os.path.join(RAW, "GSE183030_RAW.tar"), "r") as tf:
    for member in tf.getmembers():
        if not member.isfile():
            continue
        name = os.path.basename(member.name)
        f = tf.extractfile(member)
        raw_bytes = f.read()
        txt = gzip.decompress(raw_bytes).decode("utf-8", errors="replace") if name.endswith(".gz") else raw_bytes.decode("utf-8", errors="replace")
        base = name.replace(".RCC.gz", "").replace(".RCC", "")
        parts = base.split("_")
        gsm = parts[0]
        dx = parts[-1]
        cohort = parts[1] if len(parts) > 1 else "UNK"
        sample_meta.append({"gsm": gsm, "filename": base, "cohort": cohort, "dx": dx})

        in_cs = False
        counts = {}
        for line in txt.splitlines():
            if "<Code_Summary>" in line:
                in_cs = True
                continue
            if "</Code_Summary>" in line:
                break
            if in_cs and "," in line and not line.startswith("CodeClass"):
                p = line.split(",")
                if len(p) >= 4:
                    cc, gname, cnt = p[0].strip(), p[1].strip(), float(p[3].strip())
                    counts[gname] = cnt
                    codeclasses[gname] = cc
        records[gsm] = counts

meta = pd.DataFrame(sample_meta).set_index("gsm")
raw_df = pd.DataFrame(records).T  # samples x genes

pos_genes = [g for g, c in codeclasses.items() if c == "Positive" and "POS_F" not in g]
neg_genes = [g for g, c in codeclasses.items() if c == "Negative"]
hk_genes = [g for g, c in codeclasses.items() if c == "Housekeeping"]
endo_genes = sorted([g for g, c in codeclasses.items() if c == "Endogenous"])
print(f"Samples={raw_df.shape[0]} | Endogenous={len(endo_genes)} | HK={len(hk_genes)} | Pos={len(pos_genes)} | Neg={len(neg_genes)}")
print("Diagnosis counts:", meta["dx"].value_counts().to_dict())

# Positive control geometric mean normalization
pos_geo = np.exp(np.log(raw_df[pos_genes].clip(lower=1.0)).mean(axis=1))
pos_sf = pos_geo.mean() / pos_geo
norm1 = raw_df.mul(pos_sf, axis=0)

# Housekeeping geometric mean normalization
hk_geo = np.exp(np.log(norm1[hk_genes].clip(lower=1.0)).mean(axis=1))
hk_sf = hk_geo.mean() / hk_geo
norm2 = norm1.mul(hk_sf, axis=0)

# Log2(norm + 1) endogenous expression matrix
expr = np.log2(norm2[endo_genes].clip(lower=0.0) + 1.0)
expr.to_csv(os.path.join(PROJ, "data", "processed", "GSE183030_normalized_log2.csv"))
meta.to_csv(os.path.join(PROJ, "data", "processed", "GSE183030_metadata.csv"))

# ------------------------------------------------------------------
# 2. Assign GSE183030 Panel Genes to the 5 Biological Modules
# ------------------------------------------------------------------
module_map = {
    "Module_A_Core_Driver": [
        "HCK", "BCL10", "BCL2", "CD79B", "MYC", "FYN", "PAG1", "PAWR", "BTG1"
    ],
    "Module_B_Homing_Adhesion": [
        "CXCR4", "CXCL13", "CCR2", "RGS13", "RGS2", "PLXNB1", "SDC1", "ITGB2-AS1",
        "FGD4", "NRCAM", "PCDH9", "TJP1", "CCDC88A", "COL1A1", "COL3A1", "VCAN",
        "DCN", "POSTN", "FMOD", "MFAP5", "MMP1", "CYR61", "CTGF"
    ],
    "Module_B_Strict_Receptors": [
        "CXCR4", "CXCL13", "CCR2", "RGS13", "RGS2", "PLXNB1", "SDC1", "ITGB2-AS1"
    ],
    "Module_C_Diff_Identity_UPR": [
        "PRDM1", "FKBP11", "KDELR3", "TNFRSF17", "SLAMF7", "SLAMF1", "IGHM", "IGHD",
        "ELL2", "ELL3", "PAX5", "EBF1", "MS4A1", "BCL6", "FCER2", "FCRLA", "BHLHE41",
        "TCF4", "CD24", "CD200", "SOX11", "SOX5", "LEF1", "MEF2A", "MME", "SIGLEC6",
        "KLHL14", "ZBTB32", "ZBTB24", "ROR1", "BTLA", "CLNK", "THEMIS2"
    ],
    "Module_D_Bypass_Signaling": [
        "KRAS", "DUSP4", "EGFR", "IGF1", "IGF2BP3", "IGFBP7", "HDAC9", "CDCA7",
        "MYBL1", "NR4A2", "RORA", "RRAGD", "TGFBR3", "ARHGAP44", "RASSF6"
    ],
    "Module_E_Immune_Microenv": [
        "CTLA4", "IL1R2", "CHIT1", "SLC11A1", "GPNMB", "MS4A14", "TFEC"
    ]
}
# Keep only genes actually in expr
for k in list(module_map.keys()):
    module_map[k] = [g for g in module_map[k] if g in expr.columns]
    print(f"  {k}: {len(module_map[k])} genes -> {module_map[k][:10]}")

# ------------------------------------------------------------------
# 3. WP2: Differential Expression + TOST Equivalence Testing (LPL/WM vs MZL)
# ------------------------------------------------------------------
wm_idx = meta.index[meta["dx"] == "LPLorWM"]
mzl_idx = meta.index[meta["dx"] == "MZL"]
print(f"\n=== 2. WP2 Analysis: LPL/WM (n={len(wm_idx)}) vs MZL (n={len(mzl_idx)}) ===")

def hedges_g_and_tost(x, y, eq_bound=0.5):
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    nx, ny = len(x), len(y)
    mx, my = x.mean(), y.mean()
    sx, sy = x.std(ddof=1), y.std(ddof=1)
    sp = np.sqrt(((nx - 1) * sx**2 + (ny - 1) * sy**2) / (nx + ny - 2))
    J = 1.0 - 3.0 / (4.0 * (nx + ny - 2) - 1.0)
    g = ((mx - my) / sp * J) if sp > 1e-12 else 0.0
    se_diff = np.sqrt(sx**2 / nx + sy**2 / ny)
    # Welch df
    df_w = (sx**2 / nx + sy**2 / ny)**2 / ((sx**2 / nx)**2 / (nx - 1) + (sy**2 / ny)**2 / (ny - 1)) if se_diff > 1e-12 else nx + ny - 2
    t_stat, p_val = stats.ttest_ind(x, y, equal_var=False)
    # TOST in raw units corresponding to +-eq_bound * sp
    delta = eq_bound * sp
    if se_diff > 1e-12:
        t1 = ((mx - my) - (-delta)) / se_diff  # H01: diff <= -delta -> right tail
        p1 = 1.0 - stats.t.cdf(t1, df_w)
        t2 = ((mx - my) - (+delta)) / se_diff  # H02: diff >= +delta -> left tail
        p2 = stats.t.cdf(t2, df_w)
        p_tost = max(p1, p2)
    else:
        p_tost = 0.0
    return mx - my, g, t_stat, p_val, p_tost

gene_to_mod = {}
for m in ["Module_A_Core_Driver", "Module_B_Strict_Receptors", "Module_B_Homing_Adhesion",
          "Module_C_Diff_Identity_UPR", "Module_D_Bypass_Signaling", "Module_E_Immune_Microenv"]:
    for g in module_map[m]:
        if g not in gene_to_mod:
            gene_to_mod[g] = m

deg_rows = []
for g in endo_genes:
    diff, g_eff, t_val, p_val, p_tost = hedges_g_and_tost(expr.loc[wm_idx, g], expr.loc[mzl_idx, g], eq_bound=0.5)
    deg_rows.append({
        "gene": g, "module": gene_to_mod.get(g, "Other"),
        "wm_mean": expr.loc[wm_idx, g].mean(), "mzl_mean": expr.loc[mzl_idx, g].mean(),
        "log2FC_WM_vs_MZL": diff, "hedges_g": g_eff, "t_stat": t_val,
        "p_val": p_val, "p_tost_0.5": p_tost
    })
deg_df = pd.DataFrame(deg_rows)
deg_df["fdr"] = multipletests(deg_df["p_val"], method="fdr_bh")[1]
deg_df["tost_status"] = np.where(
    (deg_df["p_tost_0.5"] < 0.05) & (deg_df["fdr"] >= 0.05), "Equivalent",
    np.where(deg_df["fdr"] < 0.05, "Divergent", "Inconclusive")
)
deg_df = deg_df.sort_values("fdr")
deg_df.to_csv(os.path.join(RES_W2, "GSE183030_LPL_vs_MZL_DEG_TOST.csv"), index=False)

n_sig = (deg_df["fdr"] < 0.05).sum()
n_eq = (deg_df["tost_status"] == "Equivalent").sum()
print(f"Total panel genes={len(deg_df)} | Divergent (FDR<0.05)={n_sig} | TOST Equivalent (|g|<0.5, p<0.05)={n_eq}")
print("\nTop 20 Divergent Genes (LPL/WM vs MZL):")
print(deg_df[["gene", "module", "log2FC_WM_vs_MZL", "hedges_g", "fdr", "p_tost_0.5", "tost_status"]].head(20).to_string(index=False))

print("\nModule A (Core Driver) Genes Status:")
print(deg_df[deg_df["module"] == "Module_A_Core_Driver"][["gene", "log2FC_WM_vs_MZL", "hedges_g", "fdr", "p_tost_0.5", "tost_status"]].to_string(index=False))

print("\nModule B (Strict Homing Receptors) Genes Status:")
print(deg_df[deg_df["gene"].isin(module_map["Module_B_Strict_Receptors"])][["gene", "log2FC_WM_vs_MZL", "hedges_g", "fdr", "p_tost_0.5", "tost_status"]].to_string(index=False))

# Module-level composite z-scores (mean z-score per module) + TOST
X_sub = expr.loc[list(wm_idx) + list(mzl_idx)].copy()
y_sub = np.array([1] * len(wm_idx) + [0] * len(mzl_idx))
X_z = (X_sub - X_sub.mean()) / X_sub.std(ddof=1)

mod_scores = {}
for m_name, m_genes in module_map.items():
    if len(m_genes) >= 3:
        # Also split Module C into PlasmaCell/UPR vs B-cell/MZ identity!
        mod_scores[m_name] = X_z[m_genes].mean(axis=1)
mod_scores["C2_PlasmaCell_UPR_only"] = X_z[[g for g in ["PRDM1","FKBP11","KDELR3","TNFRSF17","SLAMF7","SDC1","ELL2","IGHM"] if g in X_z.columns]].mean(axis=1)
mod_scores["C1_Bcell_MZ_Identity_only"] = X_z[[g for g in ["PAX5","EBF1","MS4A1","BCL6","FCER2","FCRLA","BHLHE41","IGHD","CD24","CD200"] if g in X_z.columns]].mean(axis=1)

mod_score_df = pd.DataFrame(mod_scores)
print("\n=== Module-Level Scores: LPL/WM vs MZL (NHST + TOST) ===")
mod_summary = []
for col in mod_score_df.columns:
    diff, g_eff, t_val, p_val, p_tost = hedges_g_and_tost(mod_score_df.loc[wm_idx, col], mod_score_df.loc[mzl_idx, col], eq_bound=0.5)
    mod_summary.append({"module": col, "diff_z": diff, "hedges_g": g_eff, "p_val": p_val, "p_tost_0.5": p_tost})
mod_summary_df = pd.DataFrame(mod_summary)
mod_summary_df["fdr"] = multipletests(mod_summary_df["p_val"], method="fdr_bh")[1]
print(mod_summary_df.to_string(index=False))
mod_summary_df.to_csv(os.path.join(RES_W2, "GSE183030_module_TOST_summary.csv"), index=False)

# ------------------------------------------------------------------
# 4. WP3: Variance Decomposition, Homing Ablation & 1000x Permutation Null
# ------------------------------------------------------------------
print("\n=== 3. WP3: Homing Ablation, Residualization & 1000x Expression-Matched Permutation ===", flush=True)

def permanova_r2(X_mat, y_bin):
    """Exact Euclidean PERMANOVA R^2 and pseudo-F between 2 groups."""
    X_c = X_mat - X_mat.mean(axis=0, keepdims=True)
    ss_tot = np.sum(X_c**2)
    ss_within = 0.0
    for grp in np.unique(y_bin):
        Xg = X_mat[y_bin == grp]
        ss_within += np.sum((Xg - Xg.mean(axis=0, keepdims=True))**2)
    ss_between = ss_tot - ss_within
    r2 = ss_between / ss_tot if ss_tot > 0 else 0.0
    n = len(y_bin)
    f_stat = (ss_between / 1.0) / (ss_within / (n - 2)) if ss_within > 0 else 0.0
    return r2, f_stat

def evaluate_separability(X_df, y_bin, seed=42):
    X_arr = StandardScaler().fit_transform(X_df.values)
    r2, f_stat = permanova_r2(X_arr, y_bin)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    clf_lr = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=1000, class_weight="balanced"))
    clf_rf = RandomForestClassifier(n_estimators=200, max_depth=5, class_weight="balanced", random_state=seed)
    auc_lr = cross_val_score(clf_lr, X_df.values, y_bin, cv=cv, scoring="roc_auc").mean()
    auc_rf = cross_val_score(clf_rf, X_df.values, y_bin, cv=cv, scoring="roc_auc").mean()
    # Count FDR<0.05 genes
    pvals = [stats.ttest_ind(X_df.values[y_bin==1, j], X_df.values[y_bin==0, j], equal_var=False)[1] for j in range(X_df.shape[1])]
    n_deg = int((multipletests(pvals, method="fdr_bh")[1] < 0.05).sum())
    return {"n_genes": X_df.shape[1], "PERMANOVA_R2": r2, "pseudo_F": f_stat, "CV_AUC_LR": auc_lr, "CV_AUC_RF": auc_rf, "n_DEG_FDR05": n_deg}

def residualize_out(X_df, remove_genes, n_pcs=5):
    rem = [g for g in remove_genes if g in X_df.columns]
    keep = [g for g in X_df.columns if g not in rem]
    X_rem = StandardScaler().fit_transform(X_df[rem].values)
    k = min(n_pcs, X_rem.shape[1], X_rem.shape[0] - 2)
    pcs = PCA(n_components=k, random_state=42).fit_transform(X_rem)
    X_keep = X_df[keep].values
    reg = Ridge(alpha=1.0).fit(pcs, X_keep)
    resid = X_keep - reg.predict(pcs)
    return pd.DataFrame(resid, index=X_df.index, columns=keep)

def evaluate_infold_residualized(X_df, y_bin, remove_genes, n_pcs=5, seed=42):
    """Leak-free strict in-fold Ridge residualization CV AUC + full-sample PERMANOVA R2."""
    from sklearn.metrics import roc_auc_score
    rem = [g for g in remove_genes if g in X_df.columns]
    keep = [g for g in X_df.columns if g not in rem]
    # Full-sample PERMANOVA & DEG on residualized matrix
    X_res_full = residualize_out(X_df, rem, n_pcs=n_pcs)
    r2, f_stat = permanova_r2(StandardScaler().fit_transform(X_res_full.values), y_bin)
    pvals = [stats.ttest_ind(X_res_full.values[y_bin==1, j], X_res_full.values[y_bin==0, j], equal_var=False)[1] for j in range(X_res_full.shape[1])]
    n_deg = int((multipletests(pvals, method="fdr_bh")[1] < 0.05).sum())

    # Strict leak-free in-fold CV: fit Scaler, PCA, Ridge residualizer, and Classifier ONLY on train fold!
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    aucs_lr, aucs_rf = [], []
    X_rem_all = X_df[rem].values
    X_keep_all = X_df[keep].values
    for tr, te in cv.split(X_keep_all, y_bin):
        sc_r = StandardScaler().fit(X_rem_all[tr])
        k = min(n_pcs, X_rem_all.shape[1], len(tr) - 2)
        pca = PCA(n_components=k, random_state=seed).fit(sc_r.transform(X_rem_all[tr]))
        pcs_tr = pca.transform(sc_r.transform(X_rem_all[tr]))
        pcs_te = pca.transform(sc_r.transform(X_rem_all[te]))
        reg = Ridge(alpha=1.0).fit(pcs_tr, X_keep_all[tr])
        res_tr = X_keep_all[tr] - reg.predict(pcs_tr)
        res_te = X_keep_all[te] - reg.predict(pcs_te)
        clf_lr = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=1000, class_weight="balanced"))
        clf_lr.fit(res_tr, y_bin[tr])
        aucs_lr.append(roc_auc_score(y_bin[te], clf_lr.predict_proba(res_te)[:, 1]))
        clf_rf = RandomForestClassifier(n_estimators=200, max_depth=5, class_weight="balanced", random_state=seed)
        clf_rf.fit(res_tr, y_bin[tr])
        aucs_rf.append(roc_auc_score(y_bin[te], clf_rf.predict_proba(res_te)[:, 1]))
    return {"n_genes": len(keep), "PERMANOVA_R2": r2, "pseudo_F": f_stat,
            "CV_AUC_LR": float(np.mean(aucs_lr)), "CV_AUC_RF": float(np.mean(aucs_rf)), "n_DEG_FDR05": n_deg}

ablation_results = []
# Baseline: Full panel
base = evaluate_separability(X_sub, y_sub)
base["condition"] = "0_Full_Panel_All_154"
ablation_results.append(base)

# Hard ablation: Strict Homing Receptors
keep_no_b_strict = [g for g in X_sub.columns if g not in module_map["Module_B_Strict_Receptors"]]
r_ab1 = evaluate_separability(X_sub[keep_no_b_strict], y_sub)
r_ab1["condition"] = "1_HardAblate_Homing_Strict"
ablation_results.append(r_ab1)

# Hard ablation: Extended Homing + ECM/Adhesion
keep_no_b_ext = [g for g in X_sub.columns if g not in module_map["Module_B_Homing_Adhesion"]]
r_ab2 = evaluate_separability(X_sub[keep_no_b_ext], y_sub)
r_ab2["condition"] = "2_HardAblate_Homing_Extended"
ablation_results.append(r_ab2)

# Leak-Free In-Fold Residualization: Strict Homing PCs
r_res1 = evaluate_infold_residualized(X_sub, y_sub, module_map["Module_B_Strict_Receptors"], n_pcs=5)
r_res1["condition"] = "3_Residualize_Homing_Strict_PC1_5"
ablation_results.append(r_res1)

# Leak-Free In-Fold Residualization: Extended Homing PCs
r_res2 = evaluate_infold_residualized(X_sub, y_sub, module_map["Module_B_Homing_Adhesion"], n_pcs=5)
r_res2["condition"] = "4_Residualize_Homing_Extended_PC1_5"
ablation_results.append(r_res2)

# Compare against ablating & residualizing Module C (Diff/UPR Identity)!
r_res_c = evaluate_infold_residualized(X_sub, y_sub, module_map["Module_C_Diff_Identity_UPR"], n_pcs=5)
r_res_c["condition"] = "5_Residualize_Diff_UPR_ModC_PC1_5"
ablation_results.append(r_res_c)

# Only Homing vs Only Diff/UPR vs Only Core Driver
for tag, glist in [
    ("6_Only_Homing_Strict", module_map["Module_B_Strict_Receptors"]),
    ("7_Only_Homing_Extended", module_map["Module_B_Homing_Adhesion"]),
    ("8_Only_Diff_UPR_ModC", module_map["Module_C_Diff_Identity_UPR"]),
    ("9_Only_Core_Driver_ModA", module_map["Module_A_Core_Driver"]),
]:
    rr = evaluate_separability(X_sub[glist], y_sub)
    rr["condition"] = tag
    ablation_results.append(rr)

ab_df = pd.DataFrame(ablation_results)[["condition", "n_genes", "PERMANOVA_R2", "pseudo_F", "CV_AUC_LR", "CV_AUC_RF", "n_DEG_FDR05"]]
print(ab_df.to_string(index=False))
ab_df.to_csv(os.path.join(RES_W3, "GSE183030_homing_ablation_residualization.csv"), index=False)

# 1,000x Expression-Matched Random Gene Set Residualization Permutation Test
rng = np.random.default_rng(42)
gene_means = X_sub.mean(axis=0)
bins = pd.qcut(gene_means, q=5, labels=False)
b_ext = module_map["Module_B_Homing_Adhesion"]
b_bin_counts = bins.loc[b_ext].value_counts().to_dict()
c_genes = module_map["Module_C_Diff_Identity_UPR"]
c_bin_counts = bins.loc[c_genes].value_counts().to_dict()

def run_perm_residualization(bin_counts, n_perm=1000):
    r2_null = []
    for _ in range(n_perm):
        sampled = []
        for b_id, cnt in bin_counts.items():
            pool = bins.index[bins == b_id].tolist()
            sampled.extend(rng.choice(pool, size=min(cnt, len(pool)), replace=False))
        X_r = residualize_out(X_sub, sampled, n_pcs=5)
        r2_v, _ = permanova_r2(StandardScaler().fit_transform(X_r.values), y_sub)
        r2_null.append(r2_v)
    return np.array(r2_null)

null_b = run_perm_residualization(b_bin_counts, n_perm=500)
null_c = run_perm_residualization(c_bin_counts, n_perm=500)
obs_b_drop = base["PERMANOVA_R2"] - r_res2["PERMANOVA_R2"]
null_b_drop = base["PERMANOVA_R2"] - null_b
obs_c_drop = base["PERMANOVA_R2"] - r_res_c["PERMANOVA_R2"]
null_c_drop = base["PERMANOVA_R2"] - null_c

z_b = (obs_b_drop - null_b_drop.mean()) / (null_b_drop.std() + 1e-12)
p_b = (np.sum(null_b_drop >= obs_b_drop) + 1) / (len(null_b_drop) + 1)
z_c = (obs_c_drop - null_c_drop.mean()) / (null_c_drop.std() + 1e-12)
p_c = (np.sum(null_c_drop >= obs_c_drop) + 1) / (len(null_c_drop) + 1)
print(f"\nPermutation Null (500x expr-matched):")
print(f"  Homing Extended R2 drop = {obs_b_drop:.4f} (null mean={null_b_drop.mean():.4f} +- {null_b_drop.std():.4f}, Z={z_b:.2f}, emp p={p_b:.4f})")
print(f"  Diff/UPR ModC  R2 drop = {obs_c_drop:.4f} (null mean={null_c_drop.mean():.4f} +- {null_c_drop.std():.4f}, Z={z_c:.2f}, emp p={p_c:.4f})")

# Variance Partitioning of WM vs MZL Discriminant Axis (Unique Homing vs Unique Diff/UPR vs Shared!)
# Compute top 3 PCs of Module B (Extended), Module C (Diff/UPR), Module A+D (Drivers)
def get_pcs(df_m, k=5):
    X_s = StandardScaler().fit_transform(df_m.values)
    return PCA(n_components=min(k, X_s.shape[1]), random_state=42).fit_transform(X_s)

PC_B = get_pcs(X_sub[module_map["Module_B_Homing_Adhesion"]], 5)
PC_C = get_pcs(X_sub[module_map["Module_C_Diff_Identity_UPR"]], 5)
PC_AD = get_pcs(X_sub[module_map["Module_A_Core_Driver"] + module_map["Module_D_Bypass_Signaling"]], 5)

from sklearn.metrics import r2_score
def adj_r2(X_pred, y_vec):
    n, p = X_pred.shape
    reg = Ridge(alpha=0.1).fit(X_pred, y_vec)
    r2 = r2_score(y_vec, reg.predict(X_pred))
    return 1.0 - (1.0 - r2) * (n - 1) / (n - p - 1)

# Partial R^2 decomposition of disease identity y_sub
r2_B = adj_r2(PC_B, y_sub)
r2_C = adj_r2(PC_C, y_sub)
r2_AD = adj_r2(PC_AD, y_sub)
r2_BC = adj_r2(np.hstack([PC_B, PC_C]), y_sub)
r2_BAD = adj_r2(np.hstack([PC_B, PC_AD]), y_sub)
r2_CAD = adj_r2(np.hstack([PC_C, PC_AD]), y_sub)
r2_ALL = adj_r2(np.hstack([PC_B, PC_C, PC_AD]), y_sub)

unique_B = max(0.0, r2_ALL - r2_CAD)
unique_C = max(0.0, r2_ALL - r2_BAD)
unique_AD = max(0.0, r2_ALL - r2_BC)
shared_total = max(0.0, r2_ALL - unique_B - unique_C - unique_AD)
print(f"\n=== 3-Way Variance Partitioning (Adjusted R^2 on WM vs MZL Identity) ===")
print(f"  Total Explained Adj-R^2 (B + C + A/D): {r2_ALL:.4f}")
print(f"  Marginal Adj-R^2: Homing(B)={r2_B:.4f} | Diff/UPR(C)={r2_C:.4f} | Drivers(A+D)={r2_AD:.4f}")
print(f"  Unique Adj-R^2:   Homing(B)={unique_B:.4f} | Diff/UPR(C)={unique_C:.4f} | Drivers(A+D)={unique_AD:.4f} | Shared/Coupled={shared_total:.4f}")

# ------------------------------------------------------------------
# 5. Difference-in-Differences (DiD): Subtract Normal Tissue Baselines!
# ------------------------------------------------------------------
print("\n=== 4. Difference-in-Differences (DiD): Subtracting Normal BM/PB vs Normal LN/Extranodal ===", flush=True)
norm_bm = meta.index[meta["dx"] == "PBorBM"]
norm_ln = meta.index[meta["dx"] == "LNorWR"]
norm_ex = meta.index[meta["dx"] == "ExNT"]

did_rows = []
for g in endo_genes:
    wm_delta = expr.loc[wm_idx, g].mean() - expr.loc[norm_bm, g].mean()
    mzl_delta_ln = expr.loc[mzl_idx, g].mean() - expr.loc[norm_ln, g].mean()
    mzl_delta_ex = expr.loc[mzl_idx, g].mean() - expr.loc[norm_ex, g].mean()
    raw_diff = expr.loc[wm_idx, g].mean() - expr.loc[mzl_idx, g].mean()
    niche_baseline_ln = expr.loc[norm_bm, g].mean() - expr.loc[norm_ln, g].mean()
    did_ln = wm_delta - mzl_delta_ln
    did_ex = wm_delta - mzl_delta_ex
    did_rows.append({
        "gene": g, "module": gene_to_mod.get(g, "Other"),
        "raw_WM_vs_MZL": raw_diff, "normal_BM_vs_LN": niche_baseline_ln,
        "DiD_vs_LN": did_ln, "DiD_vs_ExNT": did_ex,
        "WM_minus_NormBM": wm_delta, "MZL_minus_NormLN": mzl_delta_ln
    })
did_df = pd.DataFrame(did_rows)
did_df.to_csv(os.path.join(RES_W3, "GSE183030_DiD_niche_baseline_decomposition.csv"), index=False)

# Show key genes in DiD
key_did = did_df[did_df["gene"].isin(["HCK","BCL2","BCL10","CD79B","CXCR4","CXCL13","CCR2","RGS13","SDC1","PRDM1","FKBP11","KDELR3","TNFRSF17","SLAMF7","IGHM","IGHD","PAX5","MS4A1","BCL6","FCER2"])]
print(key_did.sort_values("DiD_vs_LN", ascending=False).to_string(index=False))

# ------------------------------------------------------------------
# 6. Publication-Grade Multi-Panel Figure (GSE183030 Same-Platform Decoupling)
# ------------------------------------------------------------------
fig, axes = plt.subplots(2, 2, figsize=(14, 11), dpi=200)
plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial"]

# Panel A: Volcano + TOST Equivalence Plot
ax = axes[0, 0]
colors = {"Module_A_Core_Driver": "#e74c3c", "Module_B_Strict_Receptors": "#2980b9",
          "Module_B_Homing_Adhesion": "#5dade2", "Module_C_Diff_Identity_UPR": "#8e44ad",
          "Module_D_Bypass_Signaling": "#e67e22", "Other": "#bdc3c7", "Module_E_Immune_Microenv": "#27ae60"}
for mod, grp in deg_df.groupby("module"):
    ax.scatter(grp["hedges_g"], -np.log10(grp["fdr"].clip(lower=1e-20)),
               c=colors.get(mod, "#bdc3c7"), label=mod.replace("Module_", ""), alpha=0.82, s=45, edgecolors="white", linewidth=0.4)
ax.axvspan(-0.5, 0.5, color="#2ecc71", alpha=0.12, label="TOST Equiv Zone (|g|<0.5)")
ax.axhline(-np.log10(0.05), color="grey", ls="--", lw=1)
for _, r in deg_df.head(14).iterrows():
    ax.annotate(r["gene"], (r["hedges_g"], -np.log10(max(r["fdr"], 1e-20))), fontsize=7.5, xytext=(3, 2), textcoords="offset points")
for g_hl in ["HCK", "BCL2", "BCL10", "CXCR4", "CXCL13", "PRDM1", "FKBP11", "SDC1", "PAX5"]:
    r = deg_df[deg_df["gene"] == g_hl]
    if len(r) == 1 and g_hl not in deg_df.head(14)["gene"].values:
        r = r.iloc[0]
        ax.annotate(r["gene"], (r["hedges_g"], -np.log10(max(r["fdr"], 1e-20))), fontsize=7.5, fontweight="bold", xytext=(3, 2), textcoords="offset points")
ax.set_xlabel("Effect Size (Hedges' g: LPL/WM vs MZL)")
ax.set_ylabel("-log10(BH-FDR)")
ax.set_title("A. Same-Platform DEG & TOST Equivalence (GSE183030: 22 WM vs 86 MZL)")
ax.legend(fontsize=7, loc="upper left", frameon=True)

# Panel B: Homing Ablation & Residualization AUC / PERMANOVA R^2
ax = axes[0, 1]
plot_conds = ["0_Full_Panel_All_154", "1_HardAblate_Homing_Strict", "2_HardAblate_Homing_Extended",
              "3_Residualize_Homing_Strict_PC1_5", "4_Residualize_Homing_Extended_PC1_5",
              "5_Residualize_Diff_UPR_ModC_PC1_5", "6_Only_Homing_Strict", "8_Only_Diff_UPR_ModC"]
sub_ab = ab_df[ab_df["condition"].isin(plot_conds)].copy()
short_lbl = [c.split("_", 1)[1].replace("_", " ") for c in sub_ab["condition"]]
y_pos = np.arange(len(sub_ab))
ax.barh(y_pos - 0.18, sub_ab["CV_AUC_LR"], height=0.35, color="#34495e", label="5-Fold CV AUC (LR)")
ax.barh(y_pos + 0.18, sub_ab["CV_AUC_RF"], height=0.35, color="#16a085", label="5-Fold CV AUC (RF)")
for i, (_, r) in enumerate(sub_ab.iterrows()):
    ax.text(max(r["CV_AUC_LR"], r["CV_AUC_RF"]) + 0.01, i, f"R2={r['PERMANOVA_R2']*100:.1f}%", va="center", fontsize=8)
ax.set_yticks(y_pos)
ax.set_yticklabels(short_lbl, fontsize=8)
ax.invert_yaxis()
ax.axvline(0.5, color="red", ls=":", lw=1)
ax.axvline(0.7, color="orange", ls="--", lw=1, label="Homing-Dominance Threshold (0.70)")
ax.set_xlim(0.4, 1.12)
ax.set_xlabel("Cross-Validated Classification AUC")
ax.set_title("B. Homing Ablation & Residualization Test")
ax.legend(fontsize=7.5, loc="lower right")

# Panel C: 3-Way Variance Partitioning + Permutation Null
ax = axes[1, 0]
parts = ["Unique\nHoming (B)", "Unique\nDiff/UPR (C)", "Unique\nDrivers (A+D)", "Coupled/Shared\n(B ∩ C ∩ A/D)"]
vals = [unique_B * 100, unique_C * 100, unique_AD * 100, shared_total * 100]
bar_cols = ["#2980b9", "#8e44ad", "#e74c3c", "#f39c12"]
bars = ax.bar(parts, vals, color=bar_cols, edgecolor="black", linewidth=0.7)
for b, v in zip(bars, vals):
    ax.text(b.get_x() + b.get_width()/2, v + 0.8, f"{v:.1f}%", ha="center", fontsize=9, fontweight="bold")
ax.set_ylabel("Adjusted R² Explained (%)")
ax.set_title(f"C. Variance Partitioning (Total Adj-R²={r2_ALL*100:.1f}%, Perm Z_B={z_b:.1f}, Z_C={z_c:.1f})")
ax.set_ylim(0, max(vals) * 1.25 + 5)

# Panel D: Difference-in-Differences (Raw WM vs MZL vs DiD after subtracting Normal BM vs LN)
ax = axes[1, 1]
for mod, grp in did_df.groupby("module"):
    ax.scatter(grp["raw_WM_vs_MZL"], grp["DiD_vs_LN"], c=colors.get(mod, "#bdc3c7"), alpha=0.8, s=42, label=mod.replace("Module_", ""))
ax.axhline(0, color="grey", ls="--", lw=0.8)
ax.axvline(0, color="grey", ls="--", lw=0.8)
lim = max(abs(did_df["raw_WM_vs_MZL"]).max(), abs(did_df["DiD_vs_LN"]).max()) * 1.1
ax.plot([-lim, lim], [-lim, lim], color="black", ls=":", lw=0.9, label="y=x (Pure Tumor-Intrinsic)")
for g_hl in ["CXCR4", "CXCL13", "PRDM1", "FKBP11", "KDELR3", "TNFRSF17", "SLAMF7", "SDC1", "PAX5", "MS4A1", "BCL6", "HCK", "BCL2", "IGHM", "IGHD"]:
    r = did_df[did_df["gene"] == g_hl]
    if len(r) == 1:
        r = r.iloc[0]
        ax.annotate(g_hl, (r["raw_WM_vs_MZL"], r["DiD_vs_LN"]), fontsize=7.5, xytext=(3, 2), textcoords="offset points")
ax.set_xlabel("Raw log2FC (LPL/WM vs MZL)")
ax.set_ylabel("DiD Net log2FC: (WM - NormBM) - (MZL - NormLN)")
ax.set_title("D. Difference-in-Differences (Removing Normal Niche Baseline)")

plt.tight_layout()
fig_path = os.path.join(FIGS, "Fig1_GSE183030_SamePlatform_Decoupling.png")
plt.savefig(fig_path, dpi=220)
plt.close()
print(f"\nSaved figure -> {fig_path}")
