"""
WP8 Part 3 (15e):
  1. Model 8.6: Real Primary Human 64-Drug Ex Vivo Pharmacogenomic Decoupling (PACE, Dietrich JCI 2018):
       - 7-group ex vivo viability comparison:
           LPL_MYD88+ (n=3), LPL_MYD88_WT (n=1), MZL_WT (n=4/6), MCL (n=10),
           CLL_MYD88+ (n=5), M_CLL_WT (n=98), U_CLL_WT (n=80)
       - Cross-entity MYD88+ drug sensitivity alignment:
           Does (CLL_MYD88+ vs M_CLL_WT) shift toward (LPL_MYD88+ vs MZL)?
       - Matched Bulk RNA-seq + Real Ex Vivo 64-Drug Multivariate Attribution Regression (n~120 primary CLL):
           Real_ExVivo_Sens ~ IGHV_U + MYD88 + TP53 + C2_Diff + B_Homing + D1_BCR_PI3K
           + Variance Partitioning of real primary drug sensitivity!
  2. Model 8.4b: Dual-Layer DNA Methylation Decoupling:
       - GSE237299 (Blood 2026): Pan-entity MCF1 (CLL 57, LPL 14, MCL, HCL, PCN) vs MCF2 (NMZL 13/14, FL, DLBCL, BL)
         + Anatomical site invariance audit (PB/BM vs LN vs Soft tissue)
       - PACE 450K Primary Human CLL Methylation (5,000 most variable CpGs x 196 CLL: 5 MYD88+ vs M-CLL WT vs U-CLL WT):
         Type-III PERMANOVA of Cell-of-Origin (IGHV M vs U) vs MYD88 Genotype vs TP53!
"""
from pathlib import Path
import os
import json
import warnings
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests
import statsmodels.api as sm
import rdata

warnings.filterwarnings("ignore")

PROJ = str(Path(__file__).resolve().parent.parent)
META = os.path.join(PROJ, "data", "metadata")
WP7D = os.path.join(PROJ, "data", "wp7_pharma", "BloodCancerMultiOmics2017", "data")
WP8D = os.path.join(PROJ, "data", "wp8_extended")
OUT  = os.path.join(PROJ, "results", "wp8_factorial_cll")
os.makedirs(OUT, exist_ok=True)

with open(os.path.join(META, "five_module_genes.json"), "r", encoding="utf-8") as f:
    mod_json = json.load(f)["modules"]
submodules = {sk: sorted(set(sg)) for mv in mod_json.values() for sk, sg in mv["submodules"].items()}

def hedges_g(x, y):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    y = np.asarray(y, float); y = y[np.isfinite(y)]
    if len(x) < 2 or len(y) < 2: return np.nan
    nx, ny = len(x), len(y)
    sp = np.sqrt(((nx-1)*np.var(x, ddof=1) + (ny-1)*np.var(y, ddof=1)) / (nx+ny-2))
    if sp == 0: return 0.0
    J = 1 - 3 / (4*(nx+ny-2) - 1)
    return float(J * (np.mean(x) - np.mean(y)) / sp)

def blom_rank_z_cols(df):
    out = pd.DataFrame(index=df.index, columns=df.columns, dtype=float)
    n = df.shape[0]
    for c in df.columns:
        r = stats.rankdata(df[c].values, method="average")
        out[c] = stats.norm.ppf((r - 0.375) / (n + 0.25))
    return out

# ==============================================================================
# 1. PACE 64-Drug Ex Vivo Viability Across 7 Entity x Genotype Subgroups
# ==============================================================================
print("=== 1. PACE Primary Human 64-Drug Ex Vivo Analysis (7 Entity x Genotype Groups) ===", flush=True)
drugs = rdata.read_rda(os.path.join(WP7D, "drugs.RData"))["drugs"]
pm    = rdata.read_rda(os.path.join(WP7D, "patmeta.RData"))["patmeta"]
mut_o = rdata.read_rda(os.path.join(WP7D, "mutCOM.RData"))["mutCOM"]
mut_x = mut_o.assayData["binary"]
mut_df = pd.DataFrame(mut_x.values, index=mut_x.coords["dim_0"].values, columns=mut_x.coords["dim_1"].values)
drpar = rdata.read_rda(os.path.join(WP7D, "drpar.RData"))["drpar"]
via_x = drpar.assayData["viaraw.1_5"]
via_df = pd.DataFrame(via_x.values, index=via_x.coords["dim_0"].values, columns=via_x.coords["dim_1"].values)

meta = pm.join(mut_df[[c for c in ["MYD88", "TP53", "NOTCH1", "SF3B1", "BRAF", "BIRC3", "ATM"] if c in mut_df.columns]], how="left")
common_pts = [p for p in via_df.columns if p in meta.index]
via_df = via_df[common_pts]
meta   = meta.loc[common_pts].copy()

# Sensitivity = 1 - viability (so HIGHER = MORE sensitive!)
sens_df = 1.0 - via_df

groups = {
    "LPL_MYD88_Pos": meta.index[(meta["Diagnosis"] == "LPL") & (meta["MYD88"] == 1)].tolist(),
    "LPL_MYD88_WT":  meta.index[(meta["Diagnosis"] == "LPL") & (meta["MYD88"] == 0)].tolist(),
    "MZL_All":       meta.index[meta["Diagnosis"] == "MZL"].tolist(),
    "MZL_MYD88_WT":  meta.index[(meta["Diagnosis"] == "MZL") & (meta["MYD88"] == 0)].tolist(),
    "MCL":           meta.index[meta["Diagnosis"] == "MCL"].tolist(),
    "CLL_MYD88_Pos": meta.index[(meta["Diagnosis"] == "CLL") & (meta["MYD88"] == 1)].tolist(),
    "M_CLL_WT":      meta.index[(meta["Diagnosis"] == "CLL") & (meta["MYD88"] == 0) & (meta["IGHV"] == "M")].tolist(),
    "U_CLL_WT":      meta.index[(meta["Diagnosis"] == "CLL") & (meta["MYD88"] == 0) & (meta["IGHV"] == "U")].tolist(),
    "M_CLL_WT_TP53WT": meta.index[(meta["Diagnosis"] == "CLL") & (meta["MYD88"] == 0) & (meta["IGHV"] == "M") & (meta["TP53"] == 0)].tolist(),
    "U_CLL_WT_TP53WT": meta.index[(meta["Diagnosis"] == "CLL") & (meta["MYD88"] == 0) & (meta["IGHV"] == "U") & (meta["TP53"] == 0)].tolist(),
}
print("PACE Ex Vivo Group Counts:", {k: len(v) for k, v in groups.items()}, flush=True)

rows = []
for did in sens_df.index:
    if did not in drugs.index:
        continue
    s = sens_df.loc[did]
    rec = {
        "drug_id": did,
        "drug_name": str(drugs.loc[did, "name"]),
        "target": str(drugs.loc[did, "main_targets"]),
        "category": str(drugs.loc[did, "target_category"]),
    }
    for gk, gids in groups.items():
        vals = s.loc[gids].dropna().values
        rec[f"sens_{gk}"] = float(np.mean(vals)) if len(vals) > 0 else np.nan
    # Key pairwise contrasts (higher g => group 1 MORE sensitive!)
    v_c88 = s.loc[groups["CLL_MYD88_Pos"]].dropna().values
    v_mc  = s.loc[groups["M_CLL_WT_TP53WT"]].dropna().values
    v_uc  = s.loc[groups["U_CLL_WT_TP53WT"]].dropna().values
    v_l88 = s.loc[groups["LPL_MYD88_Pos"]].dropna().values
    v_lwt = s.loc[groups["LPL_MYD88_WT"]].dropna().values
    v_mzl = s.loc[groups["MZL_All"]].dropna().values
    rec["g_CLL88_vs_MCLL"] = hedges_g(v_c88, v_mc)
    rec["p_CLL88_vs_MCLL"] = float(stats.mannwhitneyu(v_c88, v_mc)[1]) if len(v_c88)>=3 and len(v_mc)>=3 else np.nan
    rec["g_UCLL_vs_MCLL"]  = hedges_g(v_uc, v_mc)
    rec["p_UCLL_vs_MCLL"]  = float(stats.mannwhitneyu(v_uc, v_mc)[1]) if len(v_uc)>=3 and len(v_mc)>=3 else np.nan
    rec["g_LPL88_vs_MZL"]  = hedges_g(v_l88, v_mzl)
    rec["p_LPL88_vs_MZL"]  = float(stats.mannwhitneyu(v_l88, v_mzl)[1]) if len(v_l88)>=2 and len(v_mzl)>=2 else np.nan
    rec["g_LPL88_vs_MCLL"] = hedges_g(v_l88, v_mc)
    rec["p_LPL88_vs_MCLL"] = float(stats.mannwhitneyu(v_l88, v_mc)[1]) if len(v_l88)>=2 and len(v_mc)>=3 else np.nan
    rec["diff_LPL88_minus_LPLWT"] = (float(np.mean(v_l88)) - float(np.mean(v_lwt))) if (len(v_l88)>=1 and len(v_lwt)>=1) else np.nan
    rows.append(rec)

df_p = pd.DataFrame(rows)
for pc in ["p_CLL88_vs_MCLL", "p_UCLL_vs_MCLL", "p_LPL88_vs_MZL", "p_LPL88_vs_MCLL"]:
    mask = df_p[pc].notna()
    df_p.loc[mask, pc.replace("p_", "FDR_")] = multipletests(df_p.loc[mask, pc], method="fdr_bh")[1]
df_p.to_csv(os.path.join(OUT, "WP8_Model8_6_PACE_64Drug_7Group_ExVivo_Decoupling.csv"), index=False)

# Cross-entity MYD88 drug sensitivity correlation!
valid_corr = df_p.dropna(subset=["g_CLL88_vs_MCLL", "g_LPL88_vs_MZL", "g_UCLL_vs_MCLL", "diff_LPL88_minus_LPLWT"])
r1, p1 = stats.spearmanr(valid_corr["g_CLL88_vs_MCLL"], valid_corr["g_LPL88_vs_MZL"])
r2, p2 = stats.spearmanr(valid_corr["g_CLL88_vs_MCLL"], valid_corr["diff_LPL88_minus_LPLWT"])
r3, p3 = stats.spearmanr(valid_corr["g_CLL88_vs_MCLL"], valid_corr["g_UCLL_vs_MCLL"])
r4, p4 = stats.spearmanr(valid_corr["g_LPL88_vs_MCLL"], valid_corr["g_LPL88_vs_MZL"])
print(f"\nCross-Entity 64-Drug Ex Vivo Sensitivity Profile Alignment:")
print(f"  (CLL_MYD88+ vs M-CLL_WT) vs (LPL_MYD88+ vs MZL):       Spearman rho={r1:+.3f}, p={p1:.4g}")
print(f"  (CLL_MYD88+ vs M-CLL_WT) vs (LPL_MYD88+ vs LPL_WT):    Spearman rho={r2:+.3f}, p={p2:.4g}")
print(f"  (CLL_MYD88+ vs M-CLL_WT) vs (U-CLL_WT vs M-CLL_WT):    Spearman rho={r3:+.3f}, p={p3:.4g}")
print(f"  (LPL_MYD88+ vs M-CLL_WT) vs (LPL_MYD88+ vs MZL):       Spearman rho={r4:+.3f}, p={p4:.4g}")

key_drugs = ["ibrutinib", "idelalisib", "duvelisib", "venetoclax", "navitoclax", "bortezomib",
             "thapsigargin", "dasatinib", "fludarabine", "nutlin-3", "AZD7762", "SGI-1776", "selumetinib", "AT13387", "everolimus"]
sub_kd = df_p[df_p["drug_name"].str.lower().isin([d.lower() for d in key_drugs])]
print("\nKey Clinical/Mechanistic Drugs Across 7 Primary Ex Vivo Groups (Sensitivity = 1 - Viability, higher = more sensitive):")
print(sub_kd[["drug_name", "target", "sens_LPL_MYD88_Pos", "sens_LPL_MYD88_WT", "sens_MZL_All",
              "sens_CLL_MYD88_Pos", "sens_M_CLL_WT", "sens_U_CLL_WT", "g_CLL88_vs_MCLL", "p_CLL88_vs_MCLL"]].round(3).to_string(index=False), flush=True)

print("\nTop Drugs Specifically Sensitized in Primary CLL_MYD88+ (n=5) vs M-CLL_WT (n=93):")
print(df_p.sort_values("g_CLL88_vs_MCLL", ascending=False)[["drug_name", "target", "sens_CLL_MYD88_Pos", "sens_M_CLL_WT", "sens_LPL_MYD88_Pos", "g_CLL88_vs_MCLL", "p_CLL88_vs_MCLL"]].head(10).round(3).to_string(index=False), flush=True)

# ==============================================================================
# 2. Matched Primary CLL Bulk RNA-seq + Real 64-Drug Ex Vivo Multivariate Attribution Regression!
# ==============================================================================
print("\n=== 2. Multivariate Attribution Regression on Matched Primary CLL RNA-seq + Ex Vivo Drugs ===", flush=True)
pace_cnt = pd.read_csv(os.path.join(WP8D, "PACE_dds_counts.tsv.gz"), sep="\t", index_col=0)
pace_gm  = pd.read_csv(os.path.join(WP8D, "PACE_dds_gene_meta.csv")).set_index("gene_id")
pace_cd  = pd.read_csv(os.path.join(WP8D, "PACE_dds_colData.csv"))
pace_cd["SampleID"] = pace_cd["SampleID"].astype(str)
pace_cnt.columns = pace_cnt.columns.astype(str)
pace_cnt.columns = [pace_cd.set_index("SampleID")["PatID"].to_dict().get(c, c) for c in pace_cnt.columns]
pace_cnt = pace_cnt.loc[:, ~pace_cnt.columns.duplicated()]
syms = pace_gm.reindex(pace_cnt.index)["symbol"].fillna("").astype(str).str.strip().str.upper()
pace_cnt_s = pace_cnt.loc[syms != ""].copy()
pace_cnt_s.index = syms.loc[syms != ""].values
pace_cnt_s = pace_cnt_s.groupby(pace_cnt_s.index).sum()
pace_cnt_s = pace_cnt_s.loc[(pace_cnt_s > 5).sum(axis=1) >= 10]
pace_logcpm = np.log2(pace_cnt_s.div(pace_cnt_s.sum(axis=0), axis=1) * 1e6 + 1.0)

rz_pace = blom_rank_z_cols(pace_logcpm)
pace_sm = pd.DataFrame({sk: rz_pace.loc[[g for g in sg if g in rz_pace.index]].mean(axis=0)
                        for sk, sg in submodules.items() if len([g for g in sg if g in rz_pace.index]) >= 3})

ov_cll_rd = sorted(set(pace_sm.index) & set(sens_df.columns) & set(meta.index))
print(f"Matched Primary Human CLL with BOTH CD19+ RNA-seq & 64-Drug Ex Vivo Screen: n={len(ov_cll_rd)}", flush=True)

reg_df = pd.DataFrame(index=ov_cll_rd)
reg_df["IGHV_U"] = (meta.loc[ov_cll_rd, "IGHV"] == "U").astype(float)
reg_df.loc[meta.loc[ov_cll_rd, "IGHV"].isna(), "IGHV_U"] = np.nan
reg_df["MYD88"] = meta.loc[ov_cll_rd, "MYD88"].astype(float)
reg_df["TP53"]  = meta.loc[ov_cll_rd, "TP53"].astype(float)
reg_df["C2_Diff"] = stats.zscore(pace_sm.loc[ov_cll_rd, "C2_PlasmaCell_UPR_Secretory"])
reg_df["C1_MZ"]   = stats.zscore(pace_sm.loc[ov_cll_rd, "C1_MarginalZone_MBC_Identity"])
reg_df["B_Homing"] = stats.zscore(pace_sm.loc[ov_cll_rd, ["B1_BM_Homing_WM_Axis", "B2_MZ_Mucosal_Homing_MZL_Axis", "B3_Migration_Trafficking_Effectors"]].mean(axis=1))
reg_df["D1_BCR"]  = stats.zscore(pace_sm.loc[ov_cll_rd, "D1_BCR_PI3K_AKT_mTOR"])

reg_rows = []
preds = ["IGHV_U", "MYD88", "TP53", "C2_Diff", "B_Homing", "D1_BCR"]
for did in sens_df.index:
    if did not in drugs.index: continue
    dname = str(drugs.loc[did, "name"])
    y = sens_df.loc[did, ov_cll_rd].astype(float)
    df_m = reg_df[preds].copy()
    df_m["y"] = y
    df_m = df_m.dropna()
    if len(df_m) < 40: continue
    X = sm.add_constant(df_m[preds])
    fit = sm.OLS(df_m["y"], X).fit()
    # Partial R2 (marginal delta R2 when dropping each predictor)
    r2_full = fit.rsquared
    rec = {"drug_id": did, "drug_name": dname, "target": str(drugs.loc[did, "main_targets"]), "n": len(df_m), "R2_full": r2_full}
    for pr in preds:
        X_red = sm.add_constant(df_m[[p for p in preds if p != pr]])
        rec[f"dR2_{pr}"] = r2_full - sm.OLS(df_m["y"], X_red).fit().rsquared
        rec[f"beta_{pr}"] = float(fit.params[pr])
        rec[f"p_{pr}"]    = float(fit.pvalues[pr])
    reg_rows.append(rec)

reg_out = pd.DataFrame(reg_rows).sort_values("R2_full", ascending=False)
reg_out.to_csv(os.path.join(OUT, "WP8_Model8_6_PrimaryCLL_ExVivo_Multivariate_Attribution.csv"), index=False)
print("\nTop Real Primary Human Ex Vivo Drugs Explained by IGHV/TP53/MYD88/Diff/Homing (Marginal Delta-R2):")
print(reg_out[["drug_name", "target", "n", "R2_full", "dR2_IGHV_U", "dR2_TP53", "dR2_MYD88", "dR2_C2_Diff", "dR2_B_Homing", "dR2_D1_BCR"]].head(15).round(4).to_string(index=False), flush=True)
print("\nMean Marginal Delta-R2 across ALL 64 Real Primary Human Ex Vivo Drugs:")
print(reg_out[[f"dR2_{p}" for p in preds]].mean().round(4).to_string(), flush=True)

# ==============================================================================
# 3. Model 8.4b: Dual-Layer DNA Methylation Decoupling (GSE237299 + PACE 450K)
# ==============================================================================
print("\n=== 3A. GSE237299 (Blood 2026) Pan-Entity DNA Methylation MCF1 vs MCF2 & Site Invariance ===", flush=True)
df_m237 = pd.read_csv(os.path.join(PROJ, "data", "raw", "GSE237299_sample_descriptions.txt.gz"), sep="\t", encoding="latin1")
ref237 = df_m237[df_m237["Group"] == "Ref set"].copy()
ref237["MCF"] = ref237["Unnamed: 16"].fillna("NA").astype(str)
ref237["Entity"] = ref237["description"].astype(str)
ct_mcf = pd.crosstab(ref237["Entity"], ref237["MCF"])
ct_mcf.to_csv(os.path.join(OUT, "WP8_Model8_4b_GSE237299_PanEntity_MCF_Crosstab.csv"))

# Exact Fisher tests for CLL, LPL, NMZL
n_cll_1 = int(ct_mcf.loc["CLL", "MCF1"]); n_cll_tot = int(ct_mcf.loc["CLL"].sum())
n_lpl_1 = int(ct_mcf.loc["LPL", "MCF1"]); n_lpl_tot = int(ct_mcf.loc["LPL"].sum())
n_nmzl_1 = int(ct_mcf.loc["NMZL", "MCF1"]); n_nmzl_2 = int(ct_mcf.loc["NMZL", "MCF2"]); n_nmzl_tot = int(ct_mcf.loc["NMZL"].sum())
_, p_lpl_nmzl = stats.fisher_exact([[n_lpl_1, n_lpl_tot - n_lpl_1], [n_nmzl_1, n_nmzl_tot - n_nmzl_1]])
_, p_cll_nmzl = stats.fisher_exact([[n_cll_1, n_cll_tot - n_cll_1], [n_nmzl_1, n_nmzl_tot - n_nmzl_1]])
print(f"  GSE237299 Ref Set: CLL={n_cll_1}/{n_cll_tot} MCF1; LPL={n_lpl_1}/{n_lpl_tot} MCF1; NMZL={n_nmzl_1}/{n_nmzl_tot} MCF1 ({n_nmzl_2}/{n_nmzl_tot} MCF2)")
print(f"  Fisher p (LPL vs NMZL) = {p_lpl_nmzl:.3e} | Fisher p (CLL vs NMZL) = {p_cll_nmzl:.3e}")

# Site invariance audit inside GSE237299 for CLL, LPL, NMZL
sub_site = ref237[ref237["Entity"].isin(["CLL", "LPL", "NMZL"])].copy()
sub_site["Site"] = sub_site["source name"].astype(str).str.strip().str.lower()
site_ct = pd.crosstab([sub_site["Entity"], sub_site["MCF"]], sub_site["Site"])
site_ct.to_csv(os.path.join(OUT, "WP8_Model8_4b_GSE237299_Site_Invariance.csv"))
print("  Site Invariance (Entity x MCF vs Anatomical Tissue):")
print(site_ct.to_string(), flush=True)

print("\n=== 3B. PACE 450K Primary Human CLL Methylation (5,000 Top-Var CpGs x 196 CLL): Cell-of-Origin (IGHV) vs MYD88 vs TP53 ===", flush=True)
meth_mat = pd.read_csv(os.path.join(WP8D, "PACE_meth_matrix.tsv.gz"), sep="\t", index_col=0)
meth_pts = sorted(set(meth_mat.columns) & set(pm.index) & set(mut_df.index))
m_meta = pm.loc[meth_pts, ["Diagnosis", "IGHV"]].join(mut_df.loc[meth_pts, ["MYD88", "TP53", "SF3B1", "NOTCH1"]], how="left")
m_meta = m_meta[m_meta["Diagnosis"] == "CLL"].dropna(subset=["IGHV", "MYD88", "TP53"])
X_m = meth_mat[m_meta.index].dropna().T.values  # samples x CpGs
X_m = (X_m - X_m.mean(axis=0)) / (X_m.std(axis=0) + 1e-12)
ss_tot = float(np.sum(X_m**2))

# Type-III Marginal PERMANOVA on 450K DNA methylation: IGHV (Cell-of-Origin) + MYD88 + TP53
z_ighv  = (m_meta["IGHV"].values == "U").astype(float) * 2 - 1
z_myd88 = (m_meta["MYD88"].values == 1).astype(float) * 2 - 1
z_tp53  = (m_meta["TP53"].values == 1).astype(float) * 2 - 1

def ss_ols(Z, X):
    Z1 = np.column_stack([np.ones(len(Z)), Z])
    B, *_ = np.linalg.lstsq(Z1, X, rcond=None)
    Xh = Z1 @ B
    return float(np.sum((Xh - X.mean(axis=0))**2))

Z_full = np.column_stack([z_ighv, z_myd88, z_tp53])
sf = ss_ols(Z_full, X_m)
s_ighv  = sf - ss_ols(np.column_stack([z_myd88, z_tp53]), X_m)
s_myd88 = sf - ss_ols(np.column_stack([z_ighv,  z_tp53]), X_m)
s_tp53  = sf - ss_ols(np.column_stack([z_ighv,  z_myd88]), X_m)

rng = np.random.default_rng(42)
n_perm = 999
c_i = c_m = c_t = 0
for _ in range(n_perm):
    Xp = X_m[rng.permutation(len(X_m))]
    sfp = ss_ols(Z_full, Xp)
    if sfp - ss_ols(np.column_stack([z_myd88, z_tp53]), Xp) >= s_ighv:  c_i += 1
    if sfp - ss_ols(np.column_stack([z_ighv,  z_tp53]), Xp) >= s_myd88: c_m += 1
    if sfp - ss_ols(np.column_stack([z_ighv,  z_myd88]), Xp) >= s_tp53:  c_t += 1

# Also check epigenetic centroid distance of MYD88+ CLL to M-CLL vs U-CLL
from sklearn.decomposition import PCA
pca_m = PCA(n_components=10, random_state=42).fit_transform(X_m)
pca_df = pd.DataFrame(pca_m, index=m_meta.index, columns=[f"PC{i+1}" for i in range(10)])
pca_df["IGHV"] = m_meta["IGHV"]
pca_df["MYD88"] = m_meta["MYD88"]
c_mc = pca_df[(pca_df["IGHV"] == "M") & (pca_df["MYD88"] == 0)].iloc[:, :5].mean().values
c_uc = pca_df[(pca_df["IGHV"] == "U") & (pca_df["MYD88"] == 0)].iloc[:, :5].mean().values
c_m88 = pca_df[pca_df["MYD88"] == 1].iloc[:, :5].mean().values
d_m88_mc = float(np.linalg.norm(c_m88 - c_mc))
d_m88_uc = float(np.linalg.norm(c_m88 - c_uc))
d_mc_uc  = float(np.linalg.norm(c_mc - c_uc))

meth_res = pd.DataFrame([
    {"Factor": "IGHV_CellOfOrigin (M vs U)", "n_samples": len(m_meta), "n_CpGs": X_m.shape[1],
     "Marginal_R2": s_ighv/ss_tot, "Perm999_p": (c_i+1)/(n_perm+1), "MYD88p_to_MCLL_dist": d_m88_mc, "MYD88p_to_UCLL_dist": d_m88_uc, "MCLL_to_UCLL_dist": d_mc_uc},
    {"Factor": "MYD88_Genotype (Pos n=4 vs WT)", "n_samples": len(m_meta), "n_CpGs": X_m.shape[1],
     "Marginal_R2": s_myd88/ss_tot, "Perm999_p": (c_m+1)/(n_perm+1), "MYD88p_to_MCLL_dist": d_m88_mc, "MYD88p_to_UCLL_dist": d_m88_uc, "MCLL_to_UCLL_dist": d_mc_uc},
    {"Factor": "TP53_Genotype", "n_samples": len(m_meta), "n_CpGs": X_m.shape[1],
     "Marginal_R2": s_tp53/ss_tot, "Perm999_p": (c_t+1)/(n_perm+1), "MYD88p_to_MCLL_dist": d_m88_mc, "MYD88p_to_UCLL_dist": d_m88_uc, "MCLL_to_UCLL_dist": d_mc_uc},
])
meth_res.to_csv(os.path.join(OUT, "WP8_Model8_4b_PACE_450K_Methylation_COO_vs_MYD88.csv"), index=False)
pca_df.to_csv(os.path.join(OUT, "WP8_Model8_4b_PACE_450K_PCA_Coords.csv"))
print(meth_res.round(4).to_string(index=False), flush=True)
print(f"  Epigenetic PC1-5 Centroid Distances: MYD88+ CLL -> M-CLL = {d_m88_mc:.2f} vs -> U-CLL = {d_m88_uc:.2f} (M-CLL <-> U-CLL = {d_mc_uc:.2f})")
print("\n[DONE 15e]", flush=True)
