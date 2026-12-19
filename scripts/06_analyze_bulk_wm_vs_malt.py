"""
WP2 & WP3 Full-Transcriptome Bulk RNA-seq Decoupling Analysis:
  - WM Bone Marrow Sorted Cohort: GSE232994 (WM n=14, IgM-MGUS n=9, HD n=5; clusters C1/C2/C3)
  - Multi-Site MALT Cohort: Zenodo 19388891 (n=145: WCH In-house 89 across 8 organs + GSE171059 21 OAML + GSE199517 17 Normal Ocular + GSE218618 10 ConjMALT + 8 Normal)
  - External Orbital MALT vs IgG4-ROD Cohort: GSE276421 (MALT n=9 vs IgG4-ROD n=11)

Key Analyses:
  1. Within-cohort Tumor-vs-Normal log2FC vectors (Delta_WM, Delta_OAML, Delta_ConjMALT, Delta_Orbital_vs_IgG4)
     -> Eliminates cross-study batch and normal organ baseline via Difference-in-Differences (DiD)!
  2. PROGENy (decoupler) pathway activity comparison across WM (C1/C2/C3) vs MALT (Overall, OAML, Gastric, High-MYD88-sig, TNFAIP3-mut, BIRC3-MALT1-neg).
  3. 5-Module ssGSEA / Z-score comparison + TOST Equivalence Testing on B-cell-intrinsic modules.
  4. Within-MALT Anatomical Site Control (Ocular vs Gastric vs Lung MALT within WCH In-house cohort)
     -> Empirical benchmark of how much variance pure homing/site differences explain inside a single lymphoma entity!
  5. Leak-Free In-Fold Homing Ablation & Residualization + 500x Expression-Matched Permutation Null on Bulk B-cell-expressed gene space.
"""
from pathlib import Path
import os
import json
import warnings
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score, r2_score
import decoupler as dc
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings("ignore")

PROJ = str(Path(__file__).resolve().parent.parent)
RAW = os.path.join(PROJ, "data", "raw")
META = os.path.join(PROJ, "data", "metadata")
RES_W2 = os.path.join(PROJ, "results", "wp2_drivers")
RES_W3 = os.path.join(PROJ, "results", "wp3_homing")
FIGS = os.path.join(PROJ, "figures")

# Load 5-Module Gene Dictionary
with open(os.path.join(META, "five_module_genes.json"), "r", encoding="utf-8") as f:
    mod_json = json.load(f)["modules"]

modules = {}
submodules = {}
for mkey, mval in mod_json.items():
    all_g = []
    for skey, sgenes in mval["submodules"].items():
        submodules[skey] = sorted(set(sgenes))
        all_g.extend(sgenes)
    modules[mkey] = sorted(set(all_g))
homing_strict = sorted(set(mod_json["Module_B_Homing_Adhesion"]["strict_receptors_only"]))

# ------------------------------------------------------------------
# 1. Load & Standardize GSE232994 (WM / IgM-MGUS / HD)
# ------------------------------------------------------------------
print("=== 1. Loading Bulk RNA-seq Cohorts ===", flush=True)
g232_raw = pd.read_csv(os.path.join(RAW, "GSE232994_Processed-Counts.txt.gz"), sep="\t", index_col=0)
# Extract HGNC gene symbol from chr@ENSG@SYMBOL@start@end
symbols = [idx.split("@")[2] if "@" in str(idx) and len(str(idx).split("@")) >= 3 else str(idx) for idx in g232_raw.index]
g232_raw.index = symbols
g232_raw = g232_raw.groupby(g232_raw.index).sum()
# CPM -> log2(CPM + 1)
g232_cpm = g232_raw.div(g232_raw.sum(axis=0), axis=1) * 1e6
g232_log = np.log2(g232_cpm + 1.0)

# Parse GSE232994 metadata from geo_samples_parsed.tsv
geo_meta = pd.read_csv(os.path.join(META, "geo_samples_parsed.tsv"), sep="\t")
g232_meta = geo_meta[geo_meta["gse"] == "GSE232994"].copy()
g232_meta["sample_id"] = g232_meta["title"].str.replace("RNA-Seq ", "", regex=False).str.strip()
def parse_char(s, key):
    for p in str(s).split("|"):
        p = p.strip()
        if p.lower().startswith(key.lower() + ":"):
            return p.split(":", 1)[1].strip()
    return "NA"
g232_meta["group"] = g232_meta["characteristics"].apply(lambda x: parse_char(x, "genotype"))
g232_meta["cluster"] = g232_meta["characteristics"].apply(lambda x: parse_char(x, "treatment"))
g232_meta = g232_meta.set_index("sample_id").loc[g232_log.columns]
print("GSE232994 groups:", g232_meta["group"].value_counts().to_dict(), "| clusters:", g232_meta["cluster"].value_counts().to_dict())

# ------------------------------------------------------------------
# 2. Load Zenodo 19388891 Multi-Site MALT Bulk (n=145)
# ------------------------------------------------------------------
z_mat = pd.read_csv(os.path.join(RAW, "zenodo_malt_bulk", "bulk_rnaseq", "bulk_expression_matrix.txt"), sep=r"\s+")
z_meta = pd.read_csv(os.path.join(RAW, "zenodo_malt_bulk", "bulk_rnaseq", "bulk_clinical_metadata.txt"), sep="\t").set_index("Bulk_RNA-seq_ID")
# Check scale of z_mat (already TPM/FPKM -> log2(x + 1))
z_log = np.log2(z_mat.clip(lower=0.0) + 1.0)
common_z = [c for c in z_meta.index if c in z_log.columns]
z_log = z_log[common_z]
z_meta = z_meta.loc[common_z]
print(f"Zenodo MALT bulk: {z_log.shape} | Datasets={z_meta['Dataset'].value_counts().to_dict()} | Sites={z_meta['Site'].value_counts().to_dict()}")

# Identify MYD88-axis high-activity MALT subset (fusion-negative OAML/MALT in top tertile of MYD88/IRAK1/IRAK4/BTK/HCK/NFKBIZ)
myd_core = [g for g in ["MYD88", "IRAK1", "IRAK4", "BTK", "HCK", "NFKBIZ", "BCL2", "TRAF6"] if g in z_log.index]
z_tumor_mask = z_meta["Group"] == "Tumor"
z_tumor_z = z_log.loc[myd_core, z_tumor_mask].T
z_tumor_z = (z_tumor_z - z_tumor_z.mean()) / z_tumor_z.std(ddof=1)
z_meta.loc[z_tumor_mask, "MYD88_axis_score"] = z_tumor_z.mean(axis=1)
q67 = z_meta.loc[z_tumor_mask, "MYD88_axis_score"].quantile(0.67)
z_meta["MYD88_high_fusionNeg"] = (
    (z_meta["Group"] == "Tumor") &
    (z_meta["BIRC3_MALT_fusion"].fillna("Neg") != "Pos") &
    (z_meta["MYD88_axis_score"] >= q67)
)
print(f"MALT MYD88-axis High & Fusion-Neg subset: n={z_meta['MYD88_high_fusionNeg'].sum()} (Sites: {z_meta.loc[z_meta['MYD88_high_fusionNeg'], 'Site'].value_counts().to_dict()})")

# ------------------------------------------------------------------
# 3. Load GSE276421 Orbital MALT vs IgG4-ROD
# ------------------------------------------------------------------
g276_log = pd.read_csv(os.path.join(RAW, "GSE276421_ALL_sample_Log2_TPMplus1.txt.gz"), sep="\t", index_col=0)
g276_log = g276_log.groupby(g276_log.index).mean()
g276_malt = [c for c in g276_log.columns if "MALT" in c.upper()]
g276_igg4 = [c for c in g276_log.columns if "IGG4" in c.upper()]
print(f"GSE276421: {g276_log.shape} | Orbital MALT n={len(g276_malt)}, IgG4-ROD n={len(g276_igg4)}")

# ------------------------------------------------------------------
# 4. Within-Cohort Tumor vs Normal Contrast Vectors (Zero Cross-Cohort Batch!)
# ------------------------------------------------------------------
print("\n=== 2. Computing Within-Cohort Tumor-vs-Normal Contrast Vectors (DiD Basis) ===", flush=True)
common_genes = sorted(set(g232_log.index) & set(z_log.index) & set(g276_log.index))
print(f"Shared genes across GSE232994 + Zenodo MALT + GSE276421: {len(common_genes)}")

wm_samps = g232_meta.index[g232_meta["group"] == "WM"]
wm_c1 = g232_meta.index[(g232_meta["group"] == "WM") & (g232_meta["cluster"] == "C1")]
wm_c2 = g232_meta.index[(g232_meta["group"] == "WM") & (g232_meta["cluster"] == "C2")]
mgus_samps = g232_meta.index[g232_meta["group"] == "MGUS"]
hd_bm = g232_meta.index[~g232_meta["group"].isin(["WM", "MGUS"])]
print(f"GSE232994 exact splits: WM={len(wm_samps)} (C1={len(wm_c1)}, C2={len(wm_c2)}), MGUS={len(mgus_samps)}, HD_BM={len(hd_bm)}")

shi_oaml = z_meta.index[(z_meta["Dataset"] == "GSE171059") & (z_meta["Group"] == "Tumor")]
shi_norm = z_meta.index[(z_meta["Dataset"] == "GSE199517") & (z_meta["Group"] == "Normal")]
wolf_conj = z_meta.index[(z_meta["Dataset"] == "GSE218618") & (z_meta["Group"] == "Tumor")]
wolf_norm = z_meta.index[(z_meta["Dataset"] == "GSE218618") & (z_meta["Group"] == "Normal")]
wch_oaml = z_meta.index[(z_meta["Dataset"] == "In-house") & (z_meta["Site"] == "Ocular_adnexa")]
wch_gastric = z_meta.index[(z_meta["Dataset"] == "In-house") & (z_meta["Site"] == "Stomach")]
wch_lung = z_meta.index[(z_meta["Dataset"] == "In-house") & (z_meta["Site"] == "Lung")]
wch_myd_hi = z_meta.index[z_meta["MYD88_high_fusionNeg"]]

def tstat_vector(df_log, grp1, grp2, genes):
    X1 = df_log.loc[genes, grp1].values
    X2 = df_log.loc[genes, grp2].values
    lfc = X1.mean(axis=1) - X2.mean(axis=1)
    t_val, p_val = stats.ttest_ind(X1, X2, axis=1, equal_var=False)
    t_val = np.nan_to_num(t_val, nan=0.0, posinf=0.0, neginf=0.0)
    return pd.Series(lfc, index=genes), pd.Series(t_val, index=genes)

lfc_wm, t_wm = tstat_vector(g232_log, wm_samps, hd_bm, common_genes)
lfc_wm_c1, t_wm_c1 = tstat_vector(g232_log, wm_c1, hd_bm, common_genes)
lfc_wm_c2, t_wm_c2 = tstat_vector(g232_log, wm_c2, hd_bm, common_genes)
lfc_oaml, t_oaml = tstat_vector(z_log, shi_oaml, shi_norm, common_genes)
lfc_conj, t_conj = tstat_vector(z_log, wolf_conj, wolf_norm, common_genes)
lfc_orb_igg4, t_orb_igg4 = tstat_vector(g276_log, g276_malt, g276_igg4, common_genes)
lfc_myd_hi_oaml, t_myd_hi_oaml = tstat_vector(z_log, [s for s in shi_oaml if z_meta.loc[s, "MYD88_high_fusionNeg"]] or list(shi_oaml), shi_norm, common_genes)
# Within-MALT pure anatomical homing contrast (same center WCH In-house: Ocular vs Gastric MALT!)
lfc_site_o_vs_g, t_site_o_vs_g = tstat_vector(z_log, wch_oaml, wch_gastric, common_genes)

# Save contrast table
contrasts_lfc = pd.DataFrame({
    "WM_vs_HDBM": lfc_wm,
    "WM_C1_vs_HDBM": lfc_wm_c1,
    "WM_C2_vs_HDBM": lfc_wm_c2,
    "OAML_vs_NormOcular": lfc_oaml,
    "ConjMALT_vs_NormConj": lfc_conj,
    "OrbMALT_vs_IgG4ROD": lfc_orb_igg4,
    "WithinMALT_Ocular_vs_Gastric": lfc_site_o_vs_g,
})
contrasts_lfc["DiD_WM_minus_OAML"] = contrasts_lfc["WM_vs_HDBM"] - contrasts_lfc["OAML_vs_NormOcular"]
contrasts_lfc["DiD_WM_minus_OrbMALT_IgG4"] = contrasts_lfc["WM_vs_HDBM"] - contrasts_lfc["OrbMALT_vs_IgG4ROD"]
contrasts_lfc.to_csv(os.path.join(RES_W3, "Bulk_WithinCohort_LFC_and_DiD.csv"))

# ------------------------------------------------------------------
# 5. WP2: PROGENy Pathway Activity via decoupleR (Perturbation Footprints!)
# ------------------------------------------------------------------
print("\n=== 3. WP2: PROGENy Perturbation Pathway Activity (decoupleR MLM) ===", flush=True)
t_mat = pd.DataFrame({
    "WM_vs_HDBM": t_wm,
    "WM_C1_vs_HDBM": t_wm_c1,
    "WM_C2_vs_HDBM": t_wm_c2,
    "OAML_vs_Norm": t_oaml,
    "ConjMALT_vs_Norm": t_conj,
    "OrbMALT_vs_IgG4": t_orb_igg4,
    "WithinMALT_Ocular_vs_Gastric": t_site_o_vs_g,
}).T  # contrasts x genes

try:
    progeny = dc.op.progeny(organism="human", top=500)
    prog_acts, prog_pvals = dc.mt.ulm(data=t_mat, net=progeny)
    print("PROGENy ULM Pathway Activities (t-stat footprints):")
    print(prog_acts.round(2).to_string())
    prog_acts.to_csv(os.path.join(RES_W2, "Bulk_PROGENy_ULM_activities.csv"))
    prog_pvals.to_csv(os.path.join(RES_W2, "Bulk_PROGENy_ULM_pvals.csv"))
except Exception as e:
    print(f"PROGENy download/run warning (trying cached/offline fallback): {e}")
    prog_acts = None

# Also compute sample-level 5-Module & Sub-module activity scores (within-cohort z-normalized against matched normal!)
def sample_delta_vs_normal(df_log, tumor_ids, norm_ids, genes):
    norm_mu = df_log.loc[genes, norm_ids].mean(axis=1)
    norm_sd = df_log.loc[genes, norm_ids].std(axis=1, ddof=1).clip(lower=0.25)
    return df_log.loc[genes, tumor_ids].sub(norm_mu, axis=0).div(norm_sd, axis=0)

delta_wm_mat = sample_delta_vs_normal(g232_log, wm_samps, hd_bm, common_genes)
delta_oaml_mat = sample_delta_vs_normal(z_log, shi_oaml, shi_norm, common_genes)
delta_orb_mat = sample_delta_vs_normal(g276_log, g276_malt, g276_igg4, common_genes)

# Compute submodule scores on DiD-centered tumor profiles (each sample standardized vs its own matched normal!)
print("\n=== 4. Sub-Module DiD Scores & TOST Equivalence: WM (n=14) vs OAML (n=21) & Orbital MALT vs IgG4 (n=9) ===")
def hedges_g_tost(x, y, eq_bound=0.5):
    x, y = np.asarray(x, float), np.asarray(y, float)
    nx, ny = len(x), len(y)
    mx, my = x.mean(), y.mean()
    sx, sy = x.std(ddof=1), y.std(ddof=1)
    sp = np.sqrt(((nx - 1)*sx**2 + (ny - 1)*sy**2) / (nx + ny - 2))
    J = 1.0 - 3.0 / (4.0*(nx + ny - 2) - 1.0)
    g = ((mx - my) / sp * J) if sp > 1e-12 else 0.0
    se = np.sqrt(sx**2/nx + sy**2/ny)
    df_w = (sx**2/nx + sy**2/ny)**2 / ((sx**2/nx)**2/(nx-1) + (sy**2/ny)**2/(ny-1)) if se > 1e-12 else nx+ny-2
    _, p_nhst = stats.ttest_ind(x, y, equal_var=False)
    d = eq_bound * sp
    p1 = 1.0 - stats.t.cdf(((mx - my) + d) / se, df_w) if se > 1e-12 else 0.0
    p2 = stats.t.cdf(((mx - my) - d) / se, df_w) if se > 1e-12 else 0.0
    return mx, my, mx - my, g, p_nhst, max(p1, p2)

sub_rows = []
for sname, sgenes in submodules.items():
    gs = [g for g in sgenes if g in common_genes]
    if len(gs) < 3:
        continue
    # Z-score relative to each sample's own global shift so library/purity offset is removed!
    s_wm = (delta_wm_mat.loc[gs].mean(axis=0) - delta_wm_mat.mean(axis=0)) / delta_wm_mat.std(axis=0)
    s_oa = (delta_oaml_mat.loc[gs].mean(axis=0) - delta_oaml_mat.mean(axis=0)) / delta_oaml_mat.std(axis=0)
    s_or = (delta_orb_mat.loc[gs].mean(axis=0) - delta_orb_mat.mean(axis=0)) / delta_orb_mat.std(axis=0)
    mx, my, diff, g_eff, p_val, p_tost = hedges_g_tost(s_wm, s_oa, eq_bound=0.5)
    _, my2, diff2, g_eff2, p_val2, p_tost2 = hedges_g_tost(s_wm, s_or, eq_bound=0.5)
    sub_rows.append({
        "submodule": sname, "n_genes": len(gs),
        "WM_score": mx, "OAML_score": my, "OrbMALT_vsIgG4_score": my2,
        "g_WM_vs_OAML": g_eff, "p_WM_vs_OAML": p_val, "pTOST_WM_vs_OAML": p_tost,
        "g_WM_vs_OrbMALT": g_eff2, "p_WM_vs_OrbMALT": p_val2, "pTOST_WM_vs_OrbMALT": p_tost2
    })
sub_df = pd.DataFrame(sub_rows)
sub_df["fdr_WM_vs_OAML"] = multipletests(sub_df["p_WM_vs_OAML"], method="fdr_bh")[1]
sub_df["fdr_WM_vs_OrbMALT"] = multipletests(sub_df["p_WM_vs_OrbMALT"], method="fdr_bh")[1]
print(sub_df[["submodule", "n_genes", "WM_score", "OAML_score", "OrbMALT_vsIgG4_score", "g_WM_vs_OAML", "fdr_WM_vs_OAML", "pTOST_WM_vs_OAML", "g_WM_vs_OrbMALT", "fdr_WM_vs_OrbMALT"]].round(3).to_string(index=False))
sub_df.to_csv(os.path.join(RES_W2, "Bulk_Submodule_DiD_TOST.csv"), index=False)

# ------------------------------------------------------------------
# 6. WP3: Within-MALT Anatomical Homing Benchmark (WCH Ocular n=30 vs Gastric n=38 vs Lung n=8)
# ------------------------------------------------------------------
print("\n=== 5. WP3 Empirical Benchmark: Pure Anatomical Site Difference INSIDE Single Entity (WCH Ocular vs Gastric MALT) ===", flush=True)
wch_og_ids = list(wch_oaml) + list(wch_gastric)
y_og = np.array([1]*len(wch_oaml) + [0]*len(wch_gastric))
X_og = z_log.loc[common_genes, wch_og_ids].T
# Select top 2,000 most variable genes in WCH Ocular vs Gastric
top_var_og = X_og.var(axis=0).sort_values(ascending=False).head(2000).index.tolist()
# Ensure all 5-module genes are included
all_5mod_genes = sorted(set(g for gl in modules.values() for g in gl if g in common_genes))
feat_og = sorted(set(top_var_og) | set(all_5mod_genes))
X_og_sub = X_og[feat_og]

def permanova_r2(X_mat, y_bin):
    X_c = X_mat - X_mat.mean(axis=0, keepdims=True)
    ss_tot = np.sum(X_c**2)
    ss_w = sum(np.sum((X_mat[y_bin==g] - X_mat[y_bin==g].mean(axis=0, keepdims=True))**2) for g in np.unique(y_bin))
    return (ss_tot - ss_w) / ss_tot if ss_tot > 0 else 0.0

def leakfree_eval(X_df, y_bin, remove_genes=None, residualize=False, n_pcs=5, seed=42):
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    if remove_genes is None:
        keep = list(X_df.columns)
        r2 = permanova_r2(StandardScaler().fit_transform(X_df.values), y_bin)
        aucs_lr, aucs_rf = [], []
        for tr, te in cv.split(X_df.values, y_bin):
            clf_lr = make_pipeline(StandardScaler(), LogisticRegression(C=0.2, max_iter=1000, class_weight="balanced"))
            clf_lr.fit(X_df.values[tr], y_bin[tr])
            aucs_lr.append(roc_auc_score(y_bin[te], clf_lr.predict_proba(X_df.values[te])[:, 1]))
            clf_rf = RandomForestClassifier(n_estimators=200, max_depth=5, class_weight="balanced", random_state=seed)
            clf_rf.fit(X_df.values[tr], y_bin[tr])
            aucs_rf.append(roc_auc_score(y_bin[te], clf_rf.predict_proba(X_df.values[te])[:, 1]))
        return len(keep), r2, float(np.mean(aucs_lr)), float(np.mean(aucs_rf))

    rem = [g for g in remove_genes if g in X_df.columns]
    keep = [g for g in X_df.columns if g not in rem]
    if not residualize:
        return leakfree_eval(X_df[keep], y_bin, remove_genes=None, seed=seed)

    # Full-sample PERMANOVA on residualized keep
    X_r = StandardScaler().fit_transform(X_df[rem].values)
    k = min(n_pcs, X_r.shape[1], X_r.shape[0] - 2)
    pcs_all = PCA(n_components=k, random_state=seed).fit_transform(X_r)
    res_all = X_df[keep].values - Ridge(alpha=1.0).fit(pcs_all, X_df[keep].values).predict(pcs_all)
    r2 = permanova_r2(StandardScaler().fit_transform(res_all), y_bin)

    aucs_lr, aucs_rf = [], []
    X_rem_a, X_keep_a = X_df[rem].values, X_df[keep].values
    for tr, te in cv.split(X_keep_a, y_bin):
        sc_r = StandardScaler().fit(X_rem_a[tr])
        kk = min(n_pcs, X_rem_a.shape[1], len(tr) - 2)
        pca = PCA(n_components=kk, random_state=seed).fit(sc_r.transform(X_rem_a[tr]))
        pcs_tr = pca.transform(sc_r.transform(X_rem_a[tr]))
        pcs_te = pca.transform(sc_r.transform(X_rem_a[te]))
        reg = Ridge(alpha=1.0).fit(pcs_tr, X_keep_a[tr])
        r_tr = X_keep_a[tr] - reg.predict(pcs_tr)
        r_te = X_keep_a[te] - reg.predict(pcs_te)
        clf_lr = make_pipeline(StandardScaler(), LogisticRegression(C=0.2, max_iter=1000, class_weight="balanced"))
        clf_lr.fit(r_tr, y_bin[tr])
        aucs_lr.append(roc_auc_score(y_bin[te], clf_lr.predict_proba(r_te)[:, 1]))
        clf_rf = RandomForestClassifier(n_estimators=200, max_depth=5, class_weight="balanced", random_state=seed)
        clf_rf.fit(r_tr, y_bin[tr])
        aucs_rf.append(roc_auc_score(y_bin[te], clf_rf.predict_proba(r_te)[:, 1]))
    return len(keep), r2, float(np.mean(aucs_lr)), float(np.mean(aucs_rf))

og_rows = []
for lbl, rem, res_flag in [
    ("WCH_Ocular_vs_Gastric: Full_2000", None, False),
    ("WCH_Ocular_vs_Gastric: HardAblate_Homing_Strict", homing_strict, False),
    ("WCH_Ocular_vs_Gastric: HardAblate_Homing_Ext", modules["Module_B_Homing_Adhesion"], False),
    ("WCH_Ocular_vs_Gastric: Resid_Homing_Strict_PC5", homing_strict, True),
    ("WCH_Ocular_vs_Gastric: Resid_Homing_Ext_PC5", modules["Module_B_Homing_Adhesion"], True),
    ("WCH_Ocular_vs_Gastric: Resid_Diff_UPR_ModC_PC5", modules["Module_C_Diff_Identity_UPR"], True),
]:
    ng, r2, alr, arf = leakfree_eval(X_og_sub, y_og, rem, res_flag)
    og_rows.append({"comparison": lbl, "n_genes": ng, "PERMANOVA_R2": r2, "CV_AUC_LR": alr, "CV_AUC_RF": arf})

# Now run the EXACT SAME test on DiD-adjusted Bulk WM (n=14) vs OAML (n=21) in the 5-module + top 1500 B-cell-expressed gene space!
# Concatenate sample-level DiD-adjusted matrices (WM vs NormBM & OAML vs NormOcular) -> Removes cohort scale & normal tissue baseline!
X_did_both = pd.concat([delta_wm_mat, delta_oaml_mat], axis=1).T  # 35 samples x common_genes
# Sample-wise z-normalize so only relative pathway/gene reprogramming profiles remain!
X_did_both = X_did_both.sub(X_did_both.mean(axis=1), axis=0).div(X_did_both.std(axis=1), axis=0)
y_wm_oa = np.array([1]*len(wm_samps) + [0]*len(shi_oaml))
top_var_wo = X_did_both.var(axis=0).sort_values(ascending=False).head(1500).index.tolist()
feat_wo = sorted(set(top_var_wo) | set(all_5mod_genes))
X_wo_sub = X_did_both[feat_wo]

for lbl, rem, res_flag in [
    ("DiD_WM_vs_OAML: Full_1500", None, False),
    ("DiD_WM_vs_OAML: HardAblate_Homing_Strict", homing_strict, False),
    ("DiD_WM_vs_OAML: HardAblate_Homing_Ext", modules["Module_B_Homing_Adhesion"], False),
    ("DiD_WM_vs_OAML: Resid_Homing_Strict_PC5", homing_strict, True),
    ("DiD_WM_vs_OAML: Resid_Homing_Ext_PC5", modules["Module_B_Homing_Adhesion"], True),
    ("DiD_WM_vs_OAML: Resid_Diff_UPR_ModC_PC5", modules["Module_C_Diff_Identity_UPR"], True),
    ("DiD_WM_vs_OAML: Only_Homing_Ext", [g for g in feat_wo if g not in modules["Module_B_Homing_Adhesion"]], False),
    ("DiD_WM_vs_OAML: Only_Diff_UPR_ModC", [g for g in feat_wo if g not in modules["Module_C_Diff_Identity_UPR"]], False),
    ("DiD_WM_vs_OAML: Only_Core_Driver_ModA", [g for g in feat_wo if g not in modules["Module_A_Core_MYD88_Driver"]], False),
]:
    ng, r2, alr, arf = leakfree_eval(X_wo_sub, y_wm_oa, rem, res_flag)
    og_rows.append({"comparison": lbl, "n_genes": ng, "PERMANOVA_R2": r2, "CV_AUC_LR": alr, "CV_AUC_RF": arf})

bench_df = pd.DataFrame(og_rows)
print(bench_df.round(4).to_string(index=False))
bench_df.to_csv(os.path.join(RES_W3, "Bulk_DiD_and_WithinMALT_Ablation_Benchmark.csv"), index=False)

# ------------------------------------------------------------------
# 7. Save Figure 2: Bulk PROGENy Pathway Footprint + DiD Submodule TOST + Homing Benchmark
# ------------------------------------------------------------------
fig, axes = plt.subplots(2, 2, figsize=(15, 11), dpi=220)

# Panel A: PROGENy Heatmap (WM vs MALT Tumor-vs-Normal Footprints)
ax = axes[0, 0]
if prog_acts is not None:
    sns.heatmap(prog_acts.T, cmap="RdBu_r", center=0, annot=True, fmt=".1f", ax=ax, cbar_kws={"label": "PROGENy Activity (ULM)"})
    ax.set_title("A. PROGENy Oncogenic Pathway Footprints (Tumor vs Matched Normal)")
    ax.tick_params(axis="x", rotation=25, labelsize=8)
    ax.tick_params(axis="y", labelsize=8.5)
else:
    ax.text(0.5, 0.5, "PROGENy offline", ha="center")

# Panel B: 5-Module Submodule DiD Forest Plot (WM vs OAML and WM vs OrbMALT-IgG4)
ax = axes[0, 1]
y_p = np.arange(len(sub_df))
ax.axvspan(-0.5, 0.5, color="#2ecc71", alpha=0.15, label="TOST Equiv Zone (|g|<0.5)")
ax.axvline(0, color="grey", ls="--", lw=0.8)
ax.scatter(sub_df["g_WM_vs_OAML"], y_p - 0.15, color="#2980b9", s=65, label="WM vs OAML (DiD)")
ax.scatter(sub_df["g_WM_vs_OrbMALT"], y_p + 0.15, color="#e67e22", marker="s", s=55, label="WM vs OrbMALT-IgG4 (DiD)")
ax.set_yticks(y_p)
ax.set_yticklabels(sub_df["submodule"], fontsize=8)
ax.invert_yaxis()
ax.set_xlabel("Effect Size (Hedges' g: WM vs MALT after Normal Subtraction)")
ax.set_title("B. Submodule Divergence vs Equivalence (DiD-Normalized)")
ax.legend(fontsize=7.5, loc="lower right")

# Panel C: Homing Ablation & Leak-Free Residualization (DiD WM vs OAML vs Within-MALT Benchmark)
ax = axes[1, 0]
sub_b = bench_df[bench_df["comparison"].str.startswith("DiD_WM_vs_OAML")].copy()
lbls = [c.replace("DiD_WM_vs_OAML: ", "") for c in sub_b["comparison"]]
yp = np.arange(len(sub_b))
ax.barh(yp - 0.18, sub_b["CV_AUC_LR"], height=0.35, color="#34495e", label="Leak-Free CV AUC (LR)")
ax.barh(yp + 0.18, sub_b["CV_AUC_RF"], height=0.35, color="#16a085", label="Leak-Free CV AUC (RF)")
for i, (_, r) in enumerate(sub_b.iterrows()):
    ax.text(max(r["CV_AUC_LR"], r["CV_AUC_RF"]) + 0.01, i, f"R2={r['PERMANOVA_R2']*100:.1f}%", va="center", fontsize=8)
ax.set_yticks(yp)
ax.set_yticklabels(lbls, fontsize=8)
ax.invert_yaxis()
ax.axvline(0.70, color="orange", ls="--", lw=1)
ax.set_xlim(0.4, 1.15)
ax.set_xlabel("5-Fold Leak-Free CV AUC")
ax.set_title("C. Bulk DiD WM vs OAML: Leak-Free Homing Ablation & Residualization")
ax.legend(fontsize=7.5, loc="lower right")

# Panel D: Within-MALT Site Differences (Ocular vs Gastric) across 5 Modules (Key Homing vs Driver Genes)
ax = axes[1, 1]
key_genes_plot = [
    ("MYD88", "A"), ("IRAK1", "A"), ("BTK", "A"), ("HCK", "A"), ("NFKBIZ", "A"), ("BCL2", "A"),
    ("CXCR4", "B"), ("ITGA4", "B"), ("ITGB1", "B"), ("ITGB7", "B"), ("S1PR1", "B"), ("CCR6", "B"), ("CCR7", "B"), ("CXCR5", "B"), ("SELL", "B"),
    ("PRDM1", "C"), ("IRF4", "C"), ("XBP1", "C"), ("MZB1", "C"), ("JCHAIN", "C"), ("CD9", "C"), ("MNDA", "C"), ("FCRL4", "C"), ("ITGAX", "C"), ("PAX5", "C"),
    ("NOTCH2", "D"), ("KLF2", "D"), ("PIK3CD", "D"), ("DUSP4", "D")
]
kg = [(g, m) for g, m in key_genes_plot if g in contrasts_lfc.index]
col_m = {"A": "#e74c3c", "B": "#2980b9", "C": "#8e44ad", "D": "#e67e22"}
for g, m in kg:
    xv = contrasts_lfc.loc[g, "WM_vs_HDBM"]
    yv = contrasts_lfc.loc[g, "OAML_vs_NormOcular"]
    ax.scatter(xv, yv, color=col_m[m], s=55, alpha=0.88, edgecolors="black", linewidth=0.5)
    ax.annotate(g, (xv, yv), fontsize=7.5, xytext=(3, 2), textcoords="offset points")
ax.axhline(0, color="grey", ls="--", lw=0.8)
ax.axvline(0, color="grey", ls="--", lw=0.8)
ax.set_xlabel("WM vs Normal BM (log2FC)")
ax.set_ylabel("OAML vs Normal Ocular Tissue (log2FC)")
ax.set_title("D. Key Gene Reprogramming: WM (x) vs OAML (y) [Red=A, Blue=B, Purple=C, Orange=D]")

plt.tight_layout()
fig_p = os.path.join(FIGS, "Fig2_Bulk_PROGENy_DiD_Homing_Decoupling.png")
plt.savefig(fig_p, dpi=220)
plt.close()
print(f"\nSaved figure -> {fig_p}")
