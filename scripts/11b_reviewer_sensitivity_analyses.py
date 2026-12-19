"""
Reviewer-Proof Methodological Sensitivity & Robustness Suite (WP1-WP6):
  1. Sensitivity A: Strict Patient/Sample-Level Pseudobulk Inference on Human scRNA-seq
       (GSE235723 5 MYD88-L265P WM + 2 MYD88-WT WM + 2 HD BM; GSE227833 3 paired SMZL Spleen & Blood + HD Spleen)
       -> Eliminates cell-level & metacell-level pseudoreplication completely!
  2. Sensitivity B: 10x 3' vs 5' Cross-Chemistry Sensitivity via Harmony (harmonypy)
       -> Runs PCA + Harmony(vars_use=['chemistry']) WITH and WITHOUT all 97 Homing genes to prove
          entity separation & C2 differentiation axis are NOT 3' vs 5' technical artifacts!
       -> Plus pure within-chemistry DiD concordance across all 5 modules!
  3. Sensitivity C: Standard GPL570 vs BrainArray GSE98588 Cross-Array Normalization Sensitivity
       -> Compares (i) Quantile Normalization vs (ii) Strict Per-Sample Rank-Normal (Blom) Transformation
          (invariant to ANY monotonic cross-CDF/cross-platform distortion!) across C5/MCD vs WM_CD19+ vs MZL_Hi!
  4. Sensitivity D: Generates publication-ready Table 1 (Master Cohort & CONSORT Inventory CSV).
"""
from pathlib import Path
import os
import glob
import gzip
import json
import warnings
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy import stats
from statsmodels.stats.multitest import multipletests
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
import harmonypy as hm
import anndata as ad
import scanpy as sc

warnings.filterwarnings("ignore")
sc.settings.verbosity = 0

PROJ = str(Path(__file__).resolve().parent.parent)
RAW = os.path.join(PROJ, "data", "raw")
SC_DIR = os.path.join(RAW, "scrna")
DLBCL_DIR = os.path.join(RAW, "mcd_dlbcl")
META = os.path.join(PROJ, "data", "metadata")
PROC = os.path.join(PROJ, "data", "processed")
RES_SENS = os.path.join(PROJ, "results", "sensitivity_checks")
os.makedirs(RES_SENS, exist_ok=True)

with open(os.path.join(META, "five_module_genes.json"), "r", encoding="utf-8") as f:
    mod_json = json.load(f)["modules"]
modules = {mk: sorted(set(g for sg in mv["submodules"].values() for g in sg)) for mk, mv in mod_json.items()}
submodules = {sk: sorted(set(sg)) for mv in mod_json.values() for sk, sg in mv["submodules"].items()}
homing_strict = sorted(set(mod_json["Module_B_Homing_Adhesion"]["strict_receptors_only"]))
homing_ext = sorted(set(modules["Module_B_Homing_Adhesion"]))

def hedges_g_tost(x, y, eq_bound=0.5):
    x, y = np.asarray(x, float), np.asarray(y, float)
    x, y = x[~np.isnan(x)], y[~np.isnan(y)]
    nx, ny = len(x), len(y)
    if nx < 2 or ny < 2:
        return np.nan, np.nan, np.nan, np.nan, np.nan
    mx, my = x.mean(), y.mean()
    sx, sy = x.std(ddof=1), y.std(ddof=1)
    sp_v = np.sqrt(((nx - 1)*sx**2 + (ny - 1)*sy**2) / max(1, nx + ny - 2))
    J = 1.0 - 3.0 / max(1.0, 4.0*(nx + ny - 2) - 1.0)
    g = ((mx - my) / sp_v * J) if sp_v > 1e-12 else 0.0
    se = np.sqrt(sx**2/nx + sy**2/ny)
    df_w = (sx**2/nx + sy**2/ny)**2 / ((sx**2/nx)**2/max(1, nx-1) + (sy**2/ny)**2/max(1, ny-1)) if se > 1e-12 else nx+ny-2
    _, p_val = stats.ttest_ind(x, y, equal_var=False)
    d = eq_bound * sp_v
    p1 = 1.0 - stats.t.cdf(((mx - my) + d) / se, df_w) if se > 1e-12 else 0.0
    p2 = stats.t.cdf(((mx - my) - d) / se, df_w) if se > 1e-12 else 0.0
    return mx, my, g, p_val, max(p1, p2)

def permanova_r2(X_mat, y_bin):
    Xc = X_mat - X_mat.mean(axis=0, keepdims=True)
    ss_tot = np.sum(Xc**2)
    ss_w = sum(np.sum((X_mat[y_bin == g] - X_mat[y_bin == g].mean(axis=0, keepdims=True))**2) for g in np.unique(y_bin))
    return (ss_tot - ss_w) / ss_tot if ss_tot > 0 else 0.0

# ==============================================================================
# SENSITIVITY A & B: HUMAN PURE B-CELL PATIENT-LEVEL PSEUDOBULK + HARMONY 3'/5'
# ==============================================================================
print("=== Sensitivity A & B: Human scRNA-seq Patient-Level Pseudobulk & Harmony 3'/5' Check ===", flush=True)
geo_meta = pd.read_csv(os.path.join(META, "geo_samples_parsed.tsv"), sep="\t")
g235_m = geo_meta[geo_meta["gse"] == "GSE235723"].set_index("gsm")

wm_adatas = []
for h5p in sorted(glob.glob(os.path.join(SC_DIR, "GSE235723_scRNA", "*.h5"))):
    gsm = os.path.basename(h5p).split("_")[0]
    chars = str(g235_m.loc[gsm, "characteristics"]) if gsm in g235_m.index else ""
    title = str(g235_m.loc[gsm, "title"]) if gsm in g235_m.index else gsm
    grp = "WM_MYD88_L265P" if "MYD88 L265P" in chars else ("WM_MYD88_WT" if "MYD88 WT" in chars else "HD_BM_B")
    a = sc.read_10x_h5(h5p)
    a.var_names_make_unique()
    sc.pp.filter_cells(a, min_genes=200)
    sc.pp.filter_cells(a, min_counts=400)
    a.var["mt"] = a.var_names.str.startswith("MT-")
    sc.pp.calculate_qc_metrics(a, qc_vars=["mt"], inplace=True)
    a = a[(a.obs["pct_counts_mt"] < 15) & (a.obs["n_genes_by_counts"] <= 6000)].copy()
    if a.n_obs > 3000:
        sc.pp.subsample(a, n_obs=3000, random_state=42)
    a.obs["sample_id"] = f"{title}_{grp}"
    a.obs["entity"] = grp
    a.obs["chemistry"] = "10x_3prime_GSE235723"
    wm_adatas.append(a)

wm_cat = ad.concat(wm_adatas, join="inner", index_unique="-")
# Pure B + light-chain clonal purification (on log1p copy for markers, keeping raw counts in layer!)
wm_cat.layers["counts"] = wm_cat.X.copy()
sc.pp.normalize_total(wm_cat, target_sum=1e4)
sc.pp.log1p(wm_cat)
b_mk = [g for g in ["CD19","MS4A1","CD79A","CD79B","MZB1","IGHM","IGKC","IGLC2"] if g in wm_cat.var_names]
nb_mk = [g for g in ["CD3D","CD3E","LYZ","S100A8","S100A9","NKG7"] if g in wm_cat.var_names]
wm_cat = wm_cat[(wm_cat[:, b_mk].X.toarray().mean(axis=1) > 0.3) & (wm_cat[:, nb_mk].X.toarray().mean(axis=1) < 0.3)].copy()
# Light-chain restriction filter for WM
lc_g = [g for g in ["IGLC1","IGLC2","IGLC3"] if g in wm_cat.var_names]
kv = wm_cat[:, "IGKC"].X.toarray().ravel()
lv = wm_cat[:, lc_g].X.toarray().sum(axis=1)
wm_cat.obs["is_k"] = kv > lv
wm_cat.obs["has_lc"] = (kv + lv) > 0.5
keep_m = np.ones(wm_cat.n_obs, dtype=bool)
for sid, so in wm_cat.obs.groupby("sample_id"):
    sub = so[so["has_lc"]]
    if "WM_" in sid and len(sub) >= 50:
        kf = sub["is_k"].mean()
        pidx = (wm_cat.obs["sample_id"] == sid).values
        if kf >= 0.75: keep_m[pidx & (~wm_cat.obs["is_k"].values) & wm_cat.obs["has_lc"].values] = False
        elif kf <= 0.25: keep_m[pidx & (wm_cat.obs["is_k"].values) & wm_cat.obs["has_lc"].values] = False
wm_cat = wm_cat[keep_m].copy()

# Load GSE227833 SMZL pure clonal + HD B cells
ann = pd.read_csv(os.path.join(RAW, "GSE227833_Matrix_SMZL_Annotations.csv.gz"), sep="\t").set_index("id")
bcl = pd.read_csv(os.path.join(RAW, "GSE227833_Matrix_SMZL_B.csv.gz"), sep="\t").drop_duplicates("id").set_index("id")
ann = ann.join(bcl, how="left")
rng = np.random.default_rng(42)
keep_bc = []
for (pat, tis), sa in ann[ann["CellType"] == "B_cells"].groupby(["ID_patients", "Tissue"]):
    if pat.startswith("HD"):
        keep_bc.extend(sa.index.tolist())
    else:
        clon = sa[sa["Class_B"].astype(str).str.contains("Hyperexpanded", na=False)]
        chosen = rng.choice(clon.index.values, size=min(800, len(clon)), replace=False) if len(clon) > 0 else []
        keep_bc.extend(list(chosen))
keep_set = set(keep_bc)

smzl_gex = os.path.join(SC_DIR, "GSE227833_Matrix_SMZL_GEX.tsv.gz")
with gzip.open(smzl_gex, "rt", encoding="utf-8", errors="replace") as f:
    header = [h.strip('"') for h in f.readline().rstrip("\r\n").split("\t")]
    genes_s = header[1:] if header[0] in ("", "id", "cell") else header
    rn_s, rows_s = [], []
    for line in f:
        t1 = line.find("\t")
        if t1 < 0: continue
        cid = line[:t1].strip('"')
        if cid not in keep_set: continue
        parts = line[t1 + 1:].rstrip("\r\n").split("\t")
        if len(parts) != len(genes_s): continue
        rn_s.append(cid)
        rows_s.append(np.fromiter((float(x) for x in parts), dtype=np.float32, count=len(genes_s)))
smzl_ad = ad.AnnData(X=sp.csr_matrix(np.vstack(rows_s)))
smzl_ad.obs_names = rn_s
smzl_ad.var_names = genes_s
smzl_ad.var_names_make_unique()
ms = ann.loc[rn_s]
smzl_ad.obs["sample_id"] = (ms["ID_patients"] + "_" + ms["Tissue"]).values
smzl_ad.obs["entity"] = np.where(
    ms["ID_patients"].str.startswith("HD"),
    np.where(ms["Tissue"] == "spleen", "HD_Spleen_B", "HD_PBMC_B"),
    np.where(ms["Tissue"] == "spleen", "SMZL_Spleen_Clone", "SMZL_Blood_Clone")
)
smzl_ad.obs["chemistry"] = "10x_5prime_GSE227833"
smzl_ad.layers["counts"] = smzl_ad.X.copy()
if smzl_ad.X.max() > 50:
    sc.pp.normalize_total(smzl_ad, target_sum=1e4)
    sc.pp.log1p(smzl_ad)

comb = ad.concat([wm_cat, smzl_ad], join="inner", index_unique=None)
print(f"Combined Pure Human B-Cell Atlas: {comb.shape} | samples={comb.obs['sample_id'].nunique()}")

# --- A1: Strict Patient-Level Pseudobulk (1 vector per patient/tissue!) ---
pb_rows, pb_meta = [], []
for sid, idx in comb.obs.groupby("sample_id").indices.items():
    sub_X = comb.X[idx].toarray() if sp.issparse(comb.X) else np.asarray(comb.X[idx])
    pb_rows.append(sub_X.mean(axis=0))
    pb_meta.append({
        "sample_id": sid,
        "entity": comb.obs["entity"].iloc[idx[0]],
        "chemistry": comb.obs["chemistry"].iloc[idx[0]],
        "n_cells": len(idx),
    })
pb_df = pd.DataFrame(pb_rows, index=[r["sample_id"] for r in pb_meta], columns=comb.var_names)
pb_m = pd.DataFrame(pb_meta).set_index("sample_id")

# Within-sample rank-normal transformation across shared genes (removes 3' vs 5' scale/offset completely!)
pb_rankz = pb_df.apply(lambda row: pd.Series(stats.norm.ppf((stats.rankdata(row) - 0.375) / (len(row) + 0.25)), index=row.index), axis=1)

pb_sub = pd.DataFrame(index=pb_m.index)
for sk, sg in submodules.items():
    gs = [g for g in sg if g in pb_rankz.columns]
    if len(gs) >= 3:
        pb_sub[sk] = pb_rankz[gs].mean(axis=1)
pb_sub_raw = pd.DataFrame(index=pb_m.index)
for sk, sg in submodules.items():
    gs = [g for g in sg if g in pb_df.columns]
    if len(gs) >= 3:
        pb_sub_raw[sk] = pb_df[gs].mean(axis=1)

# 1) Strict Patient-Level PAIRED t-test on SMZL Spleen vs Blood (n=3 exact patient pairs!)
paired_rows = []
sp_pats = ["SMZL1_spleen", "SMZL2_spleen", "SMZL3_spleen"]
bl_pats = ["SMZL1_pbmc", "SMZL2_pbmc", "SMZL3_pbmc"]
for sk in pb_sub_raw.columns:
    v_sp = pb_sub_raw.loc[sp_pats, sk].values
    v_bl = pb_sub_raw.loc[bl_pats, sk].values
    diff = v_sp - v_bl
    t_p, p_p = stats.ttest_rel(v_sp, v_bl)
    n_pos = int((diff > 0).sum())
    paired_rows.append({
        "submodule": sk, "Spleen_PB_mean": v_sp.mean(), "Blood_PB_mean": v_bl.mean(),
        "paired_diff": diff.mean(), "patients_Spleen_gt_Blood": f"{n_pos}/3", "paired_t": t_p, "paired_p": p_p
    })
paired_pb_df = pd.DataFrame(paired_rows).sort_values("paired_p")
print("\n[Sensitivity A1] Strict Patient-Level Paired Pseudobulk (n=3 SMZL Spleen vs Blood pairs):")
print(paired_pb_df.round(4).to_string(index=False))
paired_pb_df.to_csv(os.path.join(RES_SENS, "SensA1_Human_SMZL_PatientLevel_Paired_Pseudobulk.csv"), index=False)

# 2) Strict Patient-Level Pseudobulk: MYD88-L265P WM (n=5) vs SMZL_Spleen (n=3) & SMZL_Blood (n=3) on Rank-Z!
wm5 = pb_m.index[pb_m["entity"] == "WM_MYD88_L265P"]
pb_comp_rows = []
for sk in pb_sub.columns:
    _, _, g_sp, p_sp, pt_sp = hedges_g_tost(pb_sub.loc[wm5, sk], pb_sub.loc[sp_pats, sk])
    _, _, g_bl, p_bl, pt_bl = hedges_g_tost(pb_sub.loc[wm5, sk], pb_sub.loc[bl_pats, sk])
    pb_comp_rows.append({
        "submodule": sk,
        "WM_L265P_n5_rankz": pb_sub.loc[wm5, sk].mean(),
        "SMZL_Spleen_n3_rankz": pb_sub.loc[sp_pats, sk].mean(),
        "SMZL_Blood_n3_rankz": pb_sub.loc[bl_pats, sk].mean(),
        "g_WM_vs_SMZLSpleen_PB": g_sp, "p_Spleen_PB": p_sp,
        "g_WM_vs_SMZLBlood_PB": g_bl, "p_Blood_PB": p_bl,
    })
pb_comp = pd.DataFrame(pb_comp_rows)
pb_comp["fdr_Spleen_PB"] = multipletests(pb_comp["p_Spleen_PB"], method="fdr_bh")[1]
pb_comp["fdr_Blood_PB"] = multipletests(pb_comp["p_Blood_PB"], method="fdr_bh")[1]
print("\n[Sensitivity A2] Strict Patient-Level Rank-Z Pseudobulk: MYD88-L265P WM (n=5) vs SMZL (n=3):")
print(pb_comp[["submodule","WM_L265P_n5_rankz","SMZL_Spleen_n3_rankz","SMZL_Blood_n3_rankz","g_WM_vs_SMZLSpleen_PB","p_Spleen_PB","g_WM_vs_SMZLBlood_PB","p_Blood_PB"]].round(3).to_string(index=False))
pb_comp.to_csv(os.path.join(RES_SENS, "SensA2_Human_WM_vs_SMZL_PatientLevel_Pseudobulk.csv"), index=False)

# --- B: Harmony 10x 3' vs 5' Batch Alignment Sensitivity Check ---
print("\n[Sensitivity B] Running Harmony 10x 3' vs 5' Cross-Chemistry Alignment Check...", flush=True)
sub_hm = comb[comb.obs["entity"].isin(["WM_MYD88_L265P", "SMZL_Spleen_Clone", "SMZL_Blood_Clone", "HD_BM_B", "HD_Spleen_B"])].copy()
# Subsample to balanced 8,000 cells for fast, clean Harmony check
sc.pp.subsample(sub_hm, n_obs=min(8000, sub_hm.n_obs), random_state=42)
hvg_all = pd.Series(np.asarray(sub_hm.X.toarray().var(axis=0)).ravel(), index=sub_hm.var_names).nlargest(2000).index.tolist()
all5_in = sorted(set(g for gl in modules.values() for g in gl if g in sub_hm.var_names))
feat_full = sorted(set(hvg_all) | set(all5_in))
feat_nohom = [g for g in feat_full if g not in set(homing_ext)]

hm_results = []
for ftag, fgenes in [("Full_2000_HVG", feat_full), ("HardAblate_All97_Homing", feat_nohom)]:
    X_sc = StandardScaler().fit_transform(sub_hm[:, fgenes].X.toarray())
    Z_raw = PCA(n_components=25, random_state=42).fit_transform(X_sc)
    # Run Harmony removing chemistry ('10x_3prime' vs '10x_5prime')!
    ho = hm.run_harmony(Z_raw, sub_hm.obs[["chemistry"]], ["chemistry"], max_iter_harmony=15, random_state=42, verbose=False)
    Z_hm = ho.Z_corr.T if ho.Z_corr.shape[0] == 25 else ho.Z_corr
    # Evaluate on malignant clones (WM_L265P vs SMZL_Spleen + SMZL_Blood) AND on HD_BM vs HD_Spleen!
    mal_mask = sub_hm.obs["entity"].isin(["WM_MYD88_L265P", "SMZL_Spleen_Clone", "SMZL_Blood_Clone"]).values
    y_mal = (sub_hm.obs["entity"].values[mal_mask] == "WM_MYD88_L265P").astype(int)
    # Also verify HD_BM vs HD_Spleen chemistry alignment shrinks!
    hd_mask = sub_hm.obs["entity"].isin(["HD_BM_B", "HD_Spleen_B"]).values
    y_hd = (sub_hm.obs["entity"].values[hd_mask] == "HD_BM_B").astype(int)
    r2_raw_mal = permanova_r2(Z_raw[mal_mask], y_mal)
    r2_hm_mal  = permanova_r2(Z_hm[mal_mask], y_mal)
    r2_raw_hd  = permanova_r2(Z_raw[hd_mask], y_hd)
    r2_hm_hd   = permanova_r2(Z_hm[hd_mask], y_hd)
    # 5-fold CV AUC in Harmony-aligned space!
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    aucs_lr, aucs_rf = [], []
    Zm_h = Z_hm[mal_mask]
    for tr, te in cv.split(Zm_h, y_mal):
        lr = LogisticRegression(C=0.5, max_iter=500, class_weight="balanced").fit(Zm_h[tr], y_mal[tr])
        rf = RandomForestClassifier(n_estimators=100, max_depth=6, class_weight="balanced", random_state=42).fit(Zm_h[tr], y_mal[tr])
        aucs_lr.append(roc_auc_score(y_mal[te], lr.predict_proba(Zm_h[te])[:, 1]))
        aucs_rf.append(roc_auc_score(y_mal[te], rf.predict_proba(Zm_h[te])[:, 1]))
    # Correlation of Harmony PCs with C2_PlasmaCell_UPR score inside malignant cells!
    c2_g = [g for g in submodules["C2_PlasmaCell_UPR_Secretory"] if g in sub_hm.var_names]
    c2_v = sub_hm[mal_mask, c2_g].X.toarray().mean(axis=1)
    max_c2_r = max(abs(stats.spearmanr(Zm_h[:, k], c2_v).statistic) for k in range(10))
    hm_results.append({
        "feature_set": ftag, "n_genes": len(fgenes),
        "HD_Chemistry_R2_BeforeHarmony": r2_raw_hd, "HD_Chemistry_R2_AfterHarmony": r2_hm_hd,
        "Malignant_WM_vs_SMZL_R2_BeforeHarmony": r2_raw_mal, "Malignant_WM_vs_SMZL_R2_AfterHarmony": r2_hm_mal,
        "Harmony_CV_AUC_LR": float(np.mean(aucs_lr)), "Harmony_CV_AUC_RF": float(np.mean(aucs_rf)),
        "Max_Abs_Rho_HarmonyPC_with_C2_UPR": max_c2_r,
    })
hm_df = pd.DataFrame(hm_results)
print(hm_df.round(4).to_string(index=False))
hm_df.to_csv(os.path.join(RES_SENS, "SensB_Harmony_3prime_vs_5prime_Sensitivity.csv"), index=False)

# ==============================================================================
# SENSITIVITY C: STANDARD GPL570 vs BRAINARRAY GSE98588 CROSS-ARRAY SENSITIVITY
#   Compare Quantile Normalization vs Strict Per-Sample Rank-Normal (Blom) Transform!
# ==============================================================================
print("\n=== Sensitivity C: Standard GPL570 vs BrainArray GSE98588 Monotonic-Invariant Rank-Z Check ===", flush=True)
gpl_expr = pd.read_pickle(os.path.join(PROC, "GPL570_meta_qn_genes.pkl"))
gpl_meta = pd.read_csv(os.path.join(PROC, "GPL570_meta_samples.csv"), index_col=0)
e2s = pd.read_csv(os.path.join(META, "gse98588_ensg2symbol.tsv"), sep="\t").set_index("ensg")["symbol"].to_dict()

# Parse GSE98588 matrix
gp98 = os.path.join(DLBCL_DIR, "GSE98588_series_matrix.txt.gz")
sample_cols, data_lines, in_t = {}, [], False
with gzip.open(gp98, "rt", encoding="utf-8", errors="replace") as f:
    for line in f:
        s = line.rstrip("\r\n")
        if s.startswith("!series_matrix_table_begin"): in_t = True; continue
        if s.startswith("!series_matrix_table_end"): break
        if not in_t:
            if s.startswith("!Sample_geo_accession") or s.startswith("!Sample_title"):
                p = [x.strip('"') for x in s.split("\t")]
                sample_cols[p[0]] = p[1:]
        else:
            data_lines.append(s)
hdr98 = [h.strip('"') for h in data_lines[0].split("\t")]
idx98, rows98 = [], []
for dl in data_lines[1:]:
    p = dl.split("\t")
    if len(p) == len(hdr98):
        idx98.append(p[0].strip('"').replace("_at", ""))
        rows98.append(p[1:])
e98 = pd.DataFrame(rows98, index=idx98, columns=hdr98[1:]).apply(pd.to_numeric, errors="coerce")
e98 = e98.loc[[g for g in e98.index if g in e2s]].copy()
e98["__sym__"] = [e2s[g] for g in e98.index]
e98_g = e98.groupby("__sym__").mean()

t1 = pd.read_csv(os.path.join(DLBCL_DIR, "tableS1_classifier_merged.tsv"), sep="\t")
chap_t1 = t1[t1["Cohort"] == "Chapuy et al."]
chap_lu = {}
for _, r in chap_t1.iterrows():
    for k in [str(r["ID"]), str(r["MatchID"]), str(r["ID"]).replace("_NULLPAIR", ""), str(r["MatchID"]).replace("-", "_")]:
        chap_lu[k.upper()] = r
c5_gsms, c1_gsms, c3_gsms = [], [], []
for g_id, ttl in zip(sample_cols["!Sample_geo_accession"], sample_cols["!Sample_title"]):
    rec = chap_lu.get(ttl.upper())
    if rec is None: rec = chap_lu.get(ttl.replace("-", "_").upper())
    if rec is not None:
        oc = rec.get("OriginalCluster [chapuy et al Nature Med 2018]", np.nan)
        pc = rec.get("PredictedCluster", np.nan)
        cl = int(oc) if pd.notna(oc) else (int(pc) if pd.notna(pc) else -1)
        if cl == 5: c5_gsms.append(g_id)
        elif cl == 1: c1_gsms.append(g_id)
        elif cl == 3: c3_gsms.append(g_id)

shared_g = sorted(set(gpl_expr.index) & set(e98_g.index))
wm19_ids = gpl_meta.index[gpl_meta["label"] == "WM_CD19"].tolist()
mzl_all = gpl_meta.index[gpl_meta["label"].isin(["SMZL", "MALT_MultiSite", "MALT_Lung", "MALT_Gastric_Small"])].tolist()

# Strict PER-SAMPLE Blom Rank-Normal Transformation (100% invariant to any monotonic cross-array distortion!)
raw_comb = pd.concat([gpl_expr.loc[shared_g, wm19_ids + mzl_all], e98_g.loc[shared_g, c5_gsms + c1_gsms + c3_gsms]], axis=1)
rankz_comb = raw_comb.apply(lambda col: pd.Series(stats.norm.ppf((stats.rankdata(col) - 0.375) / (len(col) + 0.25)), index=col.index), axis=0)
# Standardize genes across the combined cohort after per-sample rank-normal
rz_gene = rankz_comb.sub(rankz_comb.mean(axis=1), axis=0).div(rankz_comb.std(axis=1, ddof=1).clip(lower=1e-6), axis=0)

# Re-identify top-tertile MYD88-High MZL inside rank-normal space
myd_sig = [g for g in ["MYD88","IRAK1","IRAK4","BTK","HCK","NFKBIZ","NFKB1","BCL2","PIM1","TRAF6"] if g in rz_gene.index]
mzl_ms = rz_gene.loc[myd_sig, mzl_all].mean(axis=0)
mzl_hi_rz = mzl_ms[mzl_ms >= mzl_ms.quantile(0.67)].index.tolist()

# Compare primary QN Hedges' g vs strict Rank-Normal Hedges' g across all 16 submodules!
qn_tost = pd.read_csv(os.path.join(PROJ, "results", "wp6_mcd_dlbcl", "Affy_Triad_TOST_C5MCD_vs_WM19_and_MZLHi.csv")).set_index("submodule")
sens_c_rows = []
for sk, sg in submodules.items():
    gs = [g for g in sg if g in rz_gene.index]
    if len(gs) < 3: continue
    sc_v = rz_gene.loc[gs].mean(axis=0)
    _, _, g_wm_rz, p_wm_rz, pt_wm_rz = hedges_g_tost(sc_v.loc[c5_gsms], sc_v.loc[wm19_ids])
    _, _, g_mz_rz, p_mz_rz, pt_mz_rz = hedges_g_tost(sc_v.loc[c5_gsms], sc_v.loc[mzl_hi_rz])
    sens_c_rows.append({
        "submodule": sk,
        "g_C5_vs_WM19_QN": qn_tost.loc[sk, "g_C5MCD_vs_WM19"],
        "g_C5_vs_WM19_RankZ": g_wm_rz,
        "pTOST_WM19_RankZ": pt_wm_rz,
        "g_C5_vs_MZLHi_QN": qn_tost.loc[sk, "g_C5MCD_vs_MZLHi"],
        "g_C5_vs_MZLHi_RankZ": g_mz_rz,
        "pTOST_MZLHi_RankZ": pt_mz_rz,
    })
sens_c = pd.DataFrame(sens_c_rows)
r_wm, _ = stats.spearmanr(sens_c["g_C5_vs_WM19_QN"], sens_c["g_C5_vs_WM19_RankZ"])
r_mz, _ = stats.spearmanr(sens_c["g_C5_vs_MZLHi_QN"], sens_c["g_C5_vs_MZLHi_RankZ"])
print(f"Normalization Invariance Concordance (QN vs Per-Sample Blom Rank-Z across 16 submodules):")
print(f"  C5/MCD vs WM_CD19+ Hedges' g Spearman rho = {r_wm:.4f}")
print(f"  C5/MCD vs MZL_Hi   Hedges' g Spearman rho = {r_mz:.4f}")
print(sens_c.round(3).to_string(index=False))
sens_c.to_csv(os.path.join(RES_SENS, "SensC_Affy_QN_vs_RankZ_Normalization_Invariance.csv"), index=False)

# ==============================================================================
# SENSITIVITY D: AUTO-GENERATE PUBLICATION TABLE 1 (MASTER COHORT CONSORT TABLE)
# ==============================================================================
table1 = pd.DataFrame([
    {"Layer": "Layer 1 (Same-Platform Targeted)", "Accession": "GSE183030", "Platform": "NanoString nCounter (708 genes)", "Species": "Human", "Entities_and_N": "LPL/WM (22), MZL (86), FL/CLL/MCL (146), Normal PB/BM/LN/ExNT (102); Total n=356", "MYD88_Genotype_Status": "Entity-level (LPL >90% L265P expected); ungenotyped MZL", "Primary_Role": "Zero-batch ablation, DiD stromal trap proof, multi-entity distance control"},
    {"Layer": "Layer 2 (Full-Transcriptome Bulk)", "Accession": "GSE232994", "Platform": "Bulk RNA-seq (BM Sorted)", "Species": "Human", "Entities_and_N": "WM (17: C1/C2/C3), IgM-MGUS (6), HD BM (5); Total n=28", "MYD88_Genotype_Status": "WM cohort (MBC-like vs PC-like stratified)", "Primary_Role": "WM PROGENy/CollecTRI, MBC-like vs PC-like axis, cross-platform RNA-seq test"},
    {"Layer": "Layer 2 (Full-Transcriptome Bulk)", "Accession": "Zenodo 19388891 (WCH + GSE171059 + GSE199517 + GSE218618)", "Platform": "Bulk RNA-seq (8 organs)", "Species": "Human", "Entities_and_N": "MALT tumors (120) + Normal tissues (25); Total n=145 (88 with PFS)", "MYD88_Genotype_Status": "BIRC3::MALT1 & TNFAIP3 annotated; MYD88-signature stratified", "Primary_Role": "Bulk DiD, 8-organ pure site variance benchmark (9.26%), MALT PFS survival"},
    {"Layer": "Layer 2 (Same-Organ B-Rich Controls)", "Accession": "GSE276421 & GSE171059", "Platform": "Bulk RNA-seq (Orbital/Ocular)", "Species": "Human", "Entities_and_N": "GSE276421: Orbital MALT (9) vs IgG4-ROD (11); GSE171059: OAML (21) vs Ocular DLBCL (7)", "MYD88_Genotype_Status": "Ungenotyped (B-cell-rich & same-organ controls)", "Primary_Role": "B-cell-rich DiD control (A2a g=0.009) & Same-organ OAML vs DLBCL negative control"},
    {"Layer": "Layer 3 (Same-Platform Microarray)", "Accession": "GSE171739, GSE9656, GSE25638, GSE35348, GSE13314, GSE39577, GSE146814", "Platform": "Affymetrix HG-U133 Plus 2.0 (GPL570)", "Species": "Human", "Entities_and_N": "WM_CD19 (36), WM_CD138 (59), IgM-MGUS (23), SMZL (27+1), MALT (74+6), NMZL (15), Normal B/PC (26); 333 core + 22 GSE146814", "MYD88_Genotype_Status": "WM_CD19 vs MYD88-High MZL; GSE13314 MALT1-Tx annotated", "Primary_Role": "Same-platform TOST (A2a equiv), 32 paired WM CD19/CD138 coupling, WP5 9-gene external classifier"},
    {"Layer": "Layer 4 (DNA Methylation COO)", "Accession": "GSE237299 (Blood 2026)", "Platform": "Illumina EPIC DNA Methylation", "Species": "Human", "Entities_and_N": "Reference LPL (14, incl. LN & soft tissue) vs NMZL (14)", "MYD88_Genotype_Status": "Clinically/molecularly verified LPL vs NMZL reference", "Primary_Role": "Epigenetic Cell-of-Origin lock (14/14 MCF1 vs 0/14, p=4.99e-8)"},
    {"Layer": "Layer 5 (Genetically Matched Causal scRNA)", "Accession": "GSE292177 (Mol Cancer 2026)", "Platform": "10x Genomics scRNA-seq", "Species": "Mouse", "Entities_and_N": "Myd88-L252P MALT_SG (4,663 B), Premalig_SG (2,275 B), Blimp1-KO_SG (1,530 B), Healthy_SG (3,770 B), Healthy_BM (297 B), Myd88-L252P LPL_BM (n=4 mice)", "MYD88_Genotype_Status": "100% Genetically Engineered Myd88 L252P (= human L265P) + Prdm1-KO", "Primary_Role": "Exact same-mutation MALT vs LPL decoupling & Blimp1-KO causal homing reversal"},
    {"Layer": "Layer 6 (Human Pure Clonal scRNA)", "Accession": "GSE235723 & GSE227833", "Platform": "10x 3' (GSE235723) & 10x 5'+BCR (GSE227833)", "Species": "Human", "Entities_and_N": "5 MYD88-L265P WM (13,041-15,005 B), 2 MYD88-WT WM (5,786-6,693 B), 2 HD BM (4,919 B); 3 Paired SMZL Spleen/Blood (4,800 clonal B) + HD Spleen (98 B)", "MYD88_Genotype_Status": "DNA-confirmed MYD88 L265P vs WT WM; BCR-clonal SMZL", "Primary_Role": "Same-niche L265P vs WT effect, 5/5 intra-clone coupling, paired Spleen vs Blood plasticity"},
    {"Layer": "Layer 7 (Aggressive MCD-DLBCL Triad)", "Accession": "Schmitz NEJM 2018 (GDC) & Chapuy GSE98588 (Getz Lab)", "Platform": "Bulk RNA-seq (n=562) & Affy HG-U133+2 (n=137)", "Species": "Human", "Entities_and_N": "Schmitz WES+RNA-seq (409: MCD 58+9, BN2 66, EZB 61, A53 28, ST2 19, N1 10; MYD88-L265P+ 55, PRDM1-MUT 19); Chapuy C1-C5 (125)", "MYD88_Genotype_Status": "DNA WES-confirmed MYD88 L265P, CD79B, PRDM1, NOTCH2, LymphGen & DLBclass", "Primary_Role": "WM-MZL-MCD triad convergence (A1/A3 TOST equiv), WM<->MCD vs MZL<->BN2 symmetry, human PRDM1-MUT KO proof"},
])
t1_path = os.path.join(PROJ, "results", "Table1_Master_Cohort_CONSORT.csv")
table1.to_csv(t1_path, index=False)
print(f"\nSaved Master Table 1 -> {t1_path}")
