"""
WP8 Part 4 (15f):
  Human 4-Entity Pure Clonal Single-Cell Atlas (ZERO Stromal Contamination):
    - GSE235723 (10x 3'): DNA-confirmed MYD88 L265P WM (n=5), MYD88-WT WM (n=2), HD BM B (n=2)
    - GSE227833 (10x 5'+BCR): BCR-clonal Paired SMZL Spleen (n=3) & SMZL Blood (n=3), HD Spleen B
    - GSE111014 (10x 3' -- SAME 10x 3' chemistry as GSE235723!):
        Treatment-naive Day-0 PBMC CLL clones (n=4: CLL1, CLL5, CLL6, CLL8)
        + Longitudinal in vivo ibrutinib-treated CLL clones (Day 30 & Day 120/150/280!)

  Key Analyses:
    SC-1: Patient-Level Blom Rank-Z Pseudobulk 4-Entity Decoupling (zero pseudoreplication!)
    SC-2: Harmony Single-Cell Integration + Homing Hard-Ablation, In-Fold Residualization,
          Expression-Matched Permutation Null & 3-Way VarPart (WM_L265P vs CLL_d0, WM_WT vs CLL_d0, SMZL_Blood vs CLL_d0)
    SC-3: Blind Cross-Platform Single-Cell Pseudobulk Test of Zero-Homing 3-Class Classifier (WM vs MZL vs CLL)
          including DNA-confirmed MYD88-WT WM (n=2)!
    SC-4: Real Human In Vivo Longitudinal Ibrutinib Response inside Paired CLL Clones (Day 0 -> Day 30 -> Day 120+)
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
import scipy.io as sio
from scipy import stats
from statsmodels.stats.multitest import multipletests
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score, r2_score, balanced_accuracy_score
import anndata as ad
import scanpy as sc
import harmonypy as hm
import decoupler as dc

warnings.filterwarnings("ignore")
sc.settings.verbosity = 0

PROJ = str(Path(__file__).resolve().parent.parent)
META = os.path.join(PROJ, "data", "metadata")
PROC = os.path.join(PROJ, "data", "processed")
SC_WM = os.path.join(PROJ, "data", "raw", "scrna", "GSE235723_scRNA")
SC_CLL = os.path.join(PROJ, "data", "wp8_extended", "gse111014_scrna")
OUT = os.path.join(PROJ, "results", "wp8_factorial_cll")
os.makedirs(OUT, exist_ok=True)

with open(os.path.join(META, "five_module_genes.json"), "r", encoding="utf-8") as f:
    mod_json = json.load(f)["modules"]
modules = {mk: sorted(set(g for sg in mv["submodules"].values() for g in sg)) for mk, mv in mod_json.items()}
submodules = {sk: sorted(set(sg)) for mv in mod_json.values() for sk, sg in mv["submodules"].items()}
homing_strict = sorted(set(mod_json["Module_B_Homing_Adhesion"]["strict_receptors_only"]))
homing_ext = modules["Module_B_Homing_Adhesion"]

progeny = pd.read_csv(os.path.join(META, "progeny_human_top500.csv"))
collectri = pd.read_csv(os.path.join(META, "collectri_human.csv"))

def blom_rank_z_cols(df):
    out = pd.DataFrame(index=df.index, columns=df.columns, dtype=float)
    n = df.shape[0]
    for c in df.columns:
        r = stats.rankdata(df[c].values, method="average")
        out[c] = stats.norm.ppf((r - 0.375) / (n + 0.25))
    return out

def hedges_g(x, y):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    y = np.asarray(y, float); y = y[np.isfinite(y)]
    if len(x) < 2 or len(y) < 2: return np.nan
    nx, ny = len(x), len(y)
    sp_sd = np.sqrt(((nx-1)*np.var(x, ddof=1) + (ny-1)*np.var(y, ddof=1)) / (nx+ny-2))
    if sp_sd == 0: return 0.0
    J = 1 - 3 / (4*(nx+ny-2) - 1)
    return float(J * (np.mean(x) - np.mean(y)) / sp_sd)

def permanova_r2(X, y):
    Xc = X - X.mean(axis=0, keepdims=True)
    ss_tot = np.sum(Xc**2)
    ss_w = sum(np.sum((X[y == g] - X[y == g].mean(axis=0, keepdims=True))**2) for g in np.unique(y))
    return float(1.0 - ss_w / (ss_tot + 1e-12))

# ==============================================================================
# 1. Load GSE111014 Human CLL PBMC scRNA-seq (Day 0 + Longitudinal Ibrutinib)
# ==============================================================================
print("=== 1. Loading GSE111014 Human CLL PBMC scRNA-seq ===", flush=True)
with gzip.open(os.path.join(SC_CLL, "GSE111014_barcodes.tsv.gz"), "rt") as f:
    bcs = [l.strip() for l in f]
with gzip.open(os.path.join(SC_CLL, "GSE111014_genes.tsv.gz"), "rt") as f:
    genes_raw = [l.strip().split("\t") for l in f]
g_syms = [r[1].upper() if len(r) > 1 else r[0].upper() for r in genes_raw]

mtx = sio.mmread(os.path.join(SC_CLL, "GSE111014_matrix.mtx.gz")).T.tocsr()  # cells x genes
ad_cll = ad.AnnData(X=mtx)
ad_cll.obs_names = bcs
ad_cll.var_names = g_syms
ad_cll.var_names_make_unique()

# Parse donor and timepoint from barcode suffix e.g. 'AAAC...-scRNA-seq_CLL6_d0'
donors, days = [], []
for b in bcs:
    suf = b.split("scRNA-seq_")[-1]
    parts = suf.split("_")
    donors.append(parts[0])
    days.append(parts[1] if len(parts) > 1 else "d0")
ad_cll.obs["donor"] = donors
ad_cll.obs["timepoint"] = days
ad_cll.obs["patient"] = [f"{d}_{t}" for d, t in zip(donors, days)]

# Standard QC
sc.pp.filter_cells(ad_cll, min_genes=200)
sc.pp.filter_cells(ad_cll, min_counts=400)
ad_cll.var["mt"] = ad_cll.var_names.str.startswith("MT-")
sc.pp.calculate_qc_metrics(ad_cll, qc_vars=["mt"], inplace=True)
ad_cll = ad_cll[(ad_cll.obs["pct_counts_mt"] < 15) & (ad_cll.obs["n_genes_by_counts"] <= 6000)].copy()
sc.pp.normalize_total(ad_cll, target_sum=1e4)
sc.pp.log1p(ad_cll)

# Pure B/CLL cell purification (strip T/NK/Monocyte PBMCs!)
b_mk_c = [g for g in ["CD19", "MS4A1", "CD79A", "CD79B", "CD37", "IGHM", "IGKC", "IGLC2", "TCL1A", "LEF1"] if g in ad_cll.var_names]
nb_mk_c = [g for g in ["CD3D", "CD3E", "LYZ", "S100A8", "S100A9", "NKG7", "GNLY", "CST3", "FCGR3A", "HBB"] if g in ad_cll.var_names]
Xb_c = ad_cll[:, b_mk_c].X.toarray()
Xnb_c = ad_cll[:, nb_mk_c].X.toarray()
ad_cll = ad_cll[(Xb_c.mean(axis=1) > 0.35) & (Xnb_c.mean(axis=1) < 0.25)].copy()

# Light-chain restriction audit per CLL donor at Day 0!
lc_g_c = [g for g in ["IGLC1", "IGLC2", "IGLC3"] if g in ad_cll.var_names]
k_c = ad_cll[:, "IGKC"].X.toarray().ravel()
l_c = ad_cll[:, lc_g_c].X.toarray().sum(axis=1)
ad_cll.obs["is_kappa"] = k_c > l_c
ad_cll.obs["has_lc"] = (k_c + l_c) > 0.5
keep_c = np.ones(ad_cll.n_obs, dtype=bool)
print("GSE111014 Purified CLL B-cell Light-Chain Clonality Audit:")
for dnr, sub_o in ad_cll.obs.groupby("donor"):
    lc_s = sub_o[sub_o["has_lc"]]
    kf = lc_s["is_kappa"].mean() if len(lc_s) > 10 else 0.5
    dom = "Kappa" if kf >= 0.75 else ("Lambda" if kf <= 0.25 else "Polyclonal/LowLC")
    print(f"  {dnr}: total_B={len(sub_o):5d} | LC+={len(lc_s):5d} | Kappa%={100*kf:5.1f}% -> {dom}", flush=True)
    if len(lc_s) >= 50:
        didx = (ad_cll.obs["donor"] == dnr).values
        if kf >= 0.75: keep_c[didx & (~ad_cll.obs["is_kappa"].values) & ad_cll.obs["has_lc"].values] = False
        elif kf <= 0.25: keep_c[didx & (ad_cll.obs["is_kappa"].values) & ad_cll.obs["has_lc"].values] = False
ad_cll = ad_cll[keep_c].copy()
print("Purified CLL clonal cells per patient x timepoint:\n", ad_cll.obs["patient"].value_counts().sort_index().to_string(), flush=True)

# --- SC-4: Real Human In Vivo Longitudinal Ibrutinib Shift inside Paired CLL Clones (Day 0 -> Day 30 -> Day 120+) ---
print("\n=== SC-4: Real Human In Vivo Longitudinal Ibrutinib Shift in Paired CLL Clones ===", flush=True)
cll_sm_cells = pd.DataFrame(index=ad_cll.obs_names)
cll_sm_cells["donor"] = ad_cll.obs["donor"].values
cll_sm_cells["timepoint"] = ad_cll.obs["timepoint"].values
for sk, sg in submodules.items():
    gs = [g for g in sg if g in ad_cll.var_names]
    if len(gs) >= 3:
        cll_sm_cells[sk] = ad_cll[:, gs].X.toarray().mean(axis=1)
for g_ind in ["CXCR4", "ITGA4", "ITGB1", "S1PR1", "SELL", "CCR7", "CXCR5", "BCL2", "NFKBIA", "CD69", "BTK", "LEF1", "PRDM1", "XBP1"]:
    if g_ind in ad_cll.var_names:
        cll_sm_cells[f"gene_{g_ind}"] = ad_cll[:, g_ind].X.toarray().ravel()

# Patient-level paired Day 0 vs Late Ibrutinib (d120/d150, all 4 patients!) & Day 0 vs Day 30 (3 patients: CLL5/6/8)
pt_tp = cll_sm_cells.groupby(["donor", "timepoint"]).mean(numeric_only=True)
pt_tp.to_csv(os.path.join(OUT, "WP8_SC4_GSE111014_CLL_Ibrutinib_PerPatient_Timepoints.csv"))

ibr_rows = []
for feat in [c for c in pt_tp.columns]:
    d0_vals, d30_vals, dlate_vals = [], [], []
    for dnr in ["CLL1", "CLL5", "CLL6", "CLL8"]:
        if (dnr, "d0") in pt_tp.index:
            v0 = pt_tp.loc[(dnr, "d0"), feat]
            if (dnr, "d30") in pt_tp.index:
                d30_vals.append((v0, pt_tp.loc[(dnr, "d30"), feat]))
            late_tp = "d120" if (dnr, "d120") in pt_tp.index else ("d150" if (dnr, "d150") in pt_tp.index else None)
            if late_tp:
                dlate_vals.append((v0, pt_tp.loc[(dnr, late_tp), feat]))
    a0 = np.array([x[0] for x in dlate_vals]); al = np.array([x[1] for x in dlate_vals])
    diff_l = al - a0
    _, p_l = stats.ttest_rel(al, a0) if len(diff_l) >= 3 else (np.nan, np.nan)
    b0 = np.array([x[0] for x in d30_vals]); b30 = np.array([x[1] for x in d30_vals])
    diff_30 = b30 - b0
    _, p_30 = stats.ttest_rel(b30, b0) if len(diff_30) >= 3 else (np.nan, np.nan)
    ibr_rows.append({
        "Feature": feat,
        "Mean_d0": float(a0.mean()), "Mean_d120_150": float(al.mean()),
        "Delta_d120_vs_d0": float(diff_l.mean()), "n_Consistent_d120": f"{int(np.sum(np.sign(diff_l)==np.sign(diff_l.mean())))}/{len(diff_l)}",
        "Paired_t_p_d120": float(p_l),
        "Delta_d30_vs_d0": float(diff_30.mean()) if len(diff_30) else np.nan,
        "n_Consistent_d30": f"{int(np.sum(np.sign(diff_30)==np.sign(diff_30.mean())))}/{len(diff_30)}" if len(diff_30) else "",
        "Paired_t_p_d30": float(p_30),
    })
ibr_df = pd.DataFrame(ibr_rows)
ibr_df.to_csv(os.path.join(OUT, "WP8_SC4_GSE111014_CLL_InVivo_Ibrutinib_PairedShift.csv"), index=False)
print("Paired Human In Vivo Ibrutinib Shifts in CLL (Day 120/150 vs Day 0, n=4 paired patients):")
print(ibr_df[ibr_df["Feature"].isin([
    "A1_Myddosome_TLR_BTK", "A2a_Canonical_NFkB", "A2b_NonCanonical_NFkB", "A3_Survival_AntiApoptosis",
    "B1_BM_Homing_WM_Axis", "B2_MZ_Mucosal_Homing_MZL_Axis", "B3_Migration_Trafficking_Effectors",
    "C1_MarginalZone_MBC_Identity", "C2_PlasmaCell_UPR_Secretory", "D1_BCR_PI3K_AKT_mTOR",
    "gene_CXCR4", "gene_ITGA4", "gene_S1PR1", "gene_SELL", "gene_BCL2", "gene_CD69", "gene_NFKBIA"
])].round(4).to_string(index=False), flush=True)

# Subsample Day-0 treatment-naive CLL (up to 1500 cells/donor -> 6,000 pure Day-0 CLL cells!)
ad_cll_d0 = ad_cll[ad_cll.obs["timepoint"] == "d0"].copy()
keep_d0 = []
rng = np.random.default_rng(42)
for dnr, grp in ad_cll_d0.obs.groupby("donor"):
    keep_d0.extend(list(rng.choice(grp.index.values, size=min(1500, len(grp)), replace=False)))
ad_cll_d0 = ad_cll_d0[keep_d0].copy()
ad_cll_d0.obs["entity"] = "CLL_PB_Day0"
ad_cll_d0.obs["study"] = "GSE111014_10x3p"
ad_cll_d0.obs["niche"] = "Blood"

# ==============================================================================
# 2. Load GSE235723 (MYD88 L265P WM, MYD88-WT WM, HD BM) & GSE227833 (SMZL Blood/Spleen)
# ==============================================================================
print("\n=== 2. Loading GSE235723 (WM L265P/WT + HD BM) & GSE227833 (SMZL Blood/Spleen) ===", flush=True)
geo_m = pd.read_csv(os.path.join(META, "geo_samples_parsed.tsv"), sep="\t")
g235_m = geo_m[geo_m["gse"] == "GSE235723"].set_index("gsm")
wm_ads = []
for h5p in sorted(glob.glob(os.path.join(SC_WM, "*.h5"))):
    if os.path.getsize(h5p) < 10_000_000: continue
    gsm = os.path.basename(h5p).split("_")[0]
    chars = str(g235_m.loc[gsm, "characteristics"]) if gsm in g235_m.index else ""
    title = str(g235_m.loc[gsm, "title"]) if gsm in g235_m.index else gsm
    grp = "WM_MYD88_L265P" if "MYD88 L265P" in chars else ("WM_MYD88_WT" if "MYD88 WT" in chars else "HD_BM_B")
    a = sc.read_10x_h5(h5p)
    a.var_names = a.var_names.str.upper()
    a.var_names_make_unique()
    sc.pp.filter_cells(a, min_genes=200)
    sc.pp.filter_cells(a, min_counts=400)
    a.var["mt"] = a.var_names.str.startswith("MT-")
    sc.pp.calculate_qc_metrics(a, qc_vars=["mt"], inplace=True)
    a = a[(a.obs["pct_counts_mt"] < 15) & (a.obs["n_genes_by_counts"] <= 6000)].copy()
    if a.n_obs > 2000:
        sc.pp.subsample(a, n_obs=2000, random_state=42)
    a.obs["patient"] = f"{title}_{grp}"
    a.obs["entity"] = grp
    a.obs["study"] = "GSE235723_10x3p"
    a.obs["niche"] = "BoneMarrow"
    wm_ads.append(a)
ad_wm = ad.concat(wm_ads, join="inner", index_unique="-")
sc.pp.normalize_total(ad_wm, target_sum=1e4)
sc.pp.log1p(ad_wm)
b_mk_w = [g for g in ["CD19", "MS4A1", "CD79A", "CD79B", "MZB1", "IGHM", "IGKC", "IGLC2", "IGLC3"] if g in ad_wm.var_names]
nb_mk_w = [g for g in ["CD3D", "CD3E", "LYZ", "S100A8", "S100A9", "NKG7", "HBB"] if g in ad_wm.var_names]
ad_wm = ad_wm[(ad_wm[:, b_mk_w].X.toarray().mean(axis=1) > 0.3) & (ad_wm[:, nb_mk_w].X.toarray().mean(axis=1) < 0.3)].copy()
# Light chain purification for WM
lc_w = [g for g in ["IGLC1", "IGLC2", "IGLC3"] if g in ad_wm.var_names]
kw = ad_wm[:, "IGKC"].X.toarray().ravel(); lw = ad_wm[:, lc_w].X.toarray().sum(axis=1)
ad_wm.obs["is_k"] = kw > lw; ad_wm.obs["has_lc"] = (kw + lw) > 0.5
keep_w = np.ones(ad_wm.n_obs, dtype=bool)
for pat, sub_o in ad_wm.obs.groupby("patient"):
    lc_s = sub_o[sub_o["has_lc"]]
    if "WM_" in pat and len(lc_s) >= 50:
        kf = lc_s["is_k"].mean()
        pidx = (ad_wm.obs["patient"] == pat).values
        if kf >= 0.75: keep_w[pidx & (~ad_wm.obs["is_k"].values) & ad_wm.obs["has_lc"].values] = False
        elif kf <= 0.25: keep_w[pidx & (ad_wm.obs["is_k"].values) & ad_wm.obs["has_lc"].values] = False
ad_wm = ad_wm[keep_w].copy()

# Load GSE227833 SMZL pure clonal B cells
smzl_ann = pd.read_csv(os.path.join(PROJ, "data", "raw", "GSE227833_Matrix_SMZL_Annotations.csv.gz"), sep="\t").set_index("id")
smzl_ann = smzl_ann[~smzl_ann.index.duplicated(keep="first")]
smzl_bcr = pd.read_csv(os.path.join(PROJ, "data", "raw", "GSE227833_Matrix_SMZL_B.csv.gz"), sep="\t").set_index("id")
smzl_bcr = smzl_bcr[~smzl_bcr.index.duplicated(keep="first")]
smzl_ann = smzl_ann.join(smzl_bcr[["Class_B"]], how="left")
keep_bc = []
for (pat, tis), sub_a in smzl_ann.groupby(["ID_patients", "Tissue"]):
    if str(pat).startswith("HD"):
        b_hd = sub_a[sub_a["CellType"].astype(str).str.contains("B", case=False, na=False)]
        keep_bc.extend(b_hd.index.tolist())
    else:
        clon = sub_a[sub_a["Class_B"].astype(str).str.contains("Hyperexpanded", na=False)]
        if len(clon) >= 30:
            keep_bc.extend(list(rng.choice(clon.index.values, size=min(800, len(clon)), replace=False)))
keep_set_s = set(keep_bc)
smzl_gex = os.path.join(PROJ, "data", "raw", "scrna", "GSE227833_Matrix_SMZL_GEX.tsv.gz")
with gzip.open(smzl_gex, "rt", encoding="utf-8", errors="replace") as f:
    header = [h.strip('"') for h in f.readline().rstrip("\r\n").split("\t")]
    genes_s = [g.upper() for g in (header[1:] if header[0] in ("", "id", "cell") else header)]
    rnames, rvecs = [], []
    for line in f:
        t1 = line.find("\t")
        if t1 < 0: continue
        cid = line[:t1].strip('"')
        if cid not in keep_set_s: continue
        parts = line[t1+1:].rstrip("\r\n").split("\t")
        if len(parts) != len(genes_s): continue
        rnames.append(cid)
        rvecs.append(np.fromiter((float(x) for x in parts), dtype=np.float32, count=len(genes_s)))
ad_smzl = ad.AnnData(X=sp.csr_matrix(np.vstack(rvecs)))
ad_smzl.obs_names = rnames
ad_smzl.var_names = genes_s
ad_smzl.var_names_make_unique()
if ad_smzl.X.max() > 50:
    sc.pp.normalize_total(ad_smzl, target_sum=1e4)
    sc.pp.log1p(ad_smzl)
ms = smzl_ann.loc[rnames]
ad_smzl.obs["patient"] = (ms["ID_patients"] + "_" + ms["Tissue"]).values
ad_smzl.obs["niche"] = np.where(ms["Tissue"] == "spleen", "Spleen", "Blood")
ad_smzl.obs["entity"] = np.where(
    ms["ID_patients"].str.startswith("HD"), "HD_Spleen_B",
    np.where(ms["Tissue"] == "spleen", "SMZL_Spleen_Clone", "SMZL_Blood_Clone")
)
ad_smzl.obs["study"] = "GSE227833_10x5p"

# Combine into unified 4-Entity Human Pure Clonal Single-Cell Atlas!
ad_all = ad.concat([ad_wm, ad_smzl, ad_cll_d0], join="inner", index_unique="-")
print(f"Unified 4-Entity Human Pure Clonal scRNA-seq Atlas: {ad_all.shape}")
print("  Entity cell counts:\n", ad_all.obs["entity"].value_counts().to_string(), flush=True)

# ==============================================================================
# 3. SC-1: Patient-Level Blom Rank-Z Pseudobulk 4-Entity Decoupling (ZERO Pseudoreplication!)
# ==============================================================================
print("\n=== 3. SC-1: Patient-Level Pseudobulk 4-Entity Decoupling ===", flush=True)
pb_dict, pb_ent = {}, {}
for pat, sub_o in ad_all.obs.groupby("patient"):
    if len(sub_o) < 30: continue
    pb_dict[pat] = ad_all[sub_o.index].X.toarray().mean(axis=0)
    pb_ent[pat] = sub_o["entity"].iloc[0]
pb_df = pd.DataFrame(pb_dict, index=ad_all.var_names)
pb_rz = blom_rank_z_cols(pb_df)

pb_sm = pd.DataFrame({sk: pb_rz.loc[[g for g in sg if g in pb_rz.index]].mean(axis=0)
                      for sk, sg in submodules.items() if len([g for g in sg if g in pb_rz.index]) >= 3})
pb_sm["entity"] = [pb_ent[p] for p in pb_sm.index]
pb_sm.to_csv(os.path.join(OUT, "WP8_SC1_Human4Entity_PatientPseudobulk_Submodules.csv"))
pb_grp = pb_sm.groupby("entity").mean(numeric_only=True)
pb_grp.insert(0, "n_patients", pb_sm.groupby("entity").size())
pb_grp.to_csv(os.path.join(OUT, "WP8_SC1_Human4Entity_Pseudobulk_EntityMeans.csv"))
print("Patient-Level Pseudobulk Submodule Means across 4 Human Pure Clonal Entities:")
print(pb_grp[["n_patients", "A1_Myddosome_TLR_BTK", "A2a_Canonical_NFkB", "A3_Survival_AntiApoptosis",
              "B1_BM_Homing_WM_Axis", "B2_MZ_Mucosal_Homing_MZL_Axis",
              "C1_MarginalZone_MBC_Identity", "C2_PlasmaCell_UPR_Secretory", "D1_BCR_PI3K_AKT_mTOR"]].round(3).to_string(), flush=True)

# Patient-level Welch t-tests: WM_MYD88_L265P (n=5) vs CLL_PB_Day0 (n=4) [BOTH 10x 3'!!]
wm_p = pb_sm.index[pb_sm["entity"] == "WM_MYD88_L265P"]
wm_wt_p = pb_sm.index[pb_sm["entity"] == "WM_MYD88_WT"]
cll_p = pb_sm.index[pb_sm["entity"] == "CLL_PB_Day0"]
smzl_b_p = pb_sm.index[pb_sm["entity"] == "SMZL_Blood_Clone"]
sc1_stats = []
for sk in submodules.keys():
    if sk not in pb_sm.columns: continue
    g_wc = hedges_g(pb_sm.loc[wm_p, sk], pb_sm.loc[cll_p, sk])
    _, p_wc = stats.ttest_ind(pb_sm.loc[wm_p, sk], pb_sm.loc[cll_p, sk], equal_var=False)
    g_sc = hedges_g(pb_sm.loc[smzl_b_p, sk], pb_sm.loc[cll_p, sk])
    _, p_sc = stats.ttest_ind(pb_sm.loc[smzl_b_p, sk], pb_sm.loc[cll_p, sk], equal_var=False)
    sc1_stats.append({
        "Submodule": sk,
        "Mean_WM_L265P_n5": float(pb_sm.loc[wm_p, sk].mean()),
        "Mean_WM_WT_n2": float(pb_sm.loc[wm_wt_p, sk].mean()),
        "Mean_SMZL_Blood_n3": float(pb_sm.loc[smzl_b_p, sk].mean()),
        "Mean_CLL_Day0_n4": float(pb_sm.loc[cll_p, sk].mean()),
        "g_WML265P_vs_CLL": g_wc, "p_WML265P_vs_CLL": float(p_wc),
        "g_SMZLBlood_vs_CLL": g_sc, "p_SMZLBlood_vs_CLL": float(p_sc),
    })
sc1_df = pd.DataFrame(sc1_stats)
sc1_df.to_csv(os.path.join(OUT, "WP8_SC1_PatientLevel_WML265P_WMWT_SMZL_vs_CLL_Stats.csv"), index=False)
print("\nSame-10x3'-Chemistry Patient-Level Pseudobulk Stats (WM_L265P n=5 vs CLL_Day0 n=4, with WM_WT n=2):")
print(sc1_df[["Submodule", "Mean_WM_L265P_n5", "Mean_WM_WT_n2", "Mean_SMZL_Blood_n3", "Mean_CLL_Day0_n4", "g_WML265P_vs_CLL", "p_WML265P_vs_CLL"]].round(3).to_string(index=False), flush=True)

# ==============================================================================
# 4. SC-2: Single-Cell Homing Ablation & 3-Way VarPart on SAME-10x3'-Chemistry
#    (WM_MYD88_L265P vs CLL_PB_Day0, WM_MYD88_WT vs CLL_PB_Day0) + Harmony Across All 3 Studies!
# ==============================================================================
print("\n=== 4. SC-2: Single-Cell Homing Ablation & Harmony 4-Entity Integration ===", flush=True)
# Select top 1500 HVG + all module genes
ad_h = ad_all.copy()
sc.pp.highly_variable_genes(ad_h, n_top_genes=1500, flavor="seurat")
hvg_sc = ad_h.var_names[ad_h.var["highly_variable"]].tolist()
mod_all_g = sorted(set(g for gl in modules.values() for g in gl) & set(ad_all.var_names))
feat_sc = sorted(set(hvg_sc) | set(mod_all_g))
b_ext_sc = [g for g in homing_ext if g in feat_sc]
c_mod_sc = [g for g in modules["Module_C_Diff_Identity_UPR"] if g in feat_sc]
ad_mod_sc = [g for g in (set(modules["Module_A_Core_MYD88_Driver"]) | set(modules["Module_D_Bypass_Signaling_Metabolism"])) if g in feat_sc]

# Run Harmony on full 4-entity atlas (subsampled to max 1500 cells/entity for balanced speed!)
sub_idx = []
for ent, grp in ad_all.obs.groupby("entity"):
    sub_idx.extend(list(rng.choice(grp.index.values, size=min(1500, len(grp)), replace=False)))
ad_sub = ad_all[sub_idx, feat_sc].copy()
X_sc_df = pd.DataFrame(ad_sub.X.toarray(), index=ad_sub.obs_names, columns=feat_sc)

def sc_ablation_block(X_df, y_bin, tag, n_perm=100):
    X_full = StandardScaler().fit_transform(X_df.values)
    noh = [g for g in X_df.columns if g not in b_ext_sc]
    X_noh = StandardScaler().fit_transform(X_df[noh].values)
    r2_full = permanova_r2(X_full, y_bin)
    r2_noh  = permanova_r2(X_noh, y_bin)
    # Global homing residualization
    pcs_b = PCA(n_components=5, random_state=42).fit_transform(StandardScaler().fit_transform(X_df[b_ext_sc].values))
    res_b = X_df[noh].values - Ridge(alpha=1.0).fit(pcs_b, X_df[noh].values).predict(pcs_b)
    r2_resb = permanova_r2(StandardScaler().fit_transform(res_b), y_bin)
    # Leak-free 5-fold CV RF AUC on homing-residualized
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    p_rf = np.zeros(len(y_bin))
    for tr, te in skf.split(X_df.values, y_bin):
        sc_b = StandardScaler().fit(X_df.iloc[tr][b_ext_sc].values)
        pca_b = PCA(n_components=5, random_state=42).fit(sc_b.transform(X_df.iloc[tr][b_ext_sc].values))
        Ztr = pca_b.transform(sc_b.transform(X_df.iloc[tr][b_ext_sc].values))
        Zte = pca_b.transform(sc_b.transform(X_df.iloc[te][b_ext_sc].values))
        reg = Ridge(alpha=1.0).fit(Ztr, X_df.iloc[tr][noh].values)
        Xtr = X_df.iloc[tr][noh].values - reg.predict(Ztr)
        Xte = X_df.iloc[te][noh].values - reg.predict(Zte)
        rf = RandomForestClassifier(n_estimators=100, max_depth=8, class_weight="balanced", random_state=42, n_jobs=-1)
        rf.fit(Xtr, y_bin[tr])
        p_rf[te] = rf.predict_proba(Xte)[:, 1]
    auc_rf = float(roc_auc_score(y_bin, p_rf))
    # 3-way VarPart
    def gpcs(cols):
        return PCA(n_components=min(5, len(cols)), random_state=42).fit_transform(StandardScaler().fit_transform(X_df[cols].values))
    def ar2(Zp):
        n, p = Zp.shape
        r2 = r2_score(y_bin, Ridge(alpha=1.0).fit(Zp, y_bin).predict(Zp))
        return 1.0 - (1.0 - r2)*(n-1)/max(1, n-p-1)
    PB, PC, PAD = gpcs(b_ext_sc), gpcs(c_mod_sc), gpcs(ad_mod_sc)
    rA = ar2(np.hstack([PB, PC, PAD]))
    uB = max(0.0, rA - ar2(np.hstack([PC, PAD])))
    uC = max(0.0, rA - ar2(np.hstack([PB, PAD])))
    uAD = max(0.0, rA - ar2(np.hstack([PB, PC])))
    sh = max(0.0, rA - uB - uC - uAD)
    # 100x expression-matched permutation null
    bins = pd.qcut(X_df.mean(axis=0).rank(method="first"), q=5, labels=False)
    bcnt = bins.loc[b_ext_sc].value_counts().to_dict()
    drops = []
    for _ in range(n_perm):
        samp = []
        for bid, cnt in bcnt.items():
            pool = bins.index[bins == bid].tolist()
            samp.extend(rng.choice(pool, size=min(cnt, len(pool)), replace=False))
        rem = [g for g in X_df.columns if g not in samp]
        pcs = PCA(n_components=5, random_state=42).fit_transform(StandardScaler().fit_transform(X_df[samp].values))
        res = X_df[rem].values - Ridge(alpha=1.0).fit(pcs, X_df[rem].values).predict(pcs)
        drops.append(r2_full - permanova_r2(StandardScaler().fit_transform(res), y_bin))
    drops = np.array(drops)
    obs = r2_full - r2_resb
    zb = float((obs - drops.mean()) / (drops.std() + 1e-12))
    pb = float((np.sum(drops >= obs) + 1) / (len(drops) + 1))
    return {
        "Comparison": tag, "n_cells": len(y_bin), "R2_Full": r2_full, "R2_HardAblate_Homing": r2_noh,
        "R2_Resid_Homing": r2_resb, "CV_AUC_ResidHoming_RF": auc_rf,
        "Perm_Z_Homing": zb, "Perm_p_Homing": pb,
        "VP_Total_AdjR2": rA, "VP_Unique_B": uB, "VP_Unique_C": uC, "VP_Unique_AD": uAD, "VP_Shared": sh
    }

sc2_rows = []
for tag, e1, e0 in [
    ("scRNA_Same10x3p_WM_L265P_vs_CLL_Day0", "WM_MYD88_L265P", "CLL_PB_Day0"),
    ("scRNA_Same10x3p_WM_WT_vs_CLL_Day0",    "WM_MYD88_WT",    "CLL_PB_Day0"),
    ("scRNA_Same10x3p_WM_L265P_vs_WM_WT",    "WM_MYD88_L265P", "WM_MYD88_WT"),
    ("scRNA_SMZL_Blood_vs_CLL_Day0",         "SMZL_Blood_Clone", "CLL_PB_Day0"),
]:
    m = ad_sub.obs["entity"].isin([e1, e0]).values
    yb = (ad_sub.obs.loc[m, "entity"] == e1).astype(int).values
    sc2_rows.append(sc_ablation_block(X_sc_df.iloc[m], yb, tag, n_perm=100))

# Also run Harmony across all 3 studies and verify non-homing entity separation in Harmony PC space!
pca_all = PCA(n_components=30, random_state=42).fit_transform(StandardScaler().fit_transform(X_sc_df.values))
ho = hm.run_harmony(pca_all, ad_sub.obs, "study", max_iter_harmony=20, random_state=42)
Z_harm = ho.Z_corr.T if ho.Z_corr.shape[0] == 30 else ho.Z_corr
# Repeat Harmony on hard-homing-ablated matrix
noh_all = [g for g in feat_sc if g not in b_ext_sc]
pca_noh = PCA(n_components=30, random_state=42).fit_transform(StandardScaler().fit_transform(X_sc_df[noh_all].values))
ho_noh = hm.run_harmony(pca_noh, ad_sub.obs, "study", max_iter_harmony=20, random_state=42)
Z_harm_noh = ho_noh.Z_corr.T if ho_noh.Z_corr.shape[0] == 30 else ho_noh.Z_corr

mal_m = ad_sub.obs["entity"].isin(["WM_MYD88_L265P", "WM_MYD88_WT", "SMZL_Blood_Clone", "CLL_PB_Day0"]).values
y_mal = ad_sub.obs.loc[mal_m, "entity"].values
r2_h_full = permanova_r2(Z_harm[mal_m], y_mal)
r2_h_noh  = permanova_r2(Z_harm_noh[mal_m], y_mal)
# Save Harmony coordinates (2D UMAP or PC1-2 for Figure 8!)
harm_df = pd.DataFrame(Z_harm[:, :5], index=ad_sub.obs_names, columns=[f"HarmPC{i+1}" for i in range(5)])
harm_df["entity"] = ad_sub.obs["entity"].values
harm_df["study"]  = ad_sub.obs["study"].values
harm_df["patient"] = ad_sub.obs["patient"].values
harm_df["C2_UPR"] = X_sc_df[[g for g in submodules["C2_PlasmaCell_UPR_Secretory"] if g in X_sc_df.columns]].mean(axis=1).values
harm_df["LEF1"]   = X_sc_df["LEF1"].values if "LEF1" in X_sc_df.columns else 0.0
harm_df.to_csv(os.path.join(OUT, "WP8_SC2_Harmony_4Entity_Coords.csv"))

sc2_df = pd.DataFrame(sc2_rows)
sc2_df.to_csv(os.path.join(OUT, "WP8_SC2_Human4Entity_SingleCell_HomingAblation_VarPart.csv"), index=False)
print("\nSC-2 Human 4-Entity Single-Cell Homing Ablation & 3-Way VarPart Summary:")
print(sc2_df[["Comparison", "n_cells", "R2_Full", "R2_HardAblate_Homing", "CV_AUC_ResidHoming_RF",
              "Perm_Z_Homing", "Perm_p_Homing", "VP_Unique_B", "VP_Unique_C", "VP_Shared"]].round(4).to_string(index=False))
print(f"  4-Entity Harmony Space (WM_L265P / WM_WT / SMZL_Blood / CLL_Day0): R2_Full={r2_h_full:.4f} -> Hard-Ablate Homing R2={r2_h_noh:.4f}", flush=True)

# ==============================================================================
# 5. SC-3: Blind Cross-Platform Single-Cell Pseudobulk Test of Zero-Homing 3-Class Classifier!
#    Using EXACT canonical-probe GPL570 discovery Blom Rank-Z matrix saved by 15d!
# ==============================================================================
print("\n=== 5. SC-3: Blind Single-Cell Pseudobulk Validation of GPL570-Trained Zero-Homing 3-Class Classifier ===", flush=True)
disc_X_p = os.path.join(PROJ, "data", "wp8_extended", "WP8_3Class_Discovery_RankZ.csv")
disc_y_p = os.path.join(PROJ, "data", "wp8_extended", "WP8_3Class_Discovery_y.csv")
if os.path.exists(disc_X_p) and os.path.exists(disc_y_p):
    Xtr_full = pd.read_csv(disc_X_p, index_col=0)
    ytr3 = pd.read_csv(disc_y_p, index_col=0)["y_class"].values
    panel_sc3 = [g for g in Xtr_full.columns if g in pb_df.index]
    Xtr_z = blom_rank_z_cols(Xtr_full[panel_sc3].T).T
    clf_sc3 = LogisticRegression(l1_ratio=0.85, solver="saga", C=0.15, class_weight="balanced", max_iter=4000, random_state=42)
    clf_sc3.fit(Xtr_z.values, ytr3)

    # Predict on all 17 malignant single-cell patient pseudobulks!
    mal_pts = [p for p in pb_df.columns if pb_ent[p] in ("WM_MYD88_L265P", "WM_MYD88_WT", "SMZL_Spleen_Clone", "SMZL_Blood_Clone", "CLL_PB_Day0")]
    Xte_scz = blom_rank_z_cols(pb_df.loc[panel_sc3, mal_pts]).T
    pr_sc = clf_sc3.predict_proba(Xte_scz.values)
    pd_sc = clf_sc3.predict(Xte_scz.values)
    cls_names = ["WM", "MZL", "CLL"]
    true_cls = [0 if "WM_" in pb_ent[p] else (1 if "SMZL_" in pb_ent[p] else 2) for p in mal_pts]
    sc3_tbl = pd.DataFrame({
        "Patient": mal_pts, "Entity": [pb_ent[p] for p in mal_pts],
        "True_Class": [cls_names[k] for k in true_cls], "Pred_Class": [cls_names[k] for k in pd_sc],
        "P_WM": pr_sc[:,0], "P_MZL": pr_sc[:,1], "P_CLL": pr_sc[:,2],
        "Correct": [int(a==b) for a, b in zip(true_cls, pd_sc)]
    })
    sc3_tbl.to_csv(os.path.join(OUT, "WP8_SC3_ZeroHoming_3Class_SingleCell_Pseudobulk_Validation.csv"), index=False)
    sc3_auc = roc_auc_score(true_cls, pr_sc, multi_class="ovr", average="macro")
    sc3_bacc = balanced_accuracy_score(true_cls, pd_sc)
    print(f"Blind Cross-Platform Single-Cell Pseudobulk 3-Class Validation (n={len(mal_pts)} human clonal patients, {len(panel_sc3)} shared non-homing pool):")
    print(f"  Macro-AUC = {sc3_auc:.4f} | Balanced Acc = {sc3_bacc:.4f} | Overall Acc = {sc3_tbl['Correct'].sum()}/{len(mal_pts)} ({100*sc3_tbl['Correct'].mean():.1f}%)")
    print(sc3_tbl.round(3).to_string(index=False), flush=True)

print("\n[DONE 15f]", flush=True)
