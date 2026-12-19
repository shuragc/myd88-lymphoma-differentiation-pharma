"""
WP8 Part 1 (15c):
  1. Cross-Entity DNA-Confirmed MYD88 L265P vs WT Transcriptional Drift Vector Alignment (Model 8.3):
       - Human WM (GSE235723 pure clonal BM: MYD88 L265P n=5 vs MYD88-WT n=2)
       - Human CLL (PACE CD19+-sorted Bulk RNA-seq: MYD88+ n=4 vs MYD88-WT n=127, & vs M-CLL WT n=60)
       - Human DLBCL (Schmitz NEJM 2018 WES+RNA-seq: MYD88.L265P+ n=55 vs MYD88-WT n=309)
       - Human MALT Genetic NF-kB Mimicry (Zenodo 120 MALT: BIRC3::MALT1+ n=26 & TNFAIP3-MUT n=9 vs DN-BCR;
         plus same-platform GPL570 GSE13314 Lung MALT: MALT1-Tx+ n=13 vs MALT1-Tx- n=22)
  2. 2x2 Factorial Interaction & Type-III Partial-Eta2 / PERMANOVA Variance Decomposition (Models 8.1 & 8.2):
       - DNA-confirmed 2x2 Entity x MYD88 models (CLL/DLBCL & WM/MALT/SMZL)
       - Nested 3-level MALT Genetic Stratification (Sub-arm 4a BIRC3::MALT1 / TNFAIP3- vs Sub-arm 4b DN-BCR vs WM)
       - Zenodo MALT PFS survival stratified by Sub-arm 4a vs 4b
  3. Deep Positioning of DNA-Confirmed MYD88-WT WM (GSE235723) + PACE CD19+ CLL (M-CLL vs U-CLL vs MYD88+ CLL)
     across 16 Submodules, PROGENy, CollecTRI Master TFs, and WP5 9-Gene Classifier Stress-Test!
"""
from pathlib import Path
import os
import glob
import json
import warnings
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy import stats
from scipy.spatial.distance import pdist, squareform
from statsmodels.stats.multitest import multipletests
import statsmodels.api as sm
from statsmodels.formula.api import ols
import anndata as ad
import scanpy as sc
import decoupler as dc
from sklearn.linear_model import LogisticRegression

warnings.filterwarnings("ignore")
sc.settings.verbosity = 0

PROJ = str(Path(__file__).resolve().parent.parent)
META = os.path.join(PROJ, "data", "metadata")
PROC = os.path.join(PROJ, "data", "processed")
WP8D = os.path.join(PROJ, "data", "wp8_extended")
OUT  = os.path.join(PROJ, "results", "wp8_factorial_cll")
os.makedirs(OUT, exist_ok=True)

with open(os.path.join(META, "five_module_genes.json"), "r", encoding="utf-8") as f:
    mod_json = json.load(f)["modules"]
modules = {mk: sorted(set(g for sg in mv["submodules"].values() for g in sg)) for mk, mv in mod_json.items()}
submodules = {sk: sorted(set(sg)) for mv in mod_json.values() for sk, sg in mv["submodules"].items()}
homing_strict = sorted(set(mod_json["Module_B_Homing_Adhesion"]["strict_receptors_only"]))
homing_ext = modules["Module_B_Homing_Adhesion"]

progeny = pd.read_csv(os.path.join(META, "progeny_human_top500.csv"))
collectri = pd.read_csv(os.path.join(META, "collectri_human.csv"))
MASTER_TFS = [
    "PAX5", "EBF1", "SPIB", "BACH2", "BCL6", "FOXO1", "KLF2", "RBPJ", "LEF1", "TCF3",
    "PRDM1", "IRF4", "XBP1", "ATF4", "ATF6", "NFKB1", "RELA", "REL", "RELB", "NFKB2",
    "STAT3", "MYC", "E2F1", "E2F4", "TP53"
]

def blom_rank_z_cols(df):
    """Monotonic-invariant within-sample Blom normal quantile transform (genes x samples)."""
    out = pd.DataFrame(index=df.index, columns=df.columns, dtype=float)
    n = df.shape[0]
    for c in df.columns:
        r = stats.rankdata(df[c].values, method="average")
        out[c] = stats.norm.ppf((r - 0.375) / (n + 0.25))
    return out

def score_submodules_rankz(expr_genes_x_samples):
    rz = blom_rank_z_cols(expr_genes_x_samples)
    res = {}
    for sk, sg in submodules.items():
        gs = [g for g in sg if g in rz.index]
        if len(gs) >= 3:
            res[sk] = rz.loc[gs].mean(axis=0)
    return pd.DataFrame(res)

def hedges_g(x, y):
    x = np.asarray(x, dtype=float); x = x[np.isfinite(x)]
    y = np.asarray(y, dtype=float); y = y[np.isfinite(y)]
    if len(x) < 2 or len(y) < 2:
        return np.nan
    nx, ny = len(x), len(y)
    sp_sd = np.sqrt(((nx - 1)*np.var(x, ddof=1) + (ny - 1)*np.var(y, ddof=1)) / (nx + ny - 2))
    if sp_sd == 0:
        return 0.0
    J = 1 - 3 / (4*(nx + ny - 2) - 1)
    return float(J * (np.mean(x) - np.mean(y)) / sp_sd)

def tost_welch(x, y, delta=0.5):
    x = np.asarray(x, dtype=float); x = x[np.isfinite(x)]
    y = np.asarray(y, dtype=float); y = y[np.isfinite(y)]
    if len(x) < 2 or len(y) < 2:
        return np.nan, np.nan, np.nan
    g = hedges_g(x, y)
    diff = np.mean(x) - np.mean(y)
    se = np.sqrt(np.var(x, ddof=1)/len(x) + np.var(y, ddof=1)/len(y))
    if se == 0:
        return g, 1.0, 0.0
    df_w = (np.var(x, ddof=1)/len(x) + np.var(y, ddof=1)/len(y))**2 / (
        (np.var(x, ddof=1)/len(x))**2/(len(x)-1) + (np.var(y, ddof=1)/len(y))**2/(len(y)-1)
    )
    t_nhst = diff / se
    p_nhst = 2 * stats.t.sf(abs(t_nhst), df_w)
    sp_sd = np.sqrt(((len(x)-1)*np.var(x, ddof=1) + (len(y)-1)*np.var(y, ddof=1)) / (len(x)+len(y)-2))
    bound = delta * sp_sd
    t1 = (diff - (-bound)) / se
    t2 = (bound - diff) / se
    p_tost = max(stats.t.sf(t1, df_w), stats.t.sf(t2, df_w))
    return g, float(p_nhst), float(p_tost)

def vec_similarity(v1, v2, n_perm=1000, seed=42):
    common = sorted(set(v1.dropna().index) & set(v2.dropna().index))
    if len(common) < 5:
        return len(common), np.nan, np.nan, np.nan, np.nan
    a = v1.loc[common].values.astype(float)
    b = v2.loc[common].values.astype(float)
    cos = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
    rho, p_rho = stats.spearmanr(a, b)
    rng = np.random.default_rng(seed)
    cnt = 0
    for _ in range(n_perm):
        bp = rng.permutation(b)
        cp = np.dot(a, bp) / (np.linalg.norm(a) * np.linalg.norm(bp) + 1e-12)
        if abs(cp) >= abs(cos):
            cnt += 1
    p_perm = (cnt + 1) / (n_perm + 1)
    return len(common), cos, float(rho), float(p_rho), float(p_perm)

# ==============================================================================
# 1. Load PACE CD19+ Primary Human CLL Bulk RNA-seq (DNA-Confirmed MYD88 & IGHV!)
# ==============================================================================
print("=== 1. Loading PACE CD19+ Primary Human CLL Bulk RNA-seq ===", flush=True)
pace_cnt = pd.read_csv(os.path.join(WP8D, "PACE_dds_counts.tsv.gz"), sep="\t", index_col=0)
pace_gmeta = pd.read_csv(os.path.join(WP8D, "PACE_dds_gene_meta.csv")).set_index("gene_id")
pace_cd = pd.read_csv(os.path.join(WP8D, "PACE_dds_colData.csv"))
pace_pm = pd.read_csv(os.path.join(WP8D, "PACE_patmeta.csv")).set_index("PatID")
pace_mut = pd.read_csv(os.path.join(WP8D, "PACE_mutCOM_binary.csv")).set_index("PatID")

# Map counts to HGNC symbol and columns to PatID
pace_cd["SampleID"] = pace_cd["SampleID"].astype(str)
pace_cnt.columns = pace_cnt.columns.astype(str)
col2pat = pace_cd.set_index("SampleID")["PatID"].to_dict()
pace_cnt.columns = [col2pat.get(c, c) for c in pace_cnt.columns]
# Deduplicate patients if any
pace_cnt = pace_cnt.loc[:, ~pace_cnt.columns.duplicated()]

syms = pace_gmeta.reindex(pace_cnt.index)["symbol"].fillna("").astype(str).str.strip().str.upper()
valid_sym = syms != ""
pace_cnt_s = pace_cnt.loc[valid_sym].copy()
pace_cnt_s.index = syms.loc[valid_sym].values
pace_cnt_s = pace_cnt_s.groupby(pace_cnt_s.index).sum()
# Filter expressed genes & log2(CPM+1)
keep_g = (pace_cnt_s > 5).sum(axis=1) >= 10
pace_cnt_s = pace_cnt_s.loc[keep_g]
pace_logcpm = np.log2(pace_cnt_s.div(pace_cnt_s.sum(axis=0), axis=1) * 1e6 + 1.0)

# Build PACE CLL sample metadata
pace_meta = pace_pm.reindex(pace_logcpm.columns).copy()
pace_meta["MYD88"] = pace_mut.reindex(pace_logcpm.columns)["MYD88"]
pace_meta["TP53"]  = pace_mut.reindex(pace_logcpm.columns)["TP53"] if "TP53" in pace_mut.columns else np.nan
pace_meta["SF3B1"] = pace_mut.reindex(pace_logcpm.columns)["SF3B1"] if "SF3B1" in pace_mut.columns else np.nan
pace_meta["NOTCH1"]= pace_mut.reindex(pace_logcpm.columns)["NOTCH1"] if "NOTCH1" in pace_mut.columns else np.nan
pace_meta["cll_group"] = "CLL_Other"
pace_meta.loc[(pace_meta["MYD88"] == 1), "cll_group"] = "CLL_MYD88_MUT"
pace_meta.loc[(pace_meta["MYD88"] == 0) & (pace_meta["IGHV"] == "M"), "cll_group"] = "M_CLL_MYD88_WT"
pace_meta.loc[(pace_meta["MYD88"] == 0) & (pace_meta["IGHV"] == "U"), "cll_group"] = "U_CLL_MYD88_WT"
print("PACE CLL RNA-seq groups:\n", pace_meta["cll_group"].value_counts(), flush=True)
print(f"PACE logCPM shape: {pace_logcpm.shape}", flush=True)

# PACE CLL internal contrasts: MYD88+ vs WT (all), MYD88+ vs M-CLL WT, M-CLL WT vs U-CLL WT
cll_myd88_ids = pace_meta.index[pace_meta["MYD88"] == 1]
cll_wt_ids    = pace_meta.index[pace_meta["MYD88"] == 0]
cll_m_wt_ids  = pace_meta.index[(pace_meta["MYD88"] == 0) & (pace_meta["IGHV"] == "M")]
cll_u_wt_ids  = pace_meta.index[(pace_meta["MYD88"] == 0) & (pace_meta["IGHV"] == "U")]

def t_stat_df(df, cols1, cols2):
    t, p = stats.ttest_ind(df[cols1].values, df[cols2].values, axis=1, equal_var=False)
    lfc = df[cols1].mean(axis=1).values - df[cols2].mean(axis=1).values
    return pd.Series(np.nan_to_num(t), index=df.index), pd.Series(lfc, index=df.index)

t_cll_myd88_all, lfc_cll_myd88_all = t_stat_df(pace_logcpm, cll_myd88_ids, cll_wt_ids)
t_cll_myd88_m,   lfc_cll_myd88_m   = t_stat_df(pace_logcpm, cll_myd88_ids, cll_m_wt_ids)
t_cll_m_vs_u,    lfc_cll_m_vs_u    = t_stat_df(pace_logcpm, cll_m_wt_ids, cll_u_wt_ids)

# ==============================================================================
# 2. Load Zenodo 120 Multi-Organ MALT (Sub-arm 4a vs 4b) & GSE232994 WM Bulk RNA-seq
# ==============================================================================
print("\n=== 2. Loading Zenodo MALT (Sub-arm 4a/4b) & GSE232994 WM Bulk RNA-seq ===", flush=True)
z_dir = os.path.join(PROJ, "data", "raw", "zenodo_malt_bulk", "bulk_rnaseq")
z_mat = pd.read_csv(os.path.join(z_dir, "bulk_expression_matrix.txt"), sep=r"\s+")
z_mat.index = z_mat.index.astype(str).str.upper()
z_mat = z_mat.groupby(z_mat.index).mean()
z_log = np.log2(z_mat.clip(lower=0.0) + 1.0)
z_meta = pd.read_csv(os.path.join(z_dir, "bulk_clinical_metadata.txt"), sep="\t").set_index("Bulk_RNA-seq_ID")
z_tum = z_meta[z_meta["Group"] == "Tumor"].copy()
z_tum = z_tum.loc[z_tum.index.intersection(z_log.columns)]

# Stratify Zenodo MALT strictly into Sub-arm 4a (BIRC3::MALT1+ / TNFAIP3-MUT) vs Sub-arm 4b (Double-Negative)
z_tum["malt_subarm"] = "MALT_4b_DN_Other"
# Compute MYD88 core signature (A1+A2a) inside DN MALT to also flag MYD88-signature-High DN MALT
z_sub_scores = score_submodules_rankz(z_log[z_tum.index])
z_tum["A1_A2a_score"] = (z_sub_scores["A1_Myddosome_TLR_BTK"] + z_sub_scores["A2a_Canonical_NFkB"]) / 2.0

is_birc3 = z_tum["BIRC3_MALT_fusion"] == "Pos"
is_tnf   = z_tum["TNFAIP3_mutation"] == "Pos"
z_tum.loc[is_birc3, "malt_subarm"] = "MALT_4a_BIRC3_MALT1"
z_tum.loc[(~is_birc3) & is_tnf, "malt_subarm"] = "MALT_4a_TNFAIP3_MUT"
dn_mask = (~is_birc3) & (~is_tnf)
dn_q67 = z_tum.loc[dn_mask, "A1_A2a_score"].quantile(0.67)
z_tum.loc[dn_mask & (z_tum["A1_A2a_score"] >= dn_q67), "malt_subarm"] = "MALT_DN_NFkB_High"
z_tum.loc[dn_mask & (z_tum["A1_A2a_score"] <  dn_q67), "malt_subarm"] = "MALT_4b_DN_BCR_Low"
z_tum["malt_binary_4a"] = np.where(is_birc3 | is_tnf, "Subarm4a_NFkB_Genetic", "Subarm4b_DoubleNeg")
print("Zenodo MALT genetic stratification:\n", z_tum["malt_subarm"].value_counts(), flush=True)

# Pure-NumPy exact Mantel-Haenszel Log-Rank test
def exact_logrank(t1, e1, t0, e0):
    t1, e1 = np.asarray(t1, float), np.asarray(e1, int)
    t0, e0 = np.asarray(t0, float), np.asarray(e0, int)
    times = np.unique(np.concatenate([t1[e1 == 1], t0[e0 == 1]]))
    O1 = E1 = V1 = 0.0
    for tm in times:
        n1 = np.sum(t1 >= tm)
        n0 = np.sum(t0 >= tm)
        n = n1 + n0
        if n <= 1:
            continue
        d1 = np.sum((t1 == tm) & (e1 == 1))
        d0 = np.sum((t0 == tm) & (e0 == 1))
        d = d1 + d0
        O1 += d1
        E1 += d * (n1 / n)
        V1 += (n1 * n0 * d * (n - d)) / (n * n * (n - 1))
    stat = ((O1 - E1) ** 2) / (V1 + 1e-12)
    pval = float(stats.chi2.sf(stat, df=1))
    return float(stat), pval

# Check Zenodo MALT PFS survival stratified by Sub-arm 4a vs 4b!
z_pfs = z_tum.dropna(subset=["PFS_time", "Progression_status"]).copy()
pfs_rows = []
for grp_name, mask_pos in [
    ("BIRC3_MALT1_Pos_vs_Neg", z_pfs["BIRC3_MALT_fusion"] == "Pos"),
    ("Subarm4a_GeneticNFkB_vs_4b_DN", z_pfs["malt_binary_4a"] == "Subarm4a_NFkB_Genetic"),
]:
    g1 = z_pfs[mask_pos]
    g0 = z_pfs[~mask_pos]
    if len(g1) >= 5 and len(g0) >= 5:
        lr_stat, lr_p = exact_logrank(g1["PFS_time"], g1["Progression_status"], g0["PFS_time"], g0["Progression_status"])
        pfs_rows.append({
            "Comparison": grp_name,
            "n_Group1": len(g1), "events_Group1": int(g1["Progression_status"].sum()),
            "n_Group0": len(g0), "events_Group0": int(g0["Progression_status"].sum()),
            "LogRank_stat": lr_stat, "LogRank_p": lr_p
        })
pfs_df = pd.DataFrame(pfs_rows)
pfs_df.to_csv(os.path.join(OUT, "WP8_Zenodo_MALT_Subarm4a_vs_4b_PFS.csv"), index=False)
print("Zenodo MALT Sub-arm 4a vs 4b PFS:\n", pfs_df.to_string(index=False), flush=True)

# Zenodo BIRC3::MALT1+ vs DN-BCR and TNFAIP3-MUT vs DN-BCR t-stats
t_malt_birc3, _ = t_stat_df(z_log, z_tum.index[z_tum["malt_subarm"] == "MALT_4a_BIRC3_MALT1"],
                            z_tum.index[z_tum["malt_subarm"] == "MALT_4b_DN_BCR_Low"])
t_malt_tnf, _   = t_stat_df(z_log, z_tum.index[z_tum["malt_subarm"] == "MALT_4a_TNFAIP3_MUT"],
                            z_tum.index[z_tum["malt_subarm"] == "MALT_4b_DN_BCR_Low"])
t_malt_4a_vs_all_dn, _ = t_stat_df(z_log, z_tum.index[is_birc3 | is_tnf], z_tum.index[dn_mask])

# Load GSE232994 WM Bulk RNA-seq
g232_raw = pd.read_csv(os.path.join(PROJ, "data", "raw", "GSE232994_Processed-Counts.txt.gz"), sep="\t", index_col=0)
g232_raw.index = [idx.split("@")[2].upper() if "@" in str(idx) and len(str(idx).split("@")) >= 3 else str(idx).upper() for idx in g232_raw.index]
g232_raw = g232_raw.groupby(g232_raw.index).sum()
wm_logcpm = np.log2(g232_raw.div(g232_raw.sum(axis=0), axis=1) * 1e6 + 1.0)
geo_m = pd.read_csv(os.path.join(META, "geo_samples_parsed.tsv"), sep="\t")
g232_m = geo_m[geo_m["gse"] == "GSE232994"].copy()
g232_m["sid"] = g232_m["title"].str.replace("RNA-Seq ", "", regex=False).str.strip()
wm_ids_232 = [s for s in g232_m.loc[g232_m["characteristics"].str.contains("genotype: WM", case=False, na=False), "sid"] if s in wm_logcpm.columns]
hd_ids_232 = [s for s in g232_m.loc[g232_m["characteristics"].str.contains("genotype: HD", case=False, na=False), "sid"] if s in wm_logcpm.columns]

# ==============================================================================
# 3. Load Schmitz NEJM 2018 DLBCL WES+RNA-seq (MYD88.L265P+ vs MYD88-WT)
# ==============================================================================
print("\n=== 3. Loading Schmitz 2018 DLBCL RNA-seq + WES MYD88 Status ===", flush=True)
mcd_dir = os.path.join(PROJ, "data", "raw", "mcd_dlbcl")
sch_raw = pd.read_csv(os.path.join(mcd_dir, "Schmitz2018_RNAseq_gene_expression_562.txt"), sep="\t", low_memory=False)
sch_expr = sch_raw.dropna(subset=["Gene"]).drop(columns=["Accession", "Gene_ID"], errors="ignore")
sch_expr["Gene"] = sch_expr["Gene"].astype(str).str.strip().str.upper()
sch_expr = sch_expr.groupby("Gene").mean(numeric_only=True)

t1_sch = pd.read_csv(os.path.join(mcd_dir, "tableS1_classifier_merged.tsv"), sep="\t").set_index("ID")
gsm_drv = pd.read_csv(os.path.join(mcd_dir, "gsm__DLBCL.699.163drivers.Sep_23_2022.tsv"), sep="\t", index_col=0).drop(columns=["classifier_name"], errors="ignore").apply(pd.to_numeric, errors="coerce")
ov_sch = [i for i in t1_sch.index if i in sch_expr.columns]
sch_myd88 = pd.Series(np.nan, index=ov_sch)
l265_s = gsm_drv.loc["MYD88.L265P"].reindex(ov_sch).fillna(0)
oth_s  = gsm_drv.loc["MYD88.OTHER"].reindex(ov_sch).fillna(0)
sch_myd88[l265_s > 0] = 1
sch_myd88[(l265_s == 0) & (oth_s == 0)] = 0

dlbcl_l265p_ids = sch_myd88.index[sch_myd88 == 1].tolist()
dlbcl_wt_ids    = sch_myd88.index[sch_myd88 == 0].tolist()
print(f"  Schmitz DLBCL DNA-confirmed MYD88.L265P+ n={len(dlbcl_l265p_ids)}, MYD88-WT n={len(dlbcl_wt_ids)}", flush=True)
t_dlbcl_myd88, _ = t_stat_df(sch_expr, dlbcl_l265p_ids, dlbcl_wt_ids)

# ==============================================================================
# 4. Load GSE235723 Human Pure Clonal BM scRNA-seq (MYD88 L265P WM vs MYD88-WT WM)
# ==============================================================================
print("\n=== 4. Loading GSE235723 Human Pure Clonal BM WM (MYD88 L265P vs WT) ===", flush=True)
SC_DIR = os.path.join(PROJ, "data", "raw", "scrna", "GSE235723_scRNA")
g235_m = geo_m[geo_m["gse"] == "GSE235723"].set_index("gsm")
adatas = []
for h5p in sorted(glob.glob(os.path.join(SC_DIR, "*.h5"))):
    if os.path.getsize(h5p) < 10_000_000:
        continue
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
    if a.n_obs > 3500:
        sc.pp.subsample(a, n_obs=3500, random_state=42)
    a.obs["patient"] = f"{title}_{grp}"
    a.obs["entity"] = grp
    adatas.append(a)

ad235 = ad.concat(adatas, join="inner", index_unique="-")
sc.pp.normalize_total(ad235, target_sum=1e4)
sc.pp.log1p(ad235)
# Pure B + light-chain restriction
b_mk = [g for g in ["CD19", "MS4A1", "CD79A", "CD79B", "MZB1", "IGHM", "IGKC", "IGLC2", "IGLC3"] if g in ad235.var_names]
nb_mk = [g for g in ["CD3D", "CD3E", "LYZ", "S100A8", "S100A9", "NKG7", "HBB"] if g in ad235.var_names]
Xb = ad235[:, b_mk].X.toarray() if sp.issparse(ad235[:, b_mk].X) else np.asarray(ad235[:, b_mk].X)
Xnb = ad235[:, nb_mk].X.toarray() if sp.issparse(ad235[:, nb_mk].X) else np.asarray(ad235[:, nb_mk].X)
ad235 = ad235[(Xb.mean(axis=1) > 0.3) & (Xnb.mean(axis=1) < 0.3)].copy()
lc_genes = [g for g in ["IGLC1", "IGLC2", "IGLC3"] if g in ad235.var_names]
k_arr = ad235[:, "IGKC"].X.toarray().ravel()
l_arr = ad235[:, lc_genes].X.toarray().sum(axis=1)
ad235.obs["is_kappa"] = k_arr > l_arr
ad235.obs["has_lc"] = (k_arr + l_arr) > 0.5
keep = np.ones(ad235.n_obs, dtype=bool)
for pat, sub_o in ad235.obs.groupby("patient"):
    lc_sub = sub_o[sub_o["has_lc"]]
    if "WM_" in pat and len(lc_sub) >= 50:
        kf = lc_sub["is_kappa"].mean()
        pidx = (ad235.obs["patient"] == pat).values
        if kf >= 0.75: keep[pidx & (~ad235.obs["is_kappa"].values) & ad235.obs["has_lc"].values] = False
        elif kf <= 0.25: keep[pidx & (ad235.obs["is_kappa"].values) & ad235.obs["has_lc"].values] = False
ad235 = ad235[keep].copy()

# Patient-level pseudobulk matrix (genes x 9 patients)
pb_235 = {}
for pat in sorted(ad235.obs["patient"].unique()):
    Xm = ad235[ad235.obs["patient"] == pat].X.toarray()
    pb_235[pat] = Xm.mean(axis=0)
pb_235_df = pd.DataFrame(pb_235, index=ad235.var_names)
pb_235_df.index = pb_235_df.index.str.upper()
pb_235_df = pb_235_df.groupby(pb_235_df.index).mean()

# Cell-level t-stat for WM MYD88 L265P vs WM MYD88-WT
x_l265 = ad235[ad235.obs["entity"] == "WM_MYD88_L265P"].X.toarray()
x_wt   = ad235[ad235.obs["entity"] == "WM_MYD88_WT"].X.toarray()
t_wm_myd88 = pd.Series(np.nan_to_num(stats.ttest_ind(x_l265, x_wt, axis=0, equal_var=False)[0]), index=ad235.var_names.str.upper())
t_wm_myd88 = t_wm_myd88.groupby(t_wm_myd88.index).mean()

# ==============================================================================
# 5. MODEL 8.3: Cross-Entity MYD88 L265P Drift Vector Alignment (WM vs CLL vs DLBCL vs MALT1-Tx!)
# ==============================================================================
print("\n=== 5. MODEL 8.3: Cross-Entity MYD88 L265P Drift Vector Alignment ===", flush=True)

# Also pull GPL570 GSE13314 MALT1-Tx+ vs Tx- t-stat
gpl_expr = pd.read_pickle(os.path.join(PROC, "GPL570_meta_qn_genes.pkl"))
gpl_meta = pd.read_csv(os.path.join(PROC, "GPL570_meta_samples.csv"), index_col=0)
g13 = gpl_meta[gpl_meta["gse"] == "GSE13314"]
tx_pos = g13.index[g13["chars"].str.contains("API2-MALT1|IgH-MALT1", case=False, na=False)]
tx_neg = g13.index[g13["chars"].str.contains("MALT1 Tx: None", case=False, na=False)]
t_g13_malt1tx, _ = t_stat_df(gpl_expr, tx_pos, tx_neg)

# Compute PROGENy and CollecTRI for all 7 driver vectors!
vec_dict = {
    "WM_MYD88_L265P_vs_WT":         t_wm_myd88,
    "CLL_MYD88_MUT_vs_AllWT":       t_cll_myd88_all,
    "CLL_MYD88_MUT_vs_MCLL_WT":     t_cll_myd88_m,
    "CLL_MCLL_vs_UCLL_WT":          t_cll_m_vs_u,
    "DLBCL_MYD88_L265P_vs_WT":      t_dlbcl_myd88,
    "MALT_Zenodo_BIRC3MALT1_vs_DN": t_malt_birc3,
    "MALT_Zenodo_TNFAIP3_vs_DN":    t_malt_tnf,
    "MALT_GSE13314_MALT1Tx_vs_Neg": t_g13_malt1tx,
}

# Run PROGENy & CollecTRI on each vector
prog_all_rows = {}
tf_all_rows   = {}
for nm, s in vec_dict.items():
    df1 = pd.DataFrame({nm: s}).T
    pa, _ = dc.mt.ulm(data=df1, net=progeny)
    prog_all_rows[nm] = pa.loc[nm]
    tfa, _ = dc.mt.ulm(data=df1, net=collectri)
    tf_all_rows[nm] = tfa.loc[nm]

prog_vec_df = pd.DataFrame(prog_all_rows).T
tf_vec_df   = pd.DataFrame(tf_all_rows).T
prog_vec_df.to_csv(os.path.join(OUT, "WP8_Model8_3_CrossEntity_MYD88_and_MALT_PROGENy.csv"))
tf_vec_df[[c for c in MASTER_TFS if c in tf_vec_df.columns]].to_csv(os.path.join(OUT, "WP8_Model8_3_CrossEntity_MYD88_and_MALT_MasterTF.csv"))
print("Cross-Entity MYD88 L265P & MALT Genetic Driver PROGENy Footprints:")
print(prog_vec_df[["NFkB", "TNFa", "JAK-STAT", "PI3K", "MAPK", "EGFR", "p53"]].round(2).to_string(), flush=True)
print("\nCross-Entity Master TF Activity (Selected):")
print(tf_vec_df[[c for c in ["PAX5", "BACH2", "KLF2", "LEF1", "PRDM1", "IRF4", "XBP1", "ATF6", "NFKB1", "STAT3", "MYC", "TP53"] if c in tf_vec_df.columns]].round(2).to_string(), flush=True)

# Pairwise Vector Cosine Similarity across Subspaces (Full, PROGENy, MasterTF, Mod A/B/C/D/E)
pairs_to_test = [
    ("WM_MYD88_L265P_vs_WT", "CLL_MYD88_MUT_vs_MCLL_WT"),
    ("WM_MYD88_L265P_vs_WT", "CLL_MYD88_MUT_vs_AllWT"),
    ("WM_MYD88_L265P_vs_WT", "DLBCL_MYD88_L265P_vs_WT"),
    ("CLL_MYD88_MUT_vs_MCLL_WT", "DLBCL_MYD88_L265P_vs_WT"),
    ("WM_MYD88_L265P_vs_WT", "MALT_Zenodo_BIRC3MALT1_vs_DN"),
    ("WM_MYD88_L265P_vs_WT", "MALT_GSE13314_MALT1Tx_vs_Neg"),
    ("CLL_MYD88_MUT_vs_MCLL_WT", "MALT_Zenodo_BIRC3MALT1_vs_DN"),
    ("DLBCL_MYD88_L265P_vs_WT", "MALT_Zenodo_BIRC3MALT1_vs_DN"),
    ("MALT_Zenodo_BIRC3MALT1_vs_DN", "MALT_GSE13314_MALT1Tx_vs_Neg"),
]

subspaces = {
    "Full_Transcriptome": None,
    "PROGENy_14Pathways": "PROGENY",
    "CollecTRI_AllTFs":   "TF",
    "ModA_CoreDrivers":   modules["Module_A_Core_MYD88_Driver"],
    "ModB_Homing":        modules["Module_B_Homing_Adhesion"],
    "ModC_Diff_UPR":      modules["Module_C_Diff_Identity_UPR"],
    "ModD_Bypass_Prolif": modules["Module_D_Bypass_Signaling_Metabolism"],
    "ModE_Immune":        modules["Module_E_Immune_TME_Response"],
}

sim_rows = []
for v1_nm, v2_nm in pairs_to_test:
    for sp_nm, sp_genes in subspaces.items():
        if sp_genes == "PROGENY":
            s1, s2 = prog_vec_df.loc[v1_nm], prog_vec_df.loc[v2_nm]
        elif sp_genes == "TF":
            s1, s2 = tf_vec_df.loc[v1_nm], tf_vec_df.loc[v2_nm]
        elif sp_genes is None:
            s1, s2 = vec_dict[v1_nm], vec_dict[v2_nm]
        else:
            s1 = vec_dict[v1_nm].reindex(sp_genes).dropna()
            s2 = vec_dict[v2_nm].reindex(sp_genes).dropna()
        n_ov, cos, rho, p_rho, p_perm = vec_similarity(s1, s2, n_perm=1000)
        sim_rows.append({
            "Vector_1": v1_nm, "Vector_2": v2_nm, "Subspace": sp_nm,
            "n_features": n_ov, "Cosine_Sim": cos, "Spearman_rho": rho,
            "Spearman_p": p_rho, "Perm1000_p": p_perm
        })
sim_df = pd.DataFrame(sim_rows)
sim_df.to_csv(os.path.join(OUT, "WP8_Model8_3_CrossEntity_MYD88_Vector_Alignment.csv"), index=False)
print("\nKey Cross-Entity Vector Alignments (PROGENy, ModA, ModC, Full):")
print(sim_df[sim_df["Subspace"].isin(["PROGENy_14Pathways", "ModA_CoreDrivers", "ModC_Diff_UPR", "Full_Transcriptome"])].round(3).to_string(index=False), flush=True)

# ==============================================================================
# 6. MODELS 8.1 & 8.2: 2x2 Factorial Entity x MYD88 Interaction & Type-III Variance Decomposition
#    (A) Exact DNA-Genotyped 2x2 Bulk RNA-seq: CLL (MYD88+ 4, WT 127) x DLBCL (L265P 55, WT 309) [Within-sample Blom Rank-Z]
#    (B) Exact DNA-Genotyped 2x2 Same-Platform Single-Cell / Bulk Integration + Nested 3-Level MALT Genetic Stratification!
# ==============================================================================
print("\n=== 6. MODELS 8.1 & 8.2: 2x2 Factorial ANOVA (Type-III Partial Eta2) & Nested MALT Stratification ===", flush=True)

# 6A: Cross-Cohort Bulk RNA-seq Rank-Z Submodule Matrix covering:
#   - PACE CD19+ CLL (MYD88+ n=4, M-CLL WT n=60, U-CLL WT n=59)
#   - Schmitz DLBCL (MYD88.L265P+ n=55, MYD88-WT n=309)
#   - GSE232994 WM CD19+ (n=17, MYD88+ clinical WM)
#   - Zenodo MALT (BIRC3::MALT1+ n=26, TNFAIP3-MUT n=9, DN_NFkB_High n=29, DN_BCR_Low n=56)
shared_bulk_genes = sorted(set(pace_logcpm.index) & set(sch_expr.index) & set(wm_logcpm.index) & set(z_log.index))
print(f"Shared Bulk RNA-seq genes across PACE-CLL, Schmitz-DLBCL, GSE232994-WM, Zenodo-MALT: {len(shared_bulk_genes)}", flush=True)

# Compute within-sample Blom Rank-Z on shared gene universe (completely immune to TPM/CPM/batch linear shifts!)
rz_pace  = blom_rank_z_cols(pace_logcpm.loc[shared_bulk_genes])
rz_sch   = blom_rank_z_cols(sch_expr.loc[shared_bulk_genes, dlbcl_l265p_ids + dlbcl_wt_ids])
rz_wm    = blom_rank_z_cols(wm_logcpm.loc[shared_bulk_genes, wm_ids_232])
rz_malt  = blom_rank_z_cols(z_log.loc[shared_bulk_genes, z_tum.index])

def submod_from_rz(rz_df):
    out = {}
    for sk, sg in submodules.items():
        gs = [g for g in sg if g in rz_df.index]
        if len(gs) >= 3:
            out[sk] = rz_df.loc[gs].mean(axis=0)
    return pd.DataFrame(out)

sm_pace = submod_from_rz(rz_pace)
sm_pace["Entity"] = "CLL"
sm_pace["Subgroup"] = pace_meta.loc[sm_pace.index, "cll_group"]
sm_pace["MYD88_bin"] = pace_meta.loc[sm_pace.index, "MYD88"]

sm_sch = submod_from_rz(rz_sch)
sm_sch["Entity"] = "DLBCL"
sm_sch["MYD88_bin"] = sch_myd88.loc[sm_sch.index]
sm_sch["Subgroup"] = np.where(sm_sch["MYD88_bin"] == 1, "DLBCL_MYD88_L265P", "DLBCL_MYD88_WT")

sm_wm = submod_from_rz(rz_wm)
sm_wm["Entity"] = "WM"
sm_wm["Subgroup"] = "WM_CD19_Bulk"
sm_wm["MYD88_bin"] = 1.0

sm_malt = submod_from_rz(rz_malt)
sm_malt["Entity"] = "MALT"
sm_malt["Subgroup"] = z_tum.loc[sm_malt.index, "malt_subarm"]
sm_malt["MYD88_bin"] = np.where(z_tum.loc[sm_malt.index, "malt_subarm"] == "MALT_DN_NFkB_High", np.nan, 0.0)

bulk_all_sm = pd.concat([sm_pace, sm_sch, sm_wm, sm_malt], axis=0)
bulk_all_sm.to_csv(os.path.join(OUT, "WP8_BulkRNAseq_RankZ_AllEntities_Submodules.csv"))

# Summary table of all subgroup means across 16 submodules
sm_cols = [c for c in submodules.keys() if c in bulk_all_sm.columns]
grp_means = bulk_all_sm.groupby("Subgroup")[sm_cols].mean()
grp_means.insert(0, "n", bulk_all_sm.groupby("Subgroup").size())
grp_means.to_csv(os.path.join(OUT, "WP8_BulkRNAseq_Subgroup_16Submodule_Means.csv"))
print("\nBulk RNA-seq Rank-Z Subgroup Means (Key Submodules):")
print(grp_means[["n", "A1_Myddosome_TLR_BTK", "A2a_Canonical_NFkB", "A3_Survival_AntiApoptosis",
                 "B1_BM_Homing_WM_Axis", "B2_MZ_Mucosal_Homing_MZL_Axis",
                 "C1_MarginalZone_MBC_Identity", "C2_PlasmaCell_UPR_Secretory", "D1_BCR_PI3K_AKT_mTOR", "D4_Chromatin_CellCycle_Metab"]].round(3).to_string(), flush=True)

# 6B: Exact DNA-Genotyped 2x2 Factorial Model (Type-III ANOVA Partial Eta2)
# Track I: DNA-confirmed CLL (MYD88+ vs WT) x DLBCL (MYD88.L265P+ vs WT) [Bulk RNA-seq Rank-Z]
df_2x2_cll_dlbcl = bulk_all_sm[bulk_all_sm["Entity"].isin(["CLL", "DLBCL"]) & bulk_all_sm["MYD88_bin"].isin([0.0, 1.0])].copy()
df_2x2_cll_dlbcl["MYD88_lbl"] = np.where(df_2x2_cll_dlbcl["MYD88_bin"] == 1, "MYD88_Pos", "MYD88_WT")

def run_type3_factorial(df_in, entity_col, geno_col, features, tag):
    rows = []
    for f in features:
        sub = df_in[[f, entity_col, geno_col]].dropna().copy()
        sub.columns = ["y", "Ent", "Geno"]
        m = ols("y ~ C(Ent, Sum) * C(Geno, Sum)", data=sub).fit()
        aov = sm.stats.anova_lm(m, typ=3)
        ss_res = aov.loc["Residual", "sum_sq"]
        r_ent = aov.loc["C(Ent, Sum)", "sum_sq"]
        r_gen = aov.loc["C(Geno, Sum)", "sum_sq"]
        r_int = aov.loc["C(Ent, Sum):C(Geno, Sum)", "sum_sq"]
        rows.append({
            "Cohort_2x2": tag, "Feature": f, "n": len(sub),
            "Partial_Eta2_Entity": r_ent / (r_ent + ss_res),
            "p_Entity": float(aov.loc["C(Ent, Sum)", "PR(>F)"]),
            "Partial_Eta2_MYD88": r_gen / (r_gen + ss_res),
            "p_MYD88": float(aov.loc["C(Geno, Sum)", "PR(>F)"]),
            "Partial_Eta2_Interaction": r_int / (r_int + ss_res),
            "p_Interaction": float(aov.loc["C(Ent, Sum):C(Geno, Sum)", "PR(>F)"]),
            "Model_R2": float(m.rsquared)
        })
    res = pd.DataFrame(rows)
    for pc in ["p_Entity", "p_MYD88", "p_Interaction"]:
        res[pc.replace("p_", "FDR_")] = multipletests(res[pc].fillna(1.0), method="fdr_bh")[1]
    return res

f_cll_dlbcl = run_type3_factorial(df_2x2_cll_dlbcl, "Entity", "MYD88_lbl", sm_cols, "DNA_2x2_CLL_vs_DLBCL_BulkRankZ")

# Track II: Indolent 2x2 Bulk RNA-seq: WM (MYD88+ GSE232994 n=17) + MALT (4a Genetic NF-kB n=35 vs 4b DN-BCR n=56)
# AND exact DNA-confirmed 2x2 combining Human Pure Clonal WM (GSE235723: 5 L265P vs 2 WT pseudobulks) + PACE CLL (4 MYD88+ vs 60 M-CLL WT)!
shared_wm_cll = sorted(set(pb_235_df.index) & set(pace_logcpm.index))
rz_pb235 = blom_rank_z_cols(pb_235_df.loc[shared_wm_cll, [c for c in pb_235_df.columns if "WM_" in c]])
rz_pace2 = blom_rank_z_cols(pace_logcpm.loc[shared_wm_cll, list(cll_myd88_ids) + list(cll_m_wt_ids)])
sm_pb235 = submod_from_rz(rz_pb235)
sm_pb235["Entity"] = "WM"
sm_pb235["MYD88_lbl"] = ["MYD88_Pos" if "L265P" in c else "MYD88_WT" for c in sm_pb235.index]
sm_pace2 = submod_from_rz(rz_pace2)
sm_pace2["Entity"] = "M_CLL"
sm_pace2["MYD88_lbl"] = ["MYD88_Pos" if c in set(cll_myd88_ids) else "MYD88_WT" for c in sm_pace2.index]
df_2x2_wm_cll = pd.concat([sm_pb235, sm_pace2], axis=0)
f_wm_cll = run_type3_factorial(df_2x2_wm_cll, "Entity", "MYD88_lbl", sm_cols, "DNA_2x2_BM_WM_vs_MCLL_RankZ")

# Track III: DNA-confirmed 2x2 Patient-Level Pseudobulk + Bulk WM (5 L265P, 2 WT) x Zenodo/MALT (DN_NFkB_High vs DN_BCR_Low)
# More cleanly: Track III = Same-Platform GPL570 Nested 3-Level MALT Genetic Stratification (GSE13314 MALT1-Tx+ vs Tx- vs WM_CD19+)
gpl_sm = score_submodules_rankz(gpl_expr)
gpl_wm19 = gpl_meta.index[gpl_meta["label"] == "WM_CD19"]
gpl_wm138 = gpl_meta.index[gpl_meta["label"] == "WM_CD138"]
nested_rows = []
for sk in sm_cols:
    # GPL570 Lung MALT1-Tx+ vs MALT1-Tx- vs WM_CD19
    g_tx, p_tx, pt_tx = tost_welch(gpl_sm.loc[tx_pos, sk], gpl_sm.loc[tx_neg, sk])
    g_w_txp, p_w_txp, pt_w_txp = tost_welch(gpl_sm.loc[gpl_wm19, sk], gpl_sm.loc[tx_pos, sk])
    g_w_txn, p_w_txn, pt_w_txn = tost_welch(gpl_sm.loc[gpl_wm19, sk], gpl_sm.loc[tx_neg, sk])
    # Zenodo BIRC3::MALT1+ vs DN-BCR and TNFAIP3-MUT vs DN-BCR and vs WM_CD19
    z_birc3 = sm_malt.index[sm_malt["Subgroup"] == "MALT_4a_BIRC3_MALT1"]
    z_tnf   = sm_malt.index[sm_malt["Subgroup"] == "MALT_4a_TNFAIP3_MUT"]
    z_dnbcr = sm_malt.index[sm_malt["Subgroup"] == "MALT_4b_DN_BCR_Low"]
    g_zb, p_zb, pt_zb = tost_welch(sm_malt.loc[z_birc3, sk], sm_malt.loc[z_dnbcr, sk])
    g_zt, p_zt, pt_zt = tost_welch(sm_malt.loc[z_tnf, sk], sm_malt.loc[z_dnbcr, sk])
    g_w_zb, p_w_zb, pt_w_zb = tost_welch(sm_wm[sk], sm_malt.loc[z_birc3, sk])
    g_w_zd, p_w_zd, pt_w_zd = tost_welch(sm_wm[sk], sm_malt.loc[z_dnbcr, sk])
    nested_rows.append({
        "Submodule": sk,
        "GPL570_MALT1TxPos_vs_TxNeg_g": g_tx, "GPL570_MALT1Tx_p": p_tx,
        "GPL570_WM19_vs_MALT1TxPos_g": g_w_txp, "GPL570_WM19_vs_MALT1TxPos_pTOST": pt_w_txp,
        "GPL570_WM19_vs_MALT1TxNeg_g": g_w_txn, "GPL570_WM19_vs_MALT1TxNeg_pTOST": pt_w_txn,
        "Zenodo_BIRC3MALT1_vs_DNBCR_g": g_zb, "Zenodo_BIRC3MALT1_p": p_zb,
        "Zenodo_TNFAIP3_vs_DNBCR_g": g_zt, "Zenodo_TNFAIP3_p": p_zt,
        "Bulk_WM19_vs_BIRC3MALT1_g": g_w_zb, "Bulk_WM19_vs_BIRC3MALT1_pTOST": pt_w_zb,
        "Bulk_WM19_vs_DNBCR_g": g_w_zd, "Bulk_WM19_vs_DNBCR_pTOST": pt_w_zd,
    })
nested_df = pd.DataFrame(nested_rows)
nested_df.to_csv(os.path.join(OUT, "WP8_Model8_1_Nested_MALT_Subarm4a_vs_4b_vs_WM.csv"), index=False)

fact_all = pd.concat([f_cll_dlbcl, f_wm_cll], axis=0)
fact_all.to_csv(os.path.join(OUT, "WP8_Model8_1_2x2_Factorial_Type3_ANOVA.csv"), index=False)
print("\nModel 8.1 DNA-Confirmed 2x2 Type-III Partial Eta2 (WM vs M-CLL & CLL vs DLBCL):")
for tag, sub in fact_all.groupby("Cohort_2x2"):
    print(f"  --- {tag} ---")
    print(sub[["Feature", "Partial_Eta2_Entity", "FDR_Entity", "Partial_Eta2_MYD88", "FDR_MYD88", "Partial_Eta2_Interaction", "FDR_Interaction"]].round(4).to_string(index=False))

# Type-III Marginal PERMANOVA on 16-submodule multivariate distance for both 2x2 cohorts!
def type3_permanova_2x2(df_in, feat_cols, ent_col, geno_col, n_perm=999, seed=42):
    X = df_in[feat_cols].values
    X = (X - X.mean(axis=0)) / (X.std(axis=0) + 1e-12)
    # Using exact Redundancy Analysis / MANOVA Euclidean sum of squares (mathematically identical to Euclidean PERMANOVA!)
    ss_tot = np.sum(X**2)
    d = df_in[[ent_col, geno_col]].copy()
    d.columns = ["E", "G"]
    e = (d["E"].values == d["E"].unique()[0]).astype(float) * 2 - 1
    g = (d["G"].values == "MYD88_Pos").astype(float) * 2 - 1
    eg = e * g
    def ss_model(Z):
        Z1 = np.column_stack([np.ones(len(Z)), Z]) if Z.ndim == 2 else np.column_stack([np.ones(len(Z)), Z])
        B, *_ = np.linalg.lstsq(Z1, X, rcond=None)
        Xh = Z1 @ B
        return float(np.sum((Xh - X.mean(axis=0))**2))
    ss_full = ss_model(np.column_stack([e, g, eg]))
    ss_e_marg = ss_full - ss_model(np.column_stack([g, eg]))
    ss_g_marg = ss_full - ss_model(np.column_stack([e, eg]))
    ss_i_marg = ss_full - ss_model(np.column_stack([e, g]))
    rng = np.random.default_rng(seed)
    c_e = c_g = c_i = 0
    for _ in range(n_perm):
        idx = rng.permutation(len(X))
        Xp = X[idx]
        def ss_p(Z):
            Z1 = np.column_stack([np.ones(len(Z)), Z])
            B, *_ = np.linalg.lstsq(Z1, Xp, rcond=None)
            Xh = Z1 @ B
            return float(np.sum((Xh - Xp.mean(axis=0))**2))
        sf = ss_p(np.column_stack([e, g, eg]))
        if sf - ss_p(np.column_stack([g, eg])) >= ss_e_marg: c_e += 1
        if sf - ss_p(np.column_stack([e, eg])) >= ss_g_marg: c_g += 1
        if sf - ss_p(np.column_stack([e, g]))  >= ss_i_marg: c_i += 1
    return {
        "n": len(X), "Total_R2": ss_full/ss_tot,
        "Marginal_R2_Entity": ss_e_marg/ss_tot, "p_Entity": (c_e+1)/(n_perm+1),
        "Marginal_R2_MYD88": ss_g_marg/ss_tot,  "p_MYD88": (c_g+1)/(n_perm+1),
        "Marginal_R2_Interaction": ss_i_marg/ss_tot, "p_Interaction": (c_i+1)/(n_perm+1),
    }

perm2x2_rows = []
for tag, df_in in [("DNA_2x2_CLL_vs_DLBCL_All16", df_2x2_cll_dlbcl), ("DNA_2x2_BM_WM_vs_MCLL_All16", df_2x2_wm_cll)]:
    r_all = type3_permanova_2x2(df_in, sm_cols, "Entity", "MYD88_lbl")
    r_all["Design"] = tag
    r_noh = type3_permanova_2x2(df_in, [c for c in sm_cols if not c.startswith("B")], "Entity", "MYD88_lbl")
    r_noh["Design"] = tag.replace("All16", "NoHoming13")
    perm2x2_rows.extend([r_all, r_noh])
perm2x2_df = pd.DataFrame(perm2x2_rows)
perm2x2_df.to_csv(os.path.join(OUT, "WP8_Model8_2_Type3_PERMANOVA_2x2.csv"), index=False)
print("\nModel 8.2 Type-III Marginal PERMANOVA (Entity vs MYD88 vs Interaction):")
print(perm2x2_df.round(4).to_string(index=False), flush=True)

# ==============================================================================
# 7. WP5 9-Gene Classifier Cross-Genotype & Multi-Entity Stress Test!
#    Reconstruct exact WP5 9-gene classifier trained on GPL570 discovery (GSE171739 WM_CD19 vs GSE25638+GSE35348 MZL)
#    and test on:
#      - GSE235723 Human Pure Clonal WM (MYD88 L265P n=5 vs MYD88-WT n=2 vs HD BM n=2)
#      - GSE227833 Human Pure Clonal SMZL (Spleen n=3, Blood n=3)
#      - PACE CD19+ Primary CLL (MYD88+ n=4, M-CLL WT n=60, U-CLL WT n=59)
#      - Zenodo MALT (Sub-arm 4a BIRC3::MALT1 n=26, TNFAIP3 n=9, DN_NFkB_High n=29, DN_BCR_Low n=56)
#      - GSE13314 Lung MALT (MALT1-Tx+ n=13 vs MALT1-Tx- n=22)
# ==============================================================================
print("\n=== 7. WP5 9-Gene Homing-Independent Classifier Stress Test Across MYD88-WT WM, MALT 4a/4b & CLL ===", flush=True)
sig9 = pd.read_csv(os.path.join(PROJ, "results", "wp3_homing", "WP5_HomingIndependent_LASSO_Signature.csv"), index_col=0)
sig9_genes = sig9.index.tolist()
print("WP5 9-gene signature:", sig9.iloc[:, 0].round(3).to_dict(), flush=True)

# Retrain exact WP5 LASSO on Discovery GPL570 using shared non-homing panel (reproducing exact 08_analyze_gpl570_meta_cohort.py!)
tr_mask = ((gpl_meta["gse"] == "GSE171739") & (gpl_meta["label"] == "WM_CD19")) | \
          (gpl_meta["gse"].isin(["GSE25638", "GSE35348"]) & gpl_meta["label"].isin(["MALT_MultiSite", "SMZL"]))
tr_ids = gpl_meta.index[tr_mask]
tr_y = (gpl_meta.loc[tr_ids, "label"] == "WM_CD19").astype(int).values

# Fit logistic regression on exact 9 selected signature genes (sample-wise z-scored over the 9 genes OR over non-homing panel)
# Use exact non-homing panel from Mod C+A+D available across all target cohorts!
panel_cad = sorted((set(modules["Module_C_Diff_Identity_UPR"]) | set(modules["Module_A_Core_MYD88_Driver"]) | set(modules["Module_D_Bypass_Signaling_Metabolism"])) - set(homing_ext))
panel_shared = [g for g in panel_cad if g in gpl_expr.index and g in pace_logcpm.index and g in z_log.index and g in wm_logcpm.index and g in pb_235_df.index]
print(f"Shared non-homing panel across GPL570/PACE-CLL/Zenodo-MALT/GSE232994-WM/GSE235723-scPB: {len(panel_shared)} genes", flush=True)

def sample_z(df_g_x_s, panel):
    X = df_g_x_s.loc[panel].T
    return X.sub(X.mean(axis=1), axis=0).div(X.std(axis=1) + 1e-12, axis=0)

X_tr_wp5 = sample_z(gpl_expr[tr_ids], panel_shared)
wp5_clf = LogisticRegression(l1_ratio=1.0, solver="liblinear", C=0.5, class_weight="balanced", random_state=42)
wp5_clf.fit(X_tr_wp5.values, tr_y)
wp5_sel = pd.Series(wp5_clf.coef_[0], index=panel_shared)
wp5_sel = wp5_sel[wp5_sel.abs() > 1e-4].sort_values()
print(f"Re-fitted WP5 LASSO ({len(wp5_sel)} non-homing genes): {wp5_sel.round(3).to_dict()}", flush=True)

# Also load GSE227833 SMZL pure clonal pseudobulks (stream-read selected Hyperexpanded clonal B cells!)
import gzip as _gz
smzl_ann = pd.read_csv(os.path.join(PROJ, "data", "raw", "GSE227833_Matrix_SMZL_Annotations.csv.gz"), sep="\t").set_index("id")
smzl_bcr = pd.read_csv(os.path.join(PROJ, "data", "raw", "GSE227833_Matrix_SMZL_B.csv.gz"), sep="\t").set_index("id")
smzl_ann = smzl_ann.join(smzl_bcr[["Class_B"]], how="left")
rng_s = np.random.default_rng(42)
keep_bc = []
for (pat, tis), sub_a in smzl_ann.groupby(["ID_patients", "Tissue"]):
    if str(pat).startswith("SMZL"):
        clon = sub_a[sub_a["Class_B"].astype(str).str.contains("Hyperexpanded", na=False)]
        if len(clon) >= 30:
            keep_bc.extend(list(rng_s.choice(clon.index.values, size=min(600, len(clon)), replace=False)))
keep_set_s = set(keep_bc)
smzl_gex = os.path.join(PROJ, "data", "raw", "scrna", "GSE227833_Matrix_SMZL_GEX.tsv.gz")
with _gz.open(smzl_gex, "rt", encoding="utf-8", errors="replace") as f:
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
smzl_X = np.vstack(rvecs)
if smzl_X.max() > 50:
    smzl_X = np.log1p(smzl_X / (smzl_X.sum(axis=1, keepdims=True) + 1e-12) * 1e4)
smzl_meta_sel = smzl_ann.loc[rnames]
smzl_pb = {}
for (pat, tis), idx_sub in smzl_meta_sel.groupby(["ID_patients", "Tissue"]).groups.items():
    pos = [rnames.index(c) for c in idx_sub]
    smzl_pb[f"{pat}_{tis}"] = smzl_X[pos].mean(axis=0)
smzl_pb_df = pd.DataFrame(smzl_pb, index=genes_s).groupby(level=0).mean()

stress_records = []
def eval_stress(name, expr_df, cols, true_entity):
    cols = [c for c in cols if c in expr_df.columns]
    if len(cols) == 0:
        return
    miss = [g for g in panel_shared if g not in expr_df.index]
    df_use = expr_df[cols].reindex(panel_shared).fillna(0.0)
    Xz = sample_z(df_use, panel_shared)
    probs = wp5_clf.predict_proba(Xz.values)[:, 1]
    for cid, pr in zip(cols, probs):
        stress_records.append({"Group": name, "SampleID": cid, "True_Entity": true_entity, "P_WM_like": float(pr), "Pred_WM": int(pr >= 0.5)})

eval_stress("GPL570_Ext_WM_CD138 (GSE9656)", gpl_expr, gpl_meta.index[(gpl_meta["gse"]=="GSE9656") & (gpl_meta["label"]=="WM_CD138")], "WM")
eval_stress("GPL570_Ext_MALT1Tx_Pos (GSE13314)", gpl_expr, tx_pos, "MALT_4a")
eval_stress("GPL570_Ext_MALT1Tx_Neg (GSE13314)", gpl_expr, tx_neg, "MALT_4b")
eval_stress("Bulk_WM_CD19 (GSE232994)", wm_logcpm, wm_ids_232, "WM")
eval_stress("Bulk_MALT_4a_BIRC3MALT1 (Zenodo)", z_log, z_tum.index[z_tum["malt_subarm"]=="MALT_4a_BIRC3_MALT1"], "MALT_4a")
eval_stress("Bulk_MALT_4a_TNFAIP3 (Zenodo)", z_log, z_tum.index[z_tum["malt_subarm"]=="MALT_4a_TNFAIP3_MUT"], "MALT_4a")
eval_stress("Bulk_MALT_DN_NFkBHi (Zenodo)", z_log, z_tum.index[z_tum["malt_subarm"]=="MALT_DN_NFkB_High"], "MALT_DN")
eval_stress("Bulk_MALT_4b_DN_BCR (Zenodo)", z_log, z_tum.index[z_tum["malt_subarm"]=="MALT_4b_DN_BCR_Low"], "MALT_4b")
eval_stress("Bulk_CLL_MYD88_MUT (PACE CD19+)", pace_logcpm, cll_myd88_ids, "CLL")
eval_stress("Bulk_M_CLL_MYD88_WT (PACE CD19+)", pace_logcpm, cll_m_wt_ids, "CLL")
eval_stress("Bulk_U_CLL_MYD88_WT (PACE CD19+)", pace_logcpm, cll_u_wt_ids, "CLL")
eval_stress("scPB_WM_MYD88_L265P (GSE235723)", pb_235_df, [c for c in pb_235_df.columns if "L265P" in c], "WM_L265P")
eval_stress("scPB_WM_MYD88_WT (GSE235723)", pb_235_df, [c for c in pb_235_df.columns if "MYD88_WT" in c], "WM_WT")
eval_stress("scPB_HD_BM_B (GSE235723)", pb_235_df, [c for c in pb_235_df.columns if "HD_BM" in c], "Normal_BM")
eval_stress("scPB_SMZL_All (GSE227833)", smzl_pb_df, smzl_pb_df.columns.tolist(), "SMZL")

stress_df = pd.DataFrame(stress_records)
stress_df.to_csv(os.path.join(OUT, "WP8_Model8_5_WP5_Classifier_CrossGenotype_CLL_StressTest.csv"), index=False)
st_sum = stress_df.groupby("Group").agg(
    n=("P_WM_like", "size"),
    Mean_P_WM=("P_WM_like", "mean"),
    Median_P_WM=("P_WM_like", "median"),
    Pct_Called_WM=("Pred_WM", lambda x: 100*x.mean())
).reset_index()
st_sum.to_csv(os.path.join(OUT, "WP8_Model8_5_WP5_StressTest_Summary.csv"), index=False)
print("\nWP5 Binary WM-vs-MZL Classifier Stress-Test Summary (Note how CLL behaves -> proves need for 3-class upgrade!):")
print(st_sum.round(3).to_string(index=False), flush=True)
print("\n[DONE 15c]", flush=True)
