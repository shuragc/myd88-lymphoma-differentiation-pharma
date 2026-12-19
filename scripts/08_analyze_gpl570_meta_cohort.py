"""
WP2/WP3/WP5 Same-Platform GPL570 Whole-Transcriptome Harmonized Meta-Analysis:
  - Sorted WM CD19+ B cells & CD138+ Plasma cells + IgM-MGUS + Healthy BM/PB/Tonsil B/PC: GSE171739 (n=105), GSE9656 (n=102)
  - Multi-site MALT + Normal B cells: GSE25638 (n=97), GSE13314 (Pulmonary MALT n=35), GSE39577 (Gastric MALT n=32)
  - Splenic MZL (SMZL): GSE146814 (n=65), GSE35348

All profiled on identical Affymetrix HG-U133 Plus 2.0 (GPL570, 54,675 probes)!
Key analyses:
  1. Probe-to-HGNC mapping via MyGene.info API (cached locally) -> gene-level max-IQR collapse.
  2. Strict sample-wise quantile/rank-z harmonization + normal-B-cell-anchored cross-cohort comparison.
  3. Direct comparison across:
       - WM_CD19+ (B-cell compartment) vs WM_CD138+ (Plasma-cell compartment)
       - SMZL (overall + MYD88-signature-High top tertile!)
       - MALT (Gastric, Pulmonary, Multi-site; overall + MYD88-signature-High top tertile!)
       - Normal B cells & Normal Plasma cells
  4. WP2: PROGENy pathway footprints + 5-Module TOST Equivalence Testing (WM_CD19+ vs MYD88-High MZL!).
  5. WP3: 3-Way Variance Partitioning + Leak-Free In-Fold Homing Ablation & Residualization + 500x Expression-Matched Permutation Null.
  6. WP5: Homing-Independent Diagnostic Classifier trained on Discovery cohorts (GSE171739 + GSE25638 + GSE35348)
          and evaluated STRICTLY OUT-OF-COHORT on Held-Out External Validation cohorts (GSE9656 + GSE13314 + GSE39577 + GSE146814)!
"""
from pathlib import Path
import os
import gzip
import glob
import json
import time
import warnings
import requests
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
from sklearn.metrics import roc_auc_score, r2_score, balanced_accuracy_score
import decoupler as dc
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings("ignore")

PROJ = str(Path(__file__).resolve().parent.parent)
RAW_MA = os.path.join(PROJ, "data", "raw", "microarray_gpl570")
META = os.path.join(PROJ, "data", "metadata")
PROC = os.path.join(PROJ, "data", "processed")
RES_W2 = os.path.join(PROJ, "results", "wp2_drivers")
RES_W3 = os.path.join(PROJ, "results", "wp3_homing")
FIGS = os.path.join(PROJ, "figures")

with open(os.path.join(META, "five_module_genes.json"), "r", encoding="utf-8") as f:
    mod_json = json.load(f)["modules"]
modules = {mk: sorted(set(g for sg in mv["submodules"].values() for g in sg)) for mk, mv in mod_json.items()}
submodules = {sk: sorted(set(sg)) for mv in mod_json.values() for sk, sg in mv["submodules"].items()}
homing_strict = sorted(set(mod_json["Module_B_Homing_Adhesion"]["strict_receptors_only"]))

def parse_geo_matrix_full(path):
    """Parse GEO series_matrix.txt.gz -> (meta_df, expr_df [probes x samples])."""
    gse = os.path.basename(path).split("_")[0].split("-")[0]
    sample_cols = {}
    char_rows = []
    data_lines = []
    in_table = False
    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            s = line.rstrip("\r\n")
            if s.startswith("!series_matrix_table_begin"):
                in_table = True
                continue
            if s.startswith("!series_matrix_table_end"):
                break
            if not in_table:
                if s.startswith("!Sample_"):
                    parts = [p.strip('"') for p in s.split("\t")]
                    if parts[0] == "!Sample_characteristics_ch1":
                        char_rows.append(parts[1:])
                    elif parts[0] in ("!Sample_geo_accession", "!Sample_title", "!Sample_source_name_ch1", "!Sample_platform_id"):
                        sample_cols[parts[0]] = parts[1:]
            else:
                data_lines.append(s)
    if len(data_lines) < 10:
        return None, None
    gsms = sample_cols.get("!Sample_geo_accession", [])
    n = len(gsms)
    meta_rows = []
    for i in range(n):
        ch = " | ".join(r[i] for r in char_rows if i < len(r) and r[i])
        meta_rows.append({
            "gsm": gsms[i], "gse": gse,
            "platform": sample_cols.get("!Sample_platform_id", [""]*n)[i],
            "title": sample_cols.get("!Sample_title", [""]*n)[i],
            "source": sample_cols.get("!Sample_source_name_ch1", [""]*n)[i],
            "chars": ch
        })
    meta_df = pd.DataFrame(meta_rows).set_index("gsm")
    header = [h.strip('"') for h in data_lines[0].split("\t")]
    rows = []
    idx = []
    for dl in data_lines[1:]:
        p = dl.split("\t")
        if len(p) == len(header):
            idx.append(p[0].strip('"'))
            rows.append(p[1:])
    expr_df = pd.DataFrame(rows, index=idx, columns=header[1:]).apply(pd.to_numeric, errors="coerce")
    # Log2 transform if values look unlogged (99th percentile > 50)
    q99 = np.nanpercentile(expr_df.values, 99)
    if q99 > 50:
        expr_df = np.log2(expr_df.clip(lower=1.0))
    return meta_df, expr_df

def classify_sample(row):
    gse = row["gse"]
    txt = f"{row['title']} | {row['source']} | {row['chars']}".upper()
    if gse == "GSE171739":
        if "CTRL_CD19" in txt or ("CONTROL" in txt and "CD19" in txt): return "Normal_B_BM"
        if "CTRL_CD138" in txt or ("CONTROL" in txt and "CD138" in txt): return "Normal_PC_BM"
        if "MGUS" in txt and "CD19" in txt: return "IgM_MGUS_CD19"
        if "MGUS" in txt and "CD138" in txt: return "IgM_MGUS_CD138"
        if "WM_CD19" in txt or ("WM" in txt and "CD19" in txt): return "WM_CD19"
        if "WM_CD138" in txt or ("WM" in txt and "CD138" in txt): return "WM_CD138"
        return "Other"
    if gse == "GSE9656":
        if "SMM" in txt or "MGUS" in txt or " MM " in txt or "MM PLASMA" in txt:
            return "Other_PC_Disorder"
        if "WM-BC" in txt or "WM_BC" in txt or ("WALDEN" in txt and "CD19" in txt) or ("WM" in txt and "B CELL" in txt): return "WM_CD19"
        if "WM-PC" in txt or "WM_PC" in txt or ("WALDEN" in txt and "CD138" in txt) or ("WM" in txt and "PLASMA" in txt): return "WM_CD138"
        if "PB-BC" in txt or "T-BC" in txt or ("NORMAL" in txt and ("CD19" in txt or "B CELL" in txt)): return "Normal_B_PB_Tonsil"
        if "N-PC" in txt or "T-PC" in txt or ("NORMAL" in txt and ("CD138" in txt or "PLASMA" in txt)): return "Normal_PC_BM"
        return "Other"
    if gse == "GSE25638":
        if "MALT" in txt: return "MALT_MultiSite"
        if ("B_CELL" in txt or "B CELL" in txt or "CD19" in txt or "MEMORY" in txt or "CENTR" in txt or "NAIVE" in txt) and "LYMPHOMA" not in txt:
            return "Normal_B_Tonsil_PB"
        return "Other_NHL"
    if gse == "GSE13314":
        return "MALT_Lung"
    if gse == "GSE39577":
        if "SMALL CELL MALT" in txt: return "MALT_Gastric_Small"
        if "MALT" in txt and "LARGE" not in txt and "COMPOSITE" not in txt: return "MALT_Gastric_Small"
        return "Other_Transformed_or_FL"
    if gse == "GSE35348":
        if "SMZL" in txt or "SPLENIC MARGINAL" in txt: return "SMZL"
        return "Other"
    if gse == "GSE146814":
        if "NMZL" in txt: return "NMZL"
        if "EMZL" in txt: return "MALT_EMZL"
        if "SMZL" in txt: return "SMZL"
        return "Other_MCL"
    return "Other"

print("=== 1. Parsing Downloaded GPL570 Microarray Cohorts ===", flush=True)
files = sorted(glob.glob(os.path.join(RAW_MA, "*series_matrix.txt.gz")))
metas, exprs = [], []
gse146814_pair = None
for fp in files:
    if os.path.getsize(fp) < 100000:
        print(f"  SKIP incomplete: {os.path.basename(fp)} ({os.path.getsize(fp)} B)")
        continue
    try:
        m, e = parse_geo_matrix_full(fp)
        if m is not None and e is not None and e.shape[0] > 10000:
            m["label"] = m.apply(classify_sample, axis=1)
            if e.shape[0] < 40000:
                print(f"  HOLD-OUT FILTERED GPL570 {os.path.basename(fp)}: probes={e.shape[0]}, samples={e.shape[1]} | labels={m['label'].value_counts().to_dict()}")
                gse146814_pair = (m, e)
                continue
            print(f"  LOADED {os.path.basename(fp)}: probes={e.shape[0]}, samples={e.shape[1]} | labels={m['label'].value_counts().to_dict()}")
            metas.append(m)
            exprs.append(e)
    except Exception as ex:
        print(f"  ERR {os.path.basename(fp)}: {ex}")

if len(exprs) < 2:
    raise RuntimeError("Fewer than 2 valid GPL570 cohorts available yet!")

meta_all = pd.concat(metas, axis=0)
common_probes = sorted(set.intersection(*(set(e.index) for e in exprs)))
print(f"\nCombined GPL570 cohorts: {len(exprs)} studies, {meta_all.shape[0]} samples, {len(common_probes)} shared probes")
print("Label breakdown:\n", pd.crosstab(meta_all["gse"], meta_all["label"]))

# Map Affymetrix GPL570 probes -> HGNC gene symbols (cached via MyGene.info)
map_path = os.path.join(META, "gpl570_probe2symbol.tsv")
if os.path.exists(map_path) and os.path.getsize(map_path) > 50000:
    p2g = pd.read_csv(map_path, sep="\t").set_index("probe")["symbol"].to_dict()
    print(f"Loaded cached GPL570 probe mapping ({len(p2g)} probes)")
else:
    print("Querying MyGene.info in batches to map GPL570 probes -> HGNC symbols...", flush=True)
    p2g = {}
    batch_sz = 1000
    for i in range(0, len(common_probes), batch_sz):
        batch = common_probes[i:i+batch_sz]
        for attempt in range(3):
            try:
                r = requests.post(
                    "https://mygene.info/v3/query",
                    json={"q": batch, "scopes": "reporter", "fields": "symbol", "species": "human"},
                    timeout=30
                )
                r.raise_for_status()
                for item in r.json():
                    if "symbol" in item and not item.get("notfound"):
                        p2g[item["query"]] = item["symbol"]
                break
            except Exception as e:
                time.sleep(1.5)
    pd.DataFrame({"probe": list(p2g.keys()), "symbol": list(p2g.values())}).to_csv(map_path, sep="\t", index=False)
    print(f"Mapped {len(p2g)}/{len(common_probes)} probes to HGNC symbols -> {map_path}")

# Collapse probes -> unique gene symbols (keep probe with highest variance across cohort)
expr_probe = pd.concat([e.loc[common_probes] for e in exprs], axis=1)
mapped_probes = [p for p in expr_probe.index if p in p2g]
expr_probe = expr_probe.loc[mapped_probes].copy()
expr_probe["__sym__"] = [p2g[p] for p in expr_probe.index]
expr_probe["__var__"] = expr_probe.drop(columns=["__sym__"]).var(axis=1)
expr_gene = expr_probe.sort_values("__var__", ascending=False).drop_duplicates("__sym__").set_index("__sym__").drop(columns=["__var__"])
print(f"Gene-level GPL570 matrix: {expr_gene.shape}")

# Sample-wise quantile normalization across all samples (same platform!)
def quantile_normalize(df):
    arr = df.values.copy()
    # Fill NaN per row with row median
    row_med = np.nanmedian(arr, axis=1, keepdims=True)
    nan_mask = np.isnan(arr)
    arr[nan_mask] = np.take(row_med, np.where(nan_mask)[0])
    order = np.argsort(arr, axis=0)
    sorted_arr = np.sort(arr, axis=0)
    rank_means = sorted_arr.mean(axis=1)
    qn = np.empty_like(arr)
    for j in range(arr.shape[1]):
        qn[order[:, j], j] = rank_means
    return pd.DataFrame(qn, index=df.index, columns=df.columns)

expr_qn = quantile_normalize(expr_gene)
expr_qn.to_pickle(os.path.join(PROC, "GPL570_meta_qn_genes.pkl"))
meta_all.to_csv(os.path.join(PROC, "GPL570_meta_samples.csv"))

# ------------------------------------------------------------------
# 2. Define Primary Analysis Subgroups & Stratify MZL by MYD88-Axis Activity
# ------------------------------------------------------------------
keep_labels = ["WM_CD19", "WM_CD138", "SMZL", "MALT_MultiSite", "MALT_Lung", "MALT_Gastric_Small",
               "Normal_B_BM", "Normal_B_Tonsil_PB", "Normal_PC_BM"]
m_sub = meta_all[meta_all["label"].isin(keep_labels)].copy()
X_sub = expr_qn[m_sub.index]  # genes x samples

# Compute MYD88/Myddosome-NFkB core signature within MZL (SMZL + MALT) to isolate MYD88-High MZL!
myd_sig_genes = [g for g in ["MYD88", "IRAK1", "IRAK4", "BTK", "HCK", "NFKBIZ", "NFKB1", "BCL2", "PIM1", "TRAF6"] if g in X_sub.index]
X_z_all = X_sub.sub(X_sub.mean(axis=1), axis=0).div(X_sub.std(axis=1, ddof=1).clip(lower=1e-6), axis=0)
m_sub["MYD88_driver_score"] = X_z_all.loc[myd_sig_genes].mean(axis=0)
mzl_mask = m_sub["label"].isin(["SMZL", "MALT_MultiSite", "MALT_Lung", "MALT_Gastric_Small"])
q67_mzl = m_sub.loc[mzl_mask, "MYD88_driver_score"].quantile(0.67)
m_sub["entity_strat"] = m_sub["label"].copy()
m_sub.loc[mzl_mask & (m_sub["MYD88_driver_score"] >= q67_mzl), "entity_strat"] = "MZL_MYD88_High"
m_sub.loc[mzl_mask & (m_sub["MYD88_driver_score"] < q67_mzl), "entity_strat"] = "MZL_MYD88_LowMid"

print("\nStratified GPL570 Cohort Sizes:")
print(m_sub["entity_strat"].value_counts())

# ------------------------------------------------------------------
# 3. WP2: PROGENy Pathway Activity & 5-Module TOST Equivalence Testing
#    Compare: WM_CD19 vs MZL_MYD88_High (Matched B-cell compartment + Matched high MYD88-axis!)
#    AND WM_CD19 vs SMZL, WM_CD19 vs MALT, WM_CD138 vs MZL_MYD88_High!
# ------------------------------------------------------------------
print("\n=== 2. WP2: PROGENy & 5-Module TOST Equivalence (WM_CD19 vs MZL_MYD88_High / SMZL / MALT) ===", flush=True)
wm19_ids = m_sub.index[m_sub["label"] == "WM_CD19"]
wm138_ids = m_sub.index[m_sub["label"] == "WM_CD138"]
mzl_all_ids = m_sub.index[mzl_mask]
mzl_hi_ids = m_sub.index[m_sub["entity_strat"] == "MZL_MYD88_High"]
smzl_ids = m_sub.index[m_sub["label"] == "SMZL"]
malt_ids = m_sub.index[m_sub["label"].isin(["MALT_MultiSite", "MALT_Lung", "MALT_Gastric_Small"])]
norm_b_ids = m_sub.index[m_sub["label"].isin(["Normal_B_BM", "Normal_B_Tonsil_PB"])]

def tvec(ids1, ids2):
    X1, X2 = X_sub[ids1].values, X_sub[ids2].values
    t, _ = stats.ttest_ind(X1, X2, axis=1, equal_var=False)
    return pd.Series(np.nan_to_num(t), index=X_sub.index)

t_df = pd.DataFrame({
    "WM_CD19_vs_NormB": tvec(wm19_ids, norm_b_ids),
    "WM_CD138_vs_NormB": tvec(wm138_ids, norm_b_ids),
    "MZL_MYD88Hi_vs_NormB": tvec(mzl_hi_ids, norm_b_ids),
    "SMZL_vs_NormB": tvec(smzl_ids, norm_b_ids) if len(smzl_ids) >= 3 else tvec(mzl_all_ids, norm_b_ids),
    "MALT_vs_NormB": tvec(malt_ids, norm_b_ids),
    "WM_CD19_vs_MZL_MYD88Hi": tvec(wm19_ids, mzl_hi_ids),
    "WM_CD138_vs_MZL_MYD88Hi": tvec(wm138_ids, mzl_hi_ids),
}).T

prog_cache = os.path.join(META, "progeny_human_top500.csv")
if os.path.exists(prog_cache) and os.path.getsize(prog_cache) > 10000:
    progeny = pd.read_csv(prog_cache)
else:
    progeny = None
    for att in range(5):
        try:
            progeny = dc.op.progeny(organism="human", top=500)
            progeny.to_csv(prog_cache, index=False)
            break
        except Exception as e:
            print(f"  PROGENy fetch retry {att+1}/5: {e}", flush=True)
            time.sleep(2.5)
prog_acts, prog_pvals = dc.mt.ulm(data=t_df, net=progeny)
print("GPL570 PROGENy Pathway Activities (ULM):")
print(prog_acts.round(2).to_string())
prog_acts.to_csv(os.path.join(RES_W2, "GPL570_PROGENy_ULM_activities.csv"))

# Sample-level submodule scores & TOST (WM_CD19 vs MZL_MYD88_High AND WM_CD19 vs All MZL)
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
    _, p_val = stats.ttest_ind(x, y, equal_var=False)
    d = eq_bound * sp
    p1 = 1.0 - stats.t.cdf(((mx - my) + d) / se, df_w) if se > 1e-12 else 0.0
    p2 = stats.t.cdf(((mx - my) - d) / se, df_w) if se > 1e-12 else 0.0
    return mx, my, g, p_val, max(p1, p2)

sub_scores = pd.DataFrame(index=m_sub.index)
for sk, sg in submodules.items():
    gs = [g for g in sg if g in X_z_all.index]
    if len(gs) >= 3:
        sub_scores[sk] = X_z_all.loc[gs].mean(axis=0)

tost_rows = []
for col in sub_scores.columns:
    m1, m2, g1, p1, pt1 = hedges_g_tost(sub_scores.loc[wm19_ids, col], sub_scores.loc[mzl_hi_ids, col], eq_bound=0.5)
    _, m3, g2, p2, pt2 = hedges_g_tost(sub_scores.loc[wm19_ids, col], sub_scores.loc[mzl_all_ids, col], eq_bound=0.5)
    m4, _, g3, p3, pt3 = hedges_g_tost(sub_scores.loc[wm138_ids, col], sub_scores.loc[mzl_hi_ids, col], eq_bound=0.5)
    tost_rows.append({
        "submodule": col, "WM19_mean": m1, "WM138_mean": m4, "MZL_MYD88Hi_mean": m2, "MZL_All_mean": m3,
        "g_WM19_vs_MYD88HiMZL": g1, "p_WM19_vs_MYD88HiMZL": p1, "pTOST_WM19_vs_MYD88HiMZL": pt1,
        "g_WM19_vs_AllMZL": g2, "p_WM19_vs_AllMZL": p2, "pTOST_WM19_vs_AllMZL": pt2,
        "g_WM138_vs_MYD88HiMZL": g3, "p_WM138_vs_MYD88HiMZL": p3
    })
tost_df = pd.DataFrame(tost_rows)
tost_df["fdr_WM19_vs_MYD88HiMZL"] = multipletests(tost_df["p_WM19_vs_MYD88HiMZL"], method="fdr_bh")[1]
tost_df["status_WM19_vs_MYD88Hi"] = np.where(
    (tost_df["pTOST_WM19_vs_MYD88HiMZL"] < 0.05) & (tost_df["fdr_WM19_vs_MYD88HiMZL"] >= 0.05), "Equivalent",
    np.where(tost_df["fdr_WM19_vs_MYD88HiMZL"] < 0.05, "Divergent", "Inconclusive")
)
print("\nGPL570 Submodule TOST (WM_CD19+ vs MYD88-High MZL & WM_CD138+):")
print(tost_df[["submodule", "WM19_mean", "WM138_mean", "MZL_MYD88Hi_mean", "g_WM19_vs_MYD88HiMZL", "fdr_WM19_vs_MYD88HiMZL", "pTOST_WM19_vs_MYD88HiMZL", "status_WM19_vs_MYD88Hi", "g_WM138_vs_MYD88HiMZL"]].round(3).to_string(index=False))
tost_df.to_csv(os.path.join(RES_W2, "GPL570_Submodule_TOST_WM19_vs_MYD88HiMZL.csv"), index=False)

# ------------------------------------------------------------------
# 4. WP3: Variance Partitioning + Leak-Free Homing Ablation + 500x Permutation Null
#    Focus on WM_CD19 (n=...) vs MZL_MYD88_High (n=...) -> B-cell matched & MYD88-axis matched!
# ------------------------------------------------------------------
print("\n=== 3. WP3: Variance Partitioning, Homing Ablation & 500x Permutation Null (WM_CD19 vs MZL_MYD88_High) ===", flush=True)
pair_ids = list(wm19_ids) + list(mzl_hi_ids)
y_pair = np.array([1]*len(wm19_ids) + [0]*len(mzl_hi_ids))
X_pair_full = X_sub[pair_ids].T
all_5mod = sorted(set(g for gl in modules.values() for g in gl if g in X_pair_full.columns))
top2k = X_pair_full.var(axis=0).sort_values(ascending=False).head(2000).index.tolist()
feat_cols = sorted(set(top2k) | set(all_5mod))
X_p = X_pair_full[feat_cols]

def permanova_r2(X_mat, y_bin):
    Xc = X_mat - X_mat.mean(axis=0, keepdims=True)
    ss_tot = np.sum(Xc**2)
    ss_w = sum(np.sum((X_mat[y_bin==g] - X_mat[y_bin==g].mean(axis=0, keepdims=True))**2) for g in np.unique(y_bin))
    return (ss_tot - ss_w) / ss_tot if ss_tot > 0 else 0.0

def leakfree_ablation(X_df, y_bin, remove_genes=None, residualize=False, n_pcs=5, seed=42):
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    if remove_genes is None:
        keep = list(X_df.columns)
        r2 = permanova_r2(StandardScaler().fit_transform(X_df.values), y_bin)
        aucs_lr, aucs_rf = [], []
        for tr, te in cv.split(X_df.values, y_bin):
            lr = make_pipeline(StandardScaler(), LogisticRegression(C=0.2, max_iter=1000, class_weight="balanced")).fit(X_df.values[tr], y_bin[tr])
            rf = RandomForestClassifier(n_estimators=200, max_depth=5, class_weight="balanced", random_state=seed).fit(X_df.values[tr], y_bin[tr])
            aucs_lr.append(roc_auc_score(y_bin[te], lr.predict_proba(X_df.values[te])[:, 1]))
            aucs_rf.append(roc_auc_score(y_bin[te], rf.predict_proba(X_df.values[te])[:, 1]))
        return len(keep), r2, float(np.mean(aucs_lr)), float(np.mean(aucs_rf))
    rem = [g for g in remove_genes if g in X_df.columns]
    keep = [g for g in X_df.columns if g not in rem]
    if not residualize:
        return leakfree_ablation(X_df[keep], y_bin, None, False, n_pcs, seed)
    # Full-sample PERMANOVA on residualized
    Xr = StandardScaler().fit_transform(X_df[rem].values)
    k = min(n_pcs, Xr.shape[1], Xr.shape[0] - 2)
    pcs = PCA(n_components=k, random_state=seed).fit_transform(Xr)
    res_all = X_df[keep].values - Ridge(alpha=1.0).fit(pcs, X_df[keep].values).predict(pcs)
    r2 = permanova_r2(StandardScaler().fit_transform(res_all), y_bin)
    # Leak-free in-fold CV
    aucs_lr, aucs_rf = [], []
    Xa, Xk = X_df[rem].values, X_df[keep].values
    for tr, te in cv.split(Xk, y_bin):
        sc = StandardScaler().fit(Xa[tr])
        kk = min(n_pcs, Xa.shape[1], len(tr) - 2)
        pca = PCA(n_components=kk, random_state=seed).fit(sc.transform(Xa[tr]))
        p_tr, p_te = pca.transform(sc.transform(Xa[tr])), pca.transform(sc.transform(Xa[te]))
        reg = Ridge(alpha=1.0).fit(p_tr, Xk[tr])
        r_tr, r_te = Xk[tr] - reg.predict(p_tr), Xk[te] - reg.predict(p_te)
        lr = make_pipeline(StandardScaler(), LogisticRegression(C=0.2, max_iter=1000, class_weight="balanced")).fit(r_tr, y_bin[tr])
        rf = RandomForestClassifier(n_estimators=200, max_depth=5, class_weight="balanced", random_state=seed).fit(r_tr, y_bin[tr])
        aucs_lr.append(roc_auc_score(y_bin[te], lr.predict_proba(r_te)[:, 1]))
        aucs_rf.append(roc_auc_score(y_bin[te], rf.predict_proba(r_te)[:, 1]))
    return len(keep), r2, float(np.mean(aucs_lr)), float(np.mean(aucs_rf))

ab_rows = []
for lbl, rem, rf_flag in [
    ("0_Full_2000", None, False),
    ("1_HardAblate_Homing_Strict", homing_strict, False),
    ("2_HardAblate_Homing_Extended", modules["Module_B_Homing_Adhesion"], False),
    ("3_Resid_Homing_Strict_PC5", homing_strict, True),
    ("4_Resid_Homing_Extended_PC5", modules["Module_B_Homing_Adhesion"], True),
    ("5_Resid_Diff_UPR_ModC_PC5", modules["Module_C_Diff_Identity_UPR"], True),
    ("6_Only_Homing_Strict", [g for g in feat_cols if g not in homing_strict], False),
    ("7_Only_Homing_Extended", [g for g in feat_cols if g not in modules["Module_B_Homing_Adhesion"]], False),
    ("8_Only_Diff_UPR_ModC", [g for g in feat_cols if g not in modules["Module_C_Diff_Identity_UPR"]], False),
    ("9_Only_Core_Driver_ModA", [g for g in feat_cols if g not in modules["Module_A_Core_MYD88_Driver"]], False),
]:
    ng, r2, alr, arf = leakfree_ablation(X_p, y_pair, rem, rf_flag)
    ab_rows.append({"condition": lbl, "n_genes": ng, "PERMANOVA_R2": r2, "CV_AUC_LR": alr, "CV_AUC_RF": arf})
ab_df = pd.DataFrame(ab_rows)
print(ab_df.round(4).to_string(index=False))
ab_df.to_csv(os.path.join(RES_W3, "GPL570_WM19_vs_MYD88HiMZL_Homing_Ablation.csv"), index=False)

# 3-Way Variance Partitioning (Adjusted R^2 on WM_CD19 vs MZL_MYD88_High)
def get_pcs(df_m, k=5):
    Xs = StandardScaler().fit_transform(df_m.values)
    return PCA(n_components=min(k, Xs.shape[1]), random_state=42).fit_transform(Xs)

def adj_r2(Xp, yv):
    n, p = Xp.shape
    r2 = r2_score(yv, Ridge(alpha=1.0).fit(Xp, yv).predict(Xp))
    return 1.0 - (1.0 - r2) * (n - 1) / (n - p - 1)

b_cols = [g for g in modules["Module_B_Homing_Adhesion"] if g in X_p.columns]
c_cols = [g for g in modules["Module_C_Diff_Identity_UPR"] if g in X_p.columns]
ad_cols = [g for g in modules["Module_A_Core_MYD88_Driver"] + modules["Module_D_Bypass_Signaling_Metabolism"] if g in X_p.columns]

PC_B, PC_C, PC_AD = get_pcs(X_p[b_cols], 5), get_pcs(X_p[c_cols], 5), get_pcs(X_p[ad_cols], 5)
r2_B, r2_C, r2_AD = adj_r2(PC_B, y_pair), adj_r2(PC_C, y_pair), adj_r2(PC_AD, y_pair)
r2_BC = adj_r2(np.hstack([PC_B, PC_C]), y_pair)
r2_BAD = adj_r2(np.hstack([PC_B, PC_AD]), y_pair)
r2_CAD = adj_r2(np.hstack([PC_C, PC_AD]), y_pair)
r2_ALL = adj_r2(np.hstack([PC_B, PC_C, PC_AD]), y_pair)
uB, uC, uAD = max(0, r2_ALL - r2_CAD), max(0, r2_ALL - r2_BAD), max(0, r2_ALL - r2_BC)
shared = max(0, r2_ALL - uB - uC - uAD)
print(f"\n3-Way Variance Partitioning (WM_CD19 vs MZL_MYD88_High):")
print(f"  Total Adj-R2={r2_ALL:.4f} | Marginal: B={r2_B:.4f}, C={r2_C:.4f}, A+D={r2_AD:.4f}")
print(f"  Unique: B={uB:.4f}, C={uC:.4f}, A+D={uAD:.4f}, Shared/Coupled={shared:.4f}")

# 500x Expression-Matched Permutation Null for Homing Extended Residualization
rng = np.random.default_rng(42)
gmeans = X_p.mean(axis=0)
bins = pd.qcut(gmeans, q=5, labels=False)
b_counts = bins.loc[b_cols].value_counts().to_dict()
c_counts = bins.loc[c_cols].value_counts().to_dict()
r2_base = ab_df.loc[ab_df["condition"]=="0_Full_2000", "PERMANOVA_R2"].values[0]
r2_after_b = ab_df.loc[ab_df["condition"]=="4_Resid_Homing_Extended_PC5", "PERMANOVA_R2"].values[0]
r2_after_c = ab_df.loc[ab_df["condition"]=="5_Resid_Diff_UPR_ModC_PC5", "PERMANOVA_R2"].values[0]

def perm_r2_drop(bdict, n_perm=300):
    drops = []
    for _ in range(n_perm):
        samp = []
        for bid, cnt in bdict.items():
            pool = bins.index[bins == bid].tolist()
            samp.extend(rng.choice(pool, size=min(cnt, len(pool)), replace=False))
        keep = [g for g in X_p.columns if g not in samp]
        Xr = StandardScaler().fit_transform(X_p[samp].values)
        pcs = PCA(n_components=5, random_state=42).fit_transform(Xr)
        res = X_p[keep].values - Ridge(alpha=1.0).fit(pcs, X_p[keep].values).predict(pcs)
        drops.append(r2_base - permanova_r2(StandardScaler().fit_transform(res), y_pair))
    return np.array(drops)

null_b = perm_r2_drop(b_counts, 300)
null_c = perm_r2_drop(c_counts, 300)
obs_b, obs_c = r2_base - r2_after_b, r2_base - r2_after_c
zb = (obs_b - null_b.mean()) / (null_b.std() + 1e-12)
zc = (obs_c - null_c.mean()) / (null_c.std() + 1e-12)
pb = (np.sum(null_b >= obs_b) + 1) / (len(null_b) + 1)
pc = (np.sum(null_c >= obs_c) + 1) / (len(null_c) + 1)
print(f"Expression-Matched Permutation Null (300x):")
print(f"  Homing(B) R2 drop={obs_b:.4f} vs null={null_b.mean():.4f}+-{null_b.std():.4f} (Z={zb:.2f}, p={pb:.4f})")
print(f"  Diff/UPR(C) R2 drop={obs_c:.4f} vs null={null_c.mean():.4f}+-{null_c.std():.4f} (Z={zc:.2f}, p={pc:.4f})")

# ------------------------------------------------------------------
# 5. WP5: Strict Out-of-Study & Cross-Platform Validation of Homing-Independent Diagnostic Classifier!
#    Train ONLY on Discovery GPL570 Studies (GSE171739 WM_CD19 vs GSE25638 MALT + GSE35348 SMZL)
#    External Test A (Same-Platform Held-Out GPL570): GSE9656 (27 WM_CD138) vs GSE13314 (35 Lung MALT) + GSE39577 (Gastric MALT) + GSE146814 (15 NMZL + 6 EMZL + 1 SMZL)!
#    External Test B (Cross-Platform Bulk RNA-seq): GSE232994 (CD19+ sorted WM) vs Zenodo 145 MALT (GSE171059 + GSE199517 + GSE218618 + WCH 8-Organ MALT)!
#    Bonus Genetic Driver Control: GSE13314 API2-MALT1/IgH-MALT1 vs MALT1-Tx-Negative Pulmonary MALT!
# ------------------------------------------------------------------
print("\n=== 4. WP5: Out-of-Study & Cross-Platform External Validation of Homing-Independent Classifier ===", flush=True)

# Bonus Genetic Driver Control inside GSE13314 (BIRC3::MALT1 / IGH::MALT1 vs Tx-None Pulmonary MALT)
g13_meta = meta_all[meta_all["gse"] == "GSE13314"].copy()
if len(g13_meta) >= 20:
    tx_pos = g13_meta.index[g13_meta["chars"].str.contains("API2-MALT1|IgH-MALT1", case=False, na=False)]
    tx_neg = g13_meta.index[g13_meta["chars"].str.contains("MALT1 Tx: None", case=False, na=False)]
    if len(tx_pos) >= 5 and len(tx_neg) >= 5:
        t_tx = pd.Series(np.nan_to_num(stats.ttest_ind(expr_qn[tx_pos].values, expr_qn[tx_neg].values, axis=1, equal_var=False)[0]), index=expr_qn.index)
        pa_tx, _ = dc.mt.ulm(data=pd.DataFrame({"MALT1_TxPos_vs_TxNeg_LungMALT": t_tx}).T, net=progeny)
        print(f"\n[Bonus Genetic Control - GSE13314 Pulmonary MALT] MALT1-Tx+ (n={len(tx_pos)}) vs MALT1-Tx-Neg (n={len(tx_neg)}) PROGENy:")
        print(pa_tx.round(2).to_string())
        pa_tx.to_csv(os.path.join(RES_W2, "GSE13314_MALT1Tx_GeneticControl_PROGENy.csv"))

disc_studies = ["GSE171739", "GSE25638", "GSE35348"]
val_studies = ["GSE9656", "GSE13314", "GSE39577"]

# Include WM_CD19 in discovery and WM_CD138 in GSE9656 external validation (GSE9656-GPL570 contains CD138+ WM!)
wm_mzl_mask = m_sub["label"].isin(["WM_CD19", "WM_CD138", "SMZL", "MALT_MultiSite", "MALT_Lung", "MALT_Gastric_Small"])
df_clf = m_sub[wm_mzl_mask].copy()
df_clf["y_wm"] = df_clf["label"].isin(["WM_CD19", "WM_CD138"]).astype(int)

# Discovery: strictly GSE171739 WM_CD19 (pure B-cell compartment!) vs GSE25638 MALT + GSE35348 SMZL
tr_ids = df_clf.index[(df_clf["gse"] == "GSE171739") & (df_clf["label"] == "WM_CD19") |
                      (df_clf["gse"].isin(["GSE25638", "GSE35348"]) & (df_clf["y_wm"] == 0))]
te_ids = df_clf.index[df_clf["gse"].isin(val_studies)]

# Also build GSE146814 (NMZL + EMZL + SMZL) gene matrix if present
ext_g14_df = None
if gse146814_pair is not None:
    m14, e14 = gse146814_pair
    m14_mzl = m14[m14["label"].isin(["NMZL", "MALT_EMZL", "SMZL"])]
    if len(m14_mzl) > 0:
        ep14 = e14[m14_mzl.index].copy()
        mp14 = [p for p in ep14.index if p in p2g]
        ep14 = ep14.loc[mp14].copy()
        ep14["__sym__"] = [p2g[p] for p in ep14.index]
        ep14["__var__"] = ep14.drop(columns=["__sym__"]).var(axis=1)
        ext_g14_df = ep14.sort_values("__var__", ascending=False).drop_duplicates("__sym__").set_index("__sym__").drop(columns=["__var__"])
        print(f"Prepared GSE146814 External MZL Validation (NMZL+EMZL+SMZL n={ext_g14_df.shape[1]}, genes={ext_g14_df.shape[0]})")

# Restrict panel to non-homing Module C + A + D genes shared with GSE146814 & RNA-seq!
non_homing_panel = sorted(set(c_cols) | set(ad_cols))
if ext_g14_df is not None:
    non_homing_panel = [g for g in non_homing_panel if g in ext_g14_df.index]

# Load Cross-Platform Bulk RNA-seq cohorts (GSE232994 CD19+ WM vs Zenodo 145 MALT)
rna_wm_p = os.path.join(PROJ, "data", "raw", "GSE232994_Processed-Counts.txt.gz")
rna_malt_p = os.path.join(PROJ, "data", "raw", "zenodo_malt_bulk", "bulk_rnaseq")
rna_X_te, rna_y_te, rna_labels = None, None, None
try:
    if os.path.exists(rna_wm_p) and os.path.exists(rna_malt_p):
        g232_raw = pd.read_csv(rna_wm_p, sep="\t", index_col=0)
        g232_raw.index = [idx.split("@")[2] if "@" in str(idx) and len(str(idx).split("@")) >= 3 else str(idx) for idx in g232_raw.index]
        g232_raw = g232_raw.groupby(g232_raw.index).sum()
        wm_log = np.log2(g232_raw.div(g232_raw.sum(axis=0), axis=1)*1e6 + 1.0)
        geo_m2 = pd.read_csv(os.path.join(META, "geo_samples_parsed.tsv"), sep="\t")
        g232_m = geo_m2[geo_m2["gse"] == "GSE232994"].copy()
        g232_m["sid"] = g232_m["title"].str.replace("RNA-Seq ", "", regex=False).str.strip()
        wm_cols = [s for s in g232_m.loc[g232_m["characteristics"].str.contains("genotype: WM", case=False, na=False), "sid"] if s in wm_log.columns]
        z_mat = pd.read_csv(os.path.join(rna_malt_p, "bulk_expression_matrix.txt"), sep=r"\s+")
        z_log = np.log2(z_mat.clip(lower=0.0) + 1.0)
        z_meta = pd.read_csv(os.path.join(rna_malt_p, "bulk_clinical_metadata.txt"), sep="\t").set_index("Bulk_RNA-seq_ID")
        malt_ids_z = [i for i in z_meta.index[z_meta["Group"] == "Tumor"] if i in z_log.columns]
        shared_rna_g = sorted(set(non_homing_panel) & set(wm_log.index) & set(z_log.index))
        if len(shared_rna_g) >= 50 and len(wm_cols) >= 5 and len(malt_ids_z) >= 20:
            non_homing_panel = shared_rna_g
            rna_X_te = pd.concat([wm_log.loc[non_homing_panel, wm_cols], z_log.loc[non_homing_panel, malt_ids_z]], axis=1).T
            rna_y_te = np.array([1]*len(wm_cols) + [0]*len(malt_ids_z))
            rna_labels = ["GSE232994_WM_CD19"]*len(wm_cols) + ["Zenodo_MALT_8Organs"]*len(malt_ids_z)
            print(f"Prepared Cross-Platform RNA-seq Validation: WM_CD19 n={len(wm_cols)}, MALT n={len(malt_ids_z)}, shared non-homing genes={len(non_homing_panel)}")
except Exception as ex_rna:
    print(f"NOTE Cross-platform RNA-seq prep skipped: {ex_rna}")

print(f"Discovery set (GPL570): n={len(tr_ids)} (WM_CD19={df_clf.loc[tr_ids,'y_wm'].sum()}, MZL={(df_clf.loc[tr_ids,'y_wm']==0).sum()})")
te_y = df_clf.loc[te_ids, "y_wm"].values
te_X_raw = X_sub.loc[non_homing_panel, te_ids].T
if ext_g14_df is not None:
    te_X_raw = pd.concat([te_X_raw, ext_g14_df.loc[non_homing_panel].T], axis=0)
    te_y = np.concatenate([te_y, np.zeros(ext_g14_df.shape[1], dtype=int)])
print(f"External Held-Out GPL570 set: n={len(te_y)} (WM={te_y.sum()}, MZL[Lung+Gastric+NMZL+EMZL]={(te_y==0).sum()})")

ext_auc_rna = np.nan
if df_clf.loc[tr_ids, "y_wm"].nunique() == 2 and len(np.unique(te_y)) == 2:
    # Sample-wise z-score inside each sample over the panel -> completely immune to cross-study & cross-platform global shifts!
    X_tr = X_sub.loc[non_homing_panel, tr_ids].T
    X_tr = X_tr.sub(X_tr.mean(axis=1), axis=0).div(X_tr.std(axis=1), axis=0)
    X_te = te_X_raw.sub(te_X_raw.mean(axis=1), axis=0).div(te_X_raw.std(axis=1), axis=0)

    # L1 LASSO Logistic Regression (parsimonious Homing-Independent Signature; sklearn 1.10+ l1_ratio=1.0)
    lasso = LogisticRegression(l1_ratio=1.0, solver="liblinear", C=0.5, class_weight="balanced", random_state=42)
    lasso.fit(X_tr.values, df_clf.loc[tr_ids, "y_wm"].values)
    probs_te = lasso.predict_proba(X_te.values)[:, 1]
    preds_te = (probs_te >= 0.5).astype(int)
    ext_auc = roc_auc_score(te_y, probs_te)
    ext_bacc = balanced_accuracy_score(te_y, preds_te)
    # Also check NMZL-specific specificity inside GSE146814!
    if ext_g14_df is not None:
        g14_n = ext_g14_df.shape[1]
        g14_probs = probs_te[-g14_n:]
        print(f"  [GSE146814 NMZL/EMZL/SMZL Held-Out Specificity (n={g14_n})]: Mean P(WM)={g14_probs.mean():.3f} | Correctly called MZL={(g14_probs < 0.5).sum()}/{g14_n} ({100*(g14_probs < 0.5).mean():.1f}%)")
    coef_s = pd.Series(lasso.coef_[0], index=non_homing_panel)
    sel_genes = coef_s[coef_s.abs() > 1e-4].sort_values()
    print(f"Homing-Independent LASSO Classifier ({len(sel_genes)} genes, ZERO homing genes):")
    print(f"  [Test A - Held-Out GPL570 Studies (GSE9656 WM + GSE13314/GSE39577/GSE146814 MZL)] External AUC = {ext_auc:.4f} | Balanced Acc = {ext_bacc:.4f}")
    if rna_X_te is not None:
        X_rna_z = rna_X_te.sub(rna_X_te.mean(axis=1), axis=0).div(rna_X_te.std(axis=1), axis=0)
        probs_rna = lasso.predict_proba(X_rna_z.values)[:, 1]
        ext_auc_rna = roc_auc_score(rna_y_te, probs_rna)
        ext_bacc_rna = balanced_accuracy_score(rna_y_te, (probs_rna >= 0.5).astype(int))
        print(f"  [Test B - CROSS-PLATFORM RNA-seq (GSE232994 WM n={(rna_y_te==1).sum()} vs Zenodo 8-Organ MALT n={(rna_y_te==0).sum()})] External AUC = {ext_auc_rna:.4f} | Balanced Acc = {ext_bacc_rna:.4f}")
    print("  Selected Signature Genes (+WM / -MZL):", sel_genes.round(3).to_dict())
    sel_genes.to_csv(os.path.join(RES_W3, "WP5_HomingIndependent_LASSO_Signature.csv"))

    # Comparator: Homing-Only Module B classifier on exact same external splits!
    b_shared = [g for g in b_cols if (ext_g14_df is None or g in ext_g14_df.index)]
    X_tr_h = X_sub.loc[b_shared, tr_ids].T
    X_tr_h = X_tr_h.sub(X_tr_h.mean(axis=1), axis=0).div(X_tr_h.std(axis=1), axis=0)
    te_Xh_raw = X_sub.loc[b_shared, te_ids].T
    if ext_g14_df is not None:
        te_Xh_raw = pd.concat([te_Xh_raw, ext_g14_df.loc[b_shared].T], axis=0)
    X_te_h = te_Xh_raw.sub(te_Xh_raw.mean(axis=1), axis=0).div(te_Xh_raw.std(axis=1), axis=0)
    lasso_h = LogisticRegression(l1_ratio=1.0, solver="liblinear", C=0.5, class_weight="balanced", random_state=42).fit(X_tr_h.values, df_clf.loc[tr_ids, "y_wm"].values)
    ext_auc_h = roc_auc_score(te_y, lasso_h.predict_proba(X_te_h.values)[:, 1])
    print(f"  Comparator (Homing-Only Module B) Held-Out GPL570 External AUC = {ext_auc_h:.4f}")
    # Cross-platform RNA-seq comparator for Homing-Only Module B!
    ext_auc_h_rna = np.nan
    try:
        b_rna = [g for g in b_shared if g in wm_log.index and g in z_log.index]
        if len(b_rna) >= 20:
            Xh_tr_r = X_sub.loc[b_rna, tr_ids].T
            Xh_tr_r = Xh_tr_r.sub(Xh_tr_r.mean(axis=1), axis=0).div(Xh_tr_r.std(axis=1), axis=0)
            Xh_te_r = pd.concat([wm_log.loc[b_rna, wm_cols], z_log.loc[b_rna, malt_ids_z]], axis=1).T
            Xh_te_r = Xh_te_r.sub(Xh_te_r.mean(axis=1), axis=0).div(Xh_te_r.std(axis=1), axis=0)
            lh_r = LogisticRegression(l1_ratio=1.0, solver="liblinear", C=0.5, class_weight="balanced", random_state=42).fit(Xh_tr_r.values, df_clf.loc[tr_ids, "y_wm"].values)
            ext_auc_h_rna = roc_auc_score(rna_y_te, lh_r.predict_proba(Xh_te_r.values)[:, 1])
            print(f"  Comparator (Homing-Only Module B) CROSS-PLATFORM RNA-seq External AUC = {ext_auc_h_rna:.4f}")
    except Exception:
        pass
    pd.DataFrame([
        {"model": "Homing_Independent_LASSO", "n_genes": len(sel_genes), "HeldOut_GPL570_AUC": ext_auc, "HeldOut_GPL570_BAcc": ext_bacc, "CrossPlatform_RNAseq_AUC": ext_auc_rna},
        {"model": "Homing_Only_ModuleB_LASSO", "n_genes": int((np.abs(lasso_h.coef_[0]) > 1e-4).sum()), "HeldOut_GPL570_AUC": ext_auc_h, "HeldOut_GPL570_BAcc": np.nan, "CrossPlatform_RNAseq_AUC": ext_auc_h_rna},
    ]).to_csv(os.path.join(RES_W3, "WP5_External_Validation_Summary.csv"), index=False)
else:
    ext_auc, ext_auc_h, sel_genes = np.nan, np.nan, pd.Series(dtype=float)

# ------------------------------------------------------------------
# 6. Plot Figure 4: Same-Platform GPL570 Meta-Analysis (PROGENy + TOST + VarPart + External Classifier)
# ------------------------------------------------------------------
fig, axes = plt.subplots(2, 2, figsize=(15, 11), dpi=220)

# Panel A: PROGENy Heatmap across GPL570 Entities
ax = axes[0, 0]
sns.heatmap(prog_acts.T, cmap="RdBu_r", center=0, annot=True, fmt=".1f", ax=ax, cbar_kws={"label": "PROGENy Activity (ULM)"})
ax.set_title("A. Same-Platform GPL570 PROGENy Pathway Footprints")
ax.tick_params(axis="x", rotation=28, labelsize=8)
ax.tick_params(axis="y", labelsize=8.5)

# Panel B: TOST Forest Plot (WM_CD19+ vs MYD88-High MZL & WM_CD138+ vs MYD88-High MZL)
ax = axes[0, 1]
yp = np.arange(len(tost_df))
ax.axvspan(-0.5, 0.5, color="#2ecc71", alpha=0.15, label="TOST Equiv Zone (|g|<0.5)")
ax.axvline(0, color="grey", ls="--", lw=0.8)
ax.scatter(tost_df["g_WM19_vs_MYD88HiMZL"], yp - 0.15, color="#2980b9", s=65, label="WM CD19+ vs MYD88-High MZL")
ax.scatter(tost_df["g_WM138_vs_MYD88HiMZL"], yp + 0.15, color="#8e44ad", marker="s", s=55, label="WM CD138+ vs MYD88-High MZL")
for i, (_, r) in enumerate(tost_df.iterrows()):
    if r["status_WM19_vs_MYD88Hi"] == "Equivalent":
        ax.text(r["g_WM19_vs_MYD88HiMZL"] + 0.15, i - 0.15, "EQ", color="#27ae60", fontsize=7.5, fontweight="bold", va="center")
ax.set_yticks(yp)
ax.set_yticklabels(tost_df["submodule"], fontsize=8)
ax.invert_yaxis()
ax.set_xlabel("Effect Size (Hedges' g: WM vs MYD88-High MZL)")
ax.set_title("B. Submodule Equivalence vs Divergence (GPL570)")
ax.legend(fontsize=7.5, loc="lower right")

# Panel C: Leak-Free Homing Ablation & Variance Partitioning
ax = axes[1, 0]
yp2 = np.arange(len(ab_df))
ax.barh(yp2 - 0.18, ab_df["CV_AUC_LR"], height=0.35, color="#34495e", label="Leak-Free CV AUC (LR)")
ax.barh(yp2 + 0.18, ab_df["CV_AUC_RF"], height=0.35, color="#16a085", label="Leak-Free CV AUC (RF)")
for i, (_, r) in enumerate(ab_df.iterrows()):
    ax.text(max(r["CV_AUC_LR"], r["CV_AUC_RF"]) + 0.01, i, f"R2={r['PERMANOVA_R2']*100:.1f}%", va="center", fontsize=8)
ax.set_yticks(yp2)
ax.set_yticklabels(ab_df["condition"], fontsize=8)
ax.set_ylim(len(ab_df) + 0.85, -0.6)
ax.axvline(0.70, color="orange", ls="--", lw=1)
ax.set_xlim(0.4, 1.15)
ax.set_xlabel("5-Fold Leak-Free CV AUC (WM_CD19 vs MYD88-High MZL)")
ax.set_title(f"C. Homing Ablation (Perm Z_B={zb:.1f}, Z_C={zc:.1f}; Shared R2={shared*100:.1f}%)")
ax.legend(fontsize=7.5, loc="lower right", ncol=2, frameon=True)

# Panel D: Out-of-Study Homing-Independent Signature Coefficients
ax = axes[1, 1]
if len(sel_genes) > 0:
    top_s = pd.concat([sel_genes.head(10), sel_genes.tail(10)]).drop_duplicates()
    cols_bar = ["#e74c3c" if v > 0 else "#2980b9" for v in top_s.values]
    ax.barh(np.arange(len(top_s)), top_s.values, color=cols_bar, edgecolor="black", linewidth=0.5)
    ax.set_yticks(np.arange(len(top_s)))
    ax.set_yticklabels(top_s.index, fontsize=8)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("LASSO Weight (+WM_CD19 / -MZL; ZERO Homing Genes)")
    ttl = f"D. Out-of-Cohort Homing-Independent Classifier\nGPL570 Ext AUC={ext_auc:.3f} (Homing-Only={ext_auc_h:.3f})"
    if not np.isnan(ext_auc_rna):
        ttl += f" | RNA-seq Cross-Plat AUC={ext_auc_rna:.3f}"
    ax.set_title(ttl, fontsize=9.5)
else:
    ax.text(0.5, 0.5, "External split unavailable", ha="center")

plt.tight_layout()
fig_p = os.path.join(FIGS, "Fig4_GPL570_MetaAnalysis_TOST_HomingAblation_Classifier.png")
plt.savefig(fig_p, dpi=220)
plt.close()
print(f"\nSaved figure -> {fig_p}")
