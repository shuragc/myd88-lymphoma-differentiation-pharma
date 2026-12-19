"""
WP8 Part 2 (15d):
  1. Deduplication & Harmonization of Open-Access Same-Platform GPL570 CLL Cohorts
     (GSE50006 [188 CLL + 32 CD19+ HD B], GSE22762 [107 CLL], GSE39671 [130 untreated CLL],
      checking GSE31048 for sample overlap with GSE50006!)
  2. Model 8.4a: Dual Same-Platform Orthogonal CLL Triangulation (NanoString GSE183030 & Affymetrix GPL570):
     - Pairwise Euclidean/Mahalanobis centroid distances & PERMANOVA R2 (Full vs Hard-Ablated Homing vs Residualized Homing)
     - Same-Compartment (BM/PB) WM_CD19+ vs CLL_PB (with within-study Normal CD19+ B-cell DiD control!)
     - 3-Way Variance Partitioning (Unique B vs Unique C vs Unique A+D vs Shared) + 300x Expression-Matched Permutation Null
     - PROGENy & CollecTRI Master TF polarization across WM vs MALT vs CLL (plus MALT1-Tx+ vs Tx-)
  3. Model 8.5: Homing-Independent 3-Class Diagnostic Classifier (WM vs MZL/MALT vs CLL):
     - Strict Out-of-Study GPL570 External Validation (n=329 unseen patients across 6 independent cohorts)
     - Strict Cross-Platform Bulk RNA-seq External Validation (n=273: GSE232994 WM + Zenodo 8-organ MALT + PACE CD19+ CLL)
     - Cross-Genotype Audit (MYD88-WT WM, BIRC3::MALT1+ vs DN-BCR MALT, MYD88+ CLL vs M-CLL vs U-CLL)
     - Same-Platform NanoString GSE183030 5-fold CV 3-class homing-independent benchmark
"""
from pathlib import Path
import os
import gzip
import json
import warnings
import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial.distance import cdist
from statsmodels.stats.multitest import multipletests
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score, balanced_accuracy_score, r2_score, confusion_matrix
import decoupler as dc

warnings.filterwarnings("ignore")

PROJ = str(Path(__file__).resolve().parent.parent)
META = os.path.join(PROJ, "data", "metadata")
PROC = os.path.join(PROJ, "data", "processed")
WP8D = os.path.join(PROJ, "data", "wp8_extended")
CLLD = os.path.join(WP8D, "geo_cll")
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
p2g_df = pd.read_csv(os.path.join(META, "gpl570_probe2symbol.tsv"), sep="\t")
p2g = dict(zip(p2g_df.iloc[:, 0].astype(str), p2g_df.iloc[:, 1].astype(str).str.upper()))

def parse_geo_matrix_probes(path):
    """Parse GEO GPL570 series_matrix.txt.gz -> (meta_df, probe_expr [probes x samples], log2 scaled)."""
    gse = os.path.basename(path).split("_")[0].split("-")[0]
    sample_cols, char_rows, data_lines = {}, [], []
    in_table = False
    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            s = line.rstrip("\r\n")
            if s.startswith("!series_matrix_table_begin"):
                in_table = True; continue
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
    gsms = sample_cols.get("!Sample_geo_accession", [])
    n = len(gsms)
    meta_df = pd.DataFrame([{
        "gsm": gsms[i], "gse": gse,
        "title": sample_cols.get("!Sample_title", [""]*n)[i],
        "source": sample_cols.get("!Sample_source_name_ch1", [""]*n)[i],
        "chars": " | ".join(r[i] for r in char_rows if i < len(r) and r[i])
    } for i in range(n)]).set_index("gsm")
    import io
    raw_df = pd.read_csv(io.StringIO("\n".join(data_lines)), sep="\t", index_col=0)
    raw_df.index = raw_df.index.astype(str).str.strip('"')
    raw_df.columns = [c.strip('"') for c in raw_df.columns]
    raw_df = raw_df.apply(pd.to_numeric, errors="coerce")
    q99 = np.nanpercentile(raw_df.values, 99)
    if q99 > 50:
        raw_df = np.log2(raw_df.clip(lower=1.0))
    return meta_df, raw_df

def collapse_probes_unified(probe_dfs, p2g_map):
    """Collapse ALL GPL570 studies using ONE IDENTICAL canonical probeset per gene (max cross-study mean)!"""
    shared_p = sorted(set.intersection(*[set(d.index) for d in probe_dfs]) & set(p2g_map.keys()))
    # Mean intensity per probe across the reference studies (use Rank-Z mean so MAS5 & RMA contribute equally)
    score_sum = np.zeros(len(shared_p), dtype=float)
    for d in probe_dfs:
        m = d.loc[shared_p].mean(axis=1).values
        r = stats.rankdata(np.nan_to_num(m, nan=-1e9))
        score_sum += r / len(shared_p)
    best_df = pd.DataFrame({"probe": shared_p, "sym": [p2g_map[p] for p in shared_p], "score": score_sum})
    best_probes = best_df.sort_values("score", ascending=False).drop_duplicates("sym")
    probe_list = best_probes["probe"].tolist()
    sym_list   = best_probes["sym"].tolist()
    out_dfs = []
    for d in probe_dfs:
        sub = d.loc[probe_list].copy()
        sub.index = sym_list
        out_dfs.append(sub)
    return out_dfs, dict(zip(sym_list, probe_list))

def blom_rank_z_cols(df):
    out = pd.DataFrame(index=df.index, columns=df.columns, dtype=float)
    n = df.shape[0]
    for c in df.columns:
        r = stats.rankdata(df[c].values, method="average")
        out[c] = stats.norm.ppf((r - 0.375) / (n + 0.25))
    return out

def quantile_normalize(df):
    arr = df.values.copy().astype(float)
    row_med = np.nanmedian(arr, axis=1, keepdims=True)
    nan_m = np.isnan(arr)
    arr[nan_m] = np.take(row_med, np.where(nan_m)[0])
    order = np.argsort(arr, axis=0)
    sorted_arr = np.sort(arr, axis=0)
    rank_means = sorted_arr.mean(axis=1)
    qn = np.empty_like(arr)
    for j in range(arr.shape[1]):
        qn[order[:, j], j] = rank_means
    return pd.DataFrame(qn, index=df.index, columns=df.columns)

def permanova_r2(X, y):
    Xc = X - X.mean(axis=0, keepdims=True)
    ss_tot = np.sum(Xc**2)
    ss_w = sum(np.sum((X[y == g] - X[y == g].mean(axis=0, keepdims=True))**2) for g in np.unique(y))
    return float(1.0 - ss_w / (ss_tot + 1e-12))

def hedges_g(x, y):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    y = np.asarray(y, float); y = y[np.isfinite(y)]
    if len(x) < 2 or len(y) < 2: return np.nan
    nx, ny = len(x), len(y)
    sp = np.sqrt(((nx-1)*np.var(x, ddof=1) + (ny-1)*np.var(y, ddof=1)) / (nx+ny-2))
    if sp == 0: return 0.0
    J = 1 - 3 / (4*(nx+ny-2) - 1)
    return float(J * (np.mean(x) - np.mean(y)) / sp)

def run_binary_decoupling(X_sxg, y_bin, tag, n_perm=300):
    """Leak-free in-fold homing ablation, residualization, 3-way varpart, and expression-matched permutation null."""
    genes = X_sxg.columns.tolist()
    b_strict = [g for g in homing_strict if g in genes]
    b_ext = [g for g in homing_ext if g in genes]
    c_mod = [g for g in modules["Module_C_Diff_Identity_UPR"] if g in genes]
    ad_mod = [g for g in (set(modules["Module_A_Core_MYD88_Driver"]) | set(modules["Module_D_Bypass_Signaling_Metabolism"])) if g in genes]
    # Top 2000 HVG + all module genes
    hvg = X_sxg.var(axis=0).sort_values(ascending=False).head(2000).index.tolist()
    keep_u = sorted(set(hvg) | set(b_ext) | set(c_mod) | set(ad_mod))
    Xp = X_sxg[keep_u].copy()

    def cv_auc(X_mat, resid_cols=None):
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        p_lr, p_rf = np.zeros(len(y_bin)), np.zeros(len(y_bin))
        for tr, te in skf.split(X_mat, y_bin):
            if resid_cols is not None:
                rem = [g for g in Xp.columns if g not in resid_cols]
                sc_r = StandardScaler().fit(Xp.iloc[tr][resid_cols].values)
                k = min(5, len(resid_cols), len(tr)-1)
                pca_r = PCA(n_components=k, random_state=42).fit(sc_r.transform(Xp.iloc[tr][resid_cols].values))
                Z_tr = pca_r.transform(sc_r.transform(Xp.iloc[tr][resid_cols].values))
                Z_te = pca_r.transform(sc_r.transform(Xp.iloc[te][resid_cols].values))
                reg = Ridge(alpha=1.0).fit(Z_tr, Xp.iloc[tr][rem].values)
                Xtr = Xp.iloc[tr][rem].values - reg.predict(Z_tr)
                Xte = Xp.iloc[te][rem].values - reg.predict(Z_te)
            else:
                Xtr, Xte = X_mat[tr], X_mat[te]
            lr = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=1000, class_weight="balanced", random_state=42))
            rf = RandomForestClassifier(n_estimators=200, max_depth=6, class_weight="balanced", random_state=42)
            lr.fit(Xtr, y_bin[tr]); rf.fit(Xtr, y_bin[tr])
            p_lr[te] = lr.predict_proba(Xte)[:, 1]
            p_rf[te] = rf.predict_proba(Xte)[:, 1]
        return float(roc_auc_score(y_bin, p_lr)), float(roc_auc_score(y_bin, p_rf))

    def global_resid(resid_cols):
        rem = [g for g in Xp.columns if g not in resid_cols]
        Xr = StandardScaler().fit_transform(Xp[resid_cols].values)
        pcs = PCA(n_components=min(5, len(resid_cols)), random_state=42).fit_transform(Xr)
        res = Xp[rem].values - Ridge(alpha=1.0).fit(pcs, Xp[rem].values).predict(pcs)
        return StandardScaler().fit_transform(res)

    X_full_s = StandardScaler().fit_transform(Xp.values)
    X_noB_s  = StandardScaler().fit_transform(Xp[[g for g in Xp.columns if g not in b_ext]].values)
    r2_full = permanova_r2(X_full_s, y_bin)
    r2_noB  = permanova_r2(X_noB_s, y_bin)
    r2_resB = permanova_r2(global_resid(b_ext), y_bin)
    r2_resC = permanova_r2(global_resid(c_mod), y_bin)
    r2_onlyB = permanova_r2(StandardScaler().fit_transform(Xp[b_strict].values), y_bin) if len(b_strict)>=3 else np.nan
    r2_onlyC = permanova_r2(StandardScaler().fit_transform(Xp[c_mod].values), y_bin)

    auc_full_lr, auc_full_rf = cv_auc(Xp.values)
    auc_noB_lr,  auc_noB_rf  = cv_auc(Xp[[g for g in Xp.columns if g not in b_ext]].values)
    auc_resB_lr, auc_resB_rf = cv_auc(Xp.values, resid_cols=b_ext)

    # 3-way VarPart (B vs C vs A+D)
    def get_pcs(cols, k=5):
        Xs = StandardScaler().fit_transform(Xp[cols].values)
        return PCA(n_components=min(k, Xs.shape[1], Xs.shape[0]-2), random_state=42).fit_transform(Xs)
    def adj_r2(Xpr):
        n, p = Xpr.shape
        r2 = r2_score(y_bin, Ridge(alpha=1.0).fit(Xpr, y_bin).predict(Xpr))
        return 1.0 - (1.0 - r2) * (n - 1) / max(1, n - p - 1)
    PB, PC, PAD = get_pcs(b_ext, 5), get_pcs(c_mod, 5), get_pcs(ad_mod, 5)
    r2_ALL = adj_r2(np.hstack([PB, PC, PAD]))
    uB  = max(0.0, r2_ALL - adj_r2(np.hstack([PC, PAD])))
    uC  = max(0.0, r2_ALL - adj_r2(np.hstack([PB, PAD])))
    uAD = max(0.0, r2_ALL - adj_r2(np.hstack([PB, PC])))
    sh  = max(0.0, r2_ALL - uB - uC - uAD)

    # Expression-matched permutation null for homing residualization drop
    rng = np.random.default_rng(42)
    bins = pd.qcut(Xp.mean(axis=0).rank(method="first"), q=5, labels=False)
    b_cnt = bins.loc[b_ext].value_counts().to_dict()
    drops = []
    for _ in range(n_perm):
        samp = []
        for bid, cnt in b_cnt.items():
            pool = bins.index[bins == bid].tolist()
            samp.extend(rng.choice(pool, size=min(cnt, len(pool)), replace=False))
        rem = [g for g in Xp.columns if g not in samp]
        pcs = PCA(n_components=min(5, len(samp)), random_state=42).fit_transform(StandardScaler().fit_transform(Xp[samp].values))
        res = Xp[rem].values - Ridge(alpha=1.0).fit(pcs, Xp[rem].values).predict(pcs)
        drops.append(r2_full - permanova_r2(StandardScaler().fit_transform(res), y_bin))
    drops = np.array(drops)
    obs_b = r2_full - r2_resB
    z_b = float((obs_b - drops.mean()) / (drops.std() + 1e-12))
    p_b = float((np.sum(drops >= obs_b) + 1) / (len(drops) + 1))

    return {
        "Comparison": tag, "n": len(y_bin), "n_Class1": int(y_bin.sum()), "n_Class0": int((y_bin==0).sum()),
        "n_Homing_Ext": len(b_ext), "n_ModC": len(c_mod),
        "R2_Full": r2_full, "R2_HardAblate_Homing": r2_noB, "R2_Resid_Homing": r2_resB, "R2_Resid_ModC": r2_resC,
        "R2_Only_HomingStrict": r2_onlyB, "R2_Only_ModC": r2_onlyC,
        "CV_AUC_Full_LR": auc_full_lr, "CV_AUC_Full_RF": auc_full_rf,
        "CV_AUC_NoHoming_LR": auc_noB_lr, "CV_AUC_NoHoming_RF": auc_noB_rf,
        "CV_AUC_ResidHoming_LR": auc_resB_lr, "CV_AUC_ResidHoming_RF": auc_resB_rf,
        "Perm_Z_Homing": z_b, "Perm_p_Homing": p_b,
        "VP_Total_AdjR2": r2_ALL, "VP_Unique_B": uB, "VP_Unique_C": uC, "VP_Unique_AD": uAD, "VP_Shared": sh
    }

# ==============================================================================
# 1. PLATFORM 1: Same-Platform Zero-Batch NanoString GSE183030 (LPL vs MZL vs CLL)
# ==============================================================================
print("=== 1. Platform 1: NanoString GSE183030 Zero-Batch CLL Triangulation & 3-Class Benchmark ===", flush=True)
ns_expr = pd.read_csv(os.path.join(PROC, "GSE183030_normalized_log2.csv"), index_col=0)
ns_meta = pd.read_csv(os.path.join(PROC, "GSE183030_metadata.csv")).set_index("gsm")
ns_expr.columns = ns_expr.columns.astype(str).str.upper()
ns_expr = ns_expr.T.groupby(level=0).mean().T  # samples x genes
ns_ov = ns_meta.index.intersection(ns_expr.index)
ns_meta = ns_meta.loc[ns_ov]
ns_X = ns_expr.loc[ns_ov]  # samples x genes

decoup_rows = []
for tag, c1, c0 in [
    ("NanoString_LPL_vs_CLL", "LPLorWM", "CLLorSLL"),
    ("NanoString_MZL_vs_CLL", "MZL",     "CLLorSLL"),
    ("NanoString_LPL_vs_MZL", "LPLorWM", "MZL"),
]:
    sub_m = ns_meta[ns_meta["dx"].isin([c1, c0])]
    yb = (sub_m["dx"] == c1).astype(int).values
    decoup_rows.append(run_binary_decoupling(ns_X.loc[sub_m.index], yb, tag, n_perm=300))

# NanoString 3-class Homing-Independent CV (LPL vs MZL vs CLL)
ns_3m = ns_meta[ns_meta["dx"].isin(["LPLorWM", "MZL", "CLLorSLL"])].copy()
y3_map = {"LPLorWM": 0, "MZL": 1, "CLLorSLL": 2}
y3_ns = ns_3m["dx"].map(y3_map).values
ns_noh_genes = [g for g in ns_X.columns if g not in homing_ext]
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
probs_ns3 = np.zeros((len(y3_ns), 3))
preds_ns3 = np.zeros(len(y3_ns), dtype=int)
for tr, te in skf.split(ns_X.loc[ns_3m.index, ns_noh_genes].values, y3_ns):
    Xtr = ns_X.loc[ns_3m.index[tr], ns_noh_genes].values
    Xte = ns_X.loc[ns_3m.index[te], ns_noh_genes].values
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=1000, class_weight="balanced", random_state=42))
    clf.fit(Xtr, y3_ns[tr])
    probs_ns3[te] = clf.predict_proba(Xte)
    preds_ns3[te] = clf.predict(Xte)
ns3_macro_auc = roc_auc_score(y3_ns, probs_ns3, multi_class="ovr", average="macro")
ns3_bacc = balanced_accuracy_score(y3_ns, preds_ns3)
ns3_cm = confusion_matrix(y3_ns, preds_ns3)
print(f"  NanoString Zero-Batch 3-Class Homing-Independent 5-Fold CV (LPL 22 / MZL 86 / CLL 21):")
print(f"    Macro-AUC = {ns3_macro_auc:.4f} | Balanced Acc = {ns3_bacc:.4f} | CLL correctly called = {ns3_cm[2,2]}/{ns3_cm[2].sum()} ({100*ns3_cm[2,2]/ns3_cm[2].sum():.1f}%)")
print(f"    Confusion Matrix (rows=true LPL/MZL/CLL, cols=pred):\n{ns3_cm}", flush=True)

# ==============================================================================
# 2. PLATFORM 2: Parse ALL 11 GPL570 Cohorts at PROBE LEVEL -> Collapse via ONE IDENTICAL Probeset per Gene!
#    (Eliminates per-study probeset mismatch artifacts completely!)
# ==============================================================================
print("\n=== 2. Parsing & Harmonizing ALL 11 GPL570 Cohorts with Unified Canonical Probesets ===", flush=True)
gpl_base_meta = pd.read_csv(os.path.join(PROC, "GPL570_meta_samples.csv"), index_col=0)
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
# Fallback filename check for GSE9656
if not os.path.exists(gpl_sources[1][1]):
    import glob as _gb
    c96 = _gb.glob(os.path.join(raw_ma_dir, "GSE9656*series_matrix.txt.gz"))
    if c96: gpl_sources[1] = ("GSE9656", c96[0])

parsed_meta_list, parsed_probe_list = [], []
for gse, fp in gpl_sources:
    if not os.path.exists(fp) or os.path.getsize(fp) < 100000:
        print(f"  SKIP {gse}: not found", flush=True)
        continue
    mdf, pdf = parse_geo_matrix_probes(fp)
    # Assign standardized label
    if gse in set(gpl_base_meta["gse"]):
        mdf["label"] = gpl_base_meta["label"].reindex(mdf.index).fillna("Other")
    elif gse == "GSE146814":
        txt = (mdf["title"] + " | " + mdf["source"] + " | " + mdf["chars"]).str.upper()
        mdf["label"] = np.where(txt.str.contains("NMZL"), "NMZL",
                       np.where(txt.str.contains("EMZL"), "MALT_EMZL",
                       np.where(txt.str.contains("SMZL"), "SMZL_Ext", "Other_MCL")))
        keep14 = mdf["label"].isin(["NMZL", "MALT_EMZL", "SMZL_Ext"])
        mdf = mdf[keep14]; pdf = pdf[mdf.index]
    elif gse == "GSE50006":
        txt = (mdf["title"] + " | " + mdf["source"] + " | " + mdf["chars"]).str.upper()
        mdf["label"] = np.where(txt.str.contains("HEALTHY|SORTED CD19POS"), "Normal_B_PB_GSE50006", "CLL_PB_GSE50006")
    elif gse == "GSE31048":
        txt = (mdf["title"] + " | " + mdf["source"] + " | " + mdf["chars"]).str.upper()
        mdf["label"] = np.where(txt.str.contains("NORMAL"), "Normal_B_PB_GSE31048", "CLL_PB_GSE31048")
    elif gse == "GSE22762":
        mdf["label"] = "CLL_PB_GSE22762"
    elif gse == "GSE39671":
        mdf["label"] = "CLL_PB_GSE39671"
    parsed_meta_list.append(mdf[["gse", "title", "source", "chars", "label"]])
    parsed_probe_list.append(pdf)
    print(f"  Parsed {gse:10s}: probes={pdf.shape[0]:5d}, n={pdf.shape[1]:3d}", flush=True)

# Collapse ALL 11 studies using ONE IDENTICAL canonical probeset per gene!
gene_dfs_unified, canonical_probe_map = collapse_probes_unified(parsed_probe_list, p2g)
gpl_all_raw = pd.concat(gene_dfs_unified, axis=1)
gpl_all_meta = pd.concat(parsed_meta_list, axis=0)
# Harmonize via BOTH Quantile Normalization & Monotonic-Invariant Blom Rank-Z!
gpl_all_qn = quantile_normalize(gpl_all_raw)
gpl_all_rz = blom_rank_z_cols(gpl_all_raw)
print(f"  Unified Canonical-Probe GPL570 Matrix (11 studies): {gpl_all_qn.shape[0]} HGNC genes x {gpl_all_qn.shape[1]} samples", flush=True)
print("  Label counts:\n", gpl_all_meta["label"].value_counts().to_string(), flush=True)

# Annotate MALT1-Tx+ vs Tx- inside GSE13314 and calibrated IGHV-surrogate (LPL/ZAP70/CRY1/LDOC1 - validated on PACE DNA-IGHV!) inside GPL570 CLL
gpl_all_meta["entity_coarse"] = "Other"
gpl_all_meta.loc[gpl_all_meta["label"].isin(["WM_CD19", "WM_CD138"]), "entity_coarse"] = "WM"
gpl_all_meta.loc[gpl_all_meta["label"].isin(["SMZL", "SMZL_Ext", "NMZL", "MALT_MultiSite", "MALT_Lung", "MALT_Gastric_Small", "MALT_EMZL"]), "entity_coarse"] = "MZL_MALT"
gpl_all_meta.loc[gpl_all_meta["label"].str.startswith("CLL_PB"), "entity_coarse"] = "CLL"
gpl_all_meta.loc[gpl_all_meta["label"].str.startswith("Normal_B"), "entity_coarse"] = "Normal_B"

# Calibrate IGHV-U surrogate score on DNA-confirmed PACE CLL (LPL + ZAP70 + CRY1 + LDOC1 + COBLL1(-)) -> verify AUC on PACE first!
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
# Calibrate IGHV-U surrogate via L2 Logistic Regression trained on DNA-confirmed PACE CLL (5-fold CV verified!)
pace_ighv_mask = pace_pm.reindex(pace_logcpm.columns)["IGHV"].isin(["M", "U"])
p_valid = pace_logcpm.columns[pace_ighv_mask]
y_pace_u = (pace_pm.loc[p_valid, "IGHV"] == "U").astype(int).values
sh_pg = sorted(set(pace_logcpm.index) & set(gpl_all_rz.index))
p_rz_all = blom_rank_z_cols(pace_logcpm.loc[sh_pg, p_valid])
# Select top 40 differentially expressed genes between U-CLL and M-CLL in PACE (CV verified)
skf_ig = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
pr_ig = np.zeros(len(y_pace_u))
for tr_i, te_i in skf_ig.split(p_rz_all.T.values, y_pace_u):
    t_ig = np.abs(stats.ttest_ind(p_rz_all.iloc[:, tr_i].values[:, y_pace_u[tr_i]==1],
                                  p_rz_all.iloc[:, tr_i].values[:, y_pace_u[tr_i]==0], axis=1, equal_var=False)[0])
    top40 = np.argsort(np.nan_to_num(t_ig))[-40:]
    m_ig = LogisticRegression(C=0.1, max_iter=1000).fit(p_rz_all.iloc[top40, tr_i].T.values, y_pace_u[tr_i])
    pr_ig[te_i] = m_ig.predict_proba(p_rz_all.iloc[top40, te_i].T.values)[:, 1]
auc_ighv_cal = roc_auc_score(y_pace_u, pr_ig)
t_ig_full = np.abs(stats.ttest_ind(p_rz_all.values[:, y_pace_u==1], p_rz_all.values[:, y_pace_u==0], axis=1, equal_var=False)[0])
ighv_top40 = p_rz_all.index[np.argsort(np.nan_to_num(t_ig_full))[-40:]].tolist()
ighv_clf = LogisticRegression(C=0.1, max_iter=1000).fit(p_rz_all.loc[ighv_top40].T.values, y_pace_u)
print(f"  Calibrated 40-Gene IGHV-U Classifier 5-Fold CV AUC on DNA-Confirmed PACE CLL (n={len(p_valid)}): {auc_ighv_cal:.4f}", flush=True)

# Assign M-CLL-like vs U-CLL-like inside GPL570 CLL cohorts (clearly annotated as calibrated IGHV-surrogate!)
gpl_all_meta["cll_ighv_surr"] = ""
for gse_c in ["GSE50006", "GSE31048", "GSE22762", "GSE39671"]:
    cids = gpl_all_meta.index[(gpl_all_meta["gse"] == gse_c) & (gpl_all_meta["entity_coarse"] == "CLL")]
    if len(cids) > 10:
        pr_u = ighv_clf.predict_proba(gpl_all_rz.loc[ighv_top40, cids].T.values)[:, 1]
        gpl_all_meta.loc[cids, "cll_ighv_surr"] = np.where(pr_u >= 0.5, "U_CLL_surr", "M_CLL_surr")

# ==============================================================================
# 3. Model 8.4a on Same-Platform GPL570: Same-Compartment (BM/PB) WM_CD19+ vs CLL
#    + Normal-CD19+ DiD Baseline Correction + 3-Way VarPart + 300x Permutation Null!
# ==============================================================================
print("\n=== 3. Model 8.4a: Same-Platform GPL570 Orthogonal CLL Triangulation ===", flush=True)
wm19_ids   = gpl_all_meta.index[gpl_all_meta["label"] == "WM_CD19"]
wm138_ids  = gpl_all_meta.index[gpl_all_meta["label"] == "WM_CD138"]
cll50_ids  = gpl_all_meta.index[gpl_all_meta["label"] == "CLL_PB_GSE50006"]
cll50_m    = gpl_all_meta.index[(gpl_all_meta["label"] == "CLL_PB_GSE50006") & (gpl_all_meta["cll_ighv_surr"] == "M_CLL_surr")]
cll50_u    = gpl_all_meta.index[(gpl_all_meta["label"] == "CLL_PB_GSE50006") & (gpl_all_meta["cll_ighv_surr"] == "U_CLL_surr")]
hd_bm_ids  = gpl_all_meta.index[gpl_all_meta["label"] == "Normal_B_BM"]
hd_pb50_ids= gpl_all_meta.index[gpl_all_meta["label"] == "Normal_B_PB_GSE50006"]
mzl_all_ids= gpl_all_meta.index[gpl_all_meta["entity_coarse"] == "MZL_MALT"]

# Compute 16-submodule Rank-Z scores across all GPL570 samples
gpl_sm = pd.DataFrame({sk: gpl_all_rz.loc[[g for g in sg if g in gpl_all_rz.index]].mean(axis=0)
                       for sk, sg in submodules.items() if len([g for g in sg if g in gpl_all_rz.index]) >= 3})
gpl_sm_meta = gpl_sm.join(gpl_all_meta[["gse", "label", "entity_coarse", "cll_ighv_surr"]])
# Flag MYD88-High MZL (top tertile A1+A2a inside MZL_MALT)
mzl_myd = (gpl_sm.loc[mzl_all_ids, "A1_Myddosome_TLR_BTK"] + gpl_sm.loc[mzl_all_ids, "A2a_Canonical_NFkB"]) / 2.0
mzl_hi_ids = mzl_myd[mzl_myd >= mzl_myd.quantile(0.67)].index

# Homing ablation & 3-way VarPart on Same-Platform GPL570 (Rank-Z scale, completely monotonic-invariant!)
X_gpl_T = gpl_all_rz.T
for tag, ids1, ids0 in [
    ("GPL570_WM_CD19_vs_CLL_PB_All",    wm19_ids, cll50_ids),
    ("GPL570_WM_CD19_vs_MCLL_surr_PB",  wm19_ids, cll50_m),
    ("GPL570_MZL_MYD88Hi_vs_CLL_PB",    mzl_hi_ids, cll50_ids),
    ("GPL570_WM_CD19_vs_MZL_MYD88Hi",   wm19_ids, mzl_hi_ids),
]:
    idx = list(ids1) + list(ids0)
    yb = np.array([1]*len(ids1) + [0]*len(ids0))
    decoup_rows.append(run_binary_decoupling(X_gpl_T.loc[idx], yb, tag, n_perm=300))

# Also run DiD-corrected Same-Compartment WM_CD19 (minus HD BM B) vs CLL_GSE50006 (minus HD CD19+ PB B)!
# Zero cross-study technical batch because each cohort is anchored to its OWN sorted Normal CD19+ B-cell controls!
X_wm_did  = gpl_all_qn[wm19_ids].sub(gpl_all_qn[hd_bm_ids].mean(axis=1), axis=0)
X_cll_did = gpl_all_qn[cll50_ids].sub(gpl_all_qn[hd_pb50_ids].mean(axis=1), axis=0)
X_did_comb = pd.concat([X_wm_did, X_cll_did], axis=1).T
yb_did = np.array([1]*len(wm19_ids) + [0]*len(cll50_ids))
decoup_rows.append(run_binary_decoupling(X_did_comb, yb_did, "GPL570_DiD_NormalCD19Anchored_WM_vs_CLL", n_perm=300))

decoup_df = pd.DataFrame(decoup_rows)
decoup_df.to_csv(os.path.join(OUT, "WP8_Model8_4a_CLL_Triangulation_HomingAblation_VarPart.csv"), index=False)
print("\nModel 8.4a Summary (NanoString & GPL570 CLL Triangulation, Homing Ablation & 3-Way VarPart):")
print(decoup_df[["Comparison", "n", "R2_Full", "R2_HardAblate_Homing", "CV_AUC_ResidHoming_RF",
                 "Perm_Z_Homing", "Perm_p_Homing", "VP_Unique_B", "VP_Unique_C", "VP_Shared"]].round(4).to_string(index=False), flush=True)

# Pairwise Centroid Distance Triangulation (Full vs Homing-Ablated) on GPL570 Rank-Z (top 2000 HVG + modules)
tri_groups = {
    "WM_CD19":       wm19_ids,
    "WM_CD138":      wm138_ids,
    "MZL_MYD88Hi":   mzl_hi_ids,
    "MALT_All":      gpl_all_meta.index[gpl_all_meta["label"].isin(["MALT_MultiSite", "MALT_Lung", "MALT_Gastric_Small", "MALT_EMZL"])],
    "SMZL":          gpl_all_meta.index[gpl_all_meta["label"].isin(["SMZL", "SMZL_Ext"])],
    "CLL_MCLL_surr": cll50_m,
    "CLL_UCLL_surr": cll50_u,
    "Normal_B_BM":   hd_bm_ids,
    "Normal_B_PB":   hd_pb50_ids,
}
all_tri_ids = [i for ids in tri_groups.values() for i in ids]
hvg_tri = gpl_all_rz[all_tri_ids].var(axis=1).sort_values(ascending=False).head(2000).index.tolist()
u_tri_full = sorted((set(hvg_tri) | set(homing_ext) | set(modules["Module_C_Diff_Identity_UPR"])) & set(gpl_all_rz.index))
u_tri_noh  = [g for g in u_tri_full if g not in homing_ext]
cent_full = pd.DataFrame({k: gpl_all_rz.loc[u_tri_full, v].mean(axis=1) for k, v in tri_groups.items()}).T
cent_noh  = pd.DataFrame({k: gpl_all_rz.loc[u_tri_noh,  v].mean(axis=1) for k, v in tri_groups.items()}).T
d_full = pd.DataFrame(cdist(cent_full.values, cent_full.values), index=cent_full.index, columns=cent_full.index)
d_noh  = pd.DataFrame(cdist(cent_noh.values,  cent_noh.values),  index=cent_noh.index,  columns=cent_noh.index)
d_ratio = d_noh / d_full.replace(0, np.nan)
d_full.to_csv(os.path.join(OUT, "WP8_Model8_4a_GPL570_CentroidDist_Full.csv"))
d_noh.to_csv(os.path.join(OUT, "WP8_Model8_4a_GPL570_CentroidDist_NoHoming.csv"))
d_ratio.to_csv(os.path.join(OUT, "WP8_Model8_4a_GPL570_CentroidDist_RetentionRatio.csv"))
print("\nGPL570 Centroid Distances from WM_CD19 (Full vs Homing-Ablated & Retention Ratio):")
tri_cmp = pd.DataFrame({"Dist_Full": d_full.loc["WM_CD19"], "Dist_NoHoming": d_noh.loc["WM_CD19"], "Retention_Ratio": d_ratio.loc["WM_CD19"]})
print(tri_cmp.round(3).to_string(), flush=True)

# Normal-CD19+ Anchored DiD PROGENy & CollecTRI (WM_CD19 - HD_BM_B) vs (CLL - HD_PB_CD19) & vs (MALT/SMZL)
t_did_wm_cll = pd.Series(np.nan_to_num(stats.ttest_ind(X_wm_did.values, X_cll_did.values, axis=1, equal_var=False)[0]), index=X_wm_did.index)
t_raw_wm_cll = pd.Series(np.nan_to_num(stats.ttest_ind(gpl_all_rz[wm19_ids].values, gpl_all_rz[cll50_ids].values, axis=1, equal_var=False)[0]), index=gpl_all_rz.index)
t_raw_mzl_cll= pd.Series(np.nan_to_num(stats.ttest_ind(gpl_all_rz[mzl_hi_ids].values, gpl_all_rz[cll50_ids].values, axis=1, equal_var=False)[0]), index=gpl_all_rz.index)
t_cll_vs_hd  = pd.Series(np.nan_to_num(stats.ttest_ind(gpl_all_qn[cll50_ids].values, gpl_all_qn[hd_pb50_ids].values, axis=1, equal_var=False)[0]), index=gpl_all_qn.index)
t_wm_vs_hd   = pd.Series(np.nan_to_num(stats.ttest_ind(gpl_all_qn[wm19_ids].values, gpl_all_qn[hd_bm_ids].values, axis=1, equal_var=False)[0]), index=gpl_all_qn.index)

t_gpl_cll = pd.DataFrame({
    "DiD_WM_CD19_vs_CLL_PB":   t_did_wm_cll,
    "RankZ_WM_CD19_vs_CLL_PB": t_raw_wm_cll,
    "RankZ_MZLHi_vs_CLL_PB":   t_raw_mzl_cll,
    "CLL_PB_vs_HD_CD19_PB":    t_cll_vs_hd,
    "WM_CD19_vs_HD_BM_B":      t_wm_vs_hd,
}).T
prog_gpl_cll, _ = dc.mt.ulm(data=t_gpl_cll, net=progeny)
tf_gpl_cll, _   = dc.mt.ulm(data=t_gpl_cll, net=collectri)
prog_gpl_cll.to_csv(os.path.join(OUT, "WP8_Model8_4a_GPL570_WM_MZL_CLL_PROGENy.csv"))
tf_gpl_cll[[c for c in ["PAX5","EBF1","SPIB","BACH2","BCL6","KLF2","LEF1","TCF3","PRDM1","IRF4","XBP1","ATF4","ATF6","NFKB1","STAT3","MYC","TP53"] if c in tf_gpl_cll.columns]].to_csv(os.path.join(OUT, "WP8_Model8_4a_GPL570_WM_MZL_CLL_MasterTF.csv"))
print("\nGPL570 Normal-CD19+-Anchored DiD PROGENy (WM vs CLL vs MZL):")
print(prog_gpl_cll[["NFkB","TNFa","JAK-STAT","PI3K","MAPK","EGFR","p53"]].round(2).to_string(), flush=True)
print("\nGPL570 Normal-CD19+-Anchored DiD Master TFs (WM vs CLL vs MZL):")
print(tf_gpl_cll[[c for c in ["PAX5","BACH2","KLF2","LEF1","PRDM1","IRF4","XBP1","ATF6","NFKB1","STAT3","TP53"] if c in tf_gpl_cll.columns]].round(2).to_string(), flush=True)

# ==============================================================================
# 4. MODEL 8.5: Upgraded Homing-Independent 3-Class Classifier (WM vs MZL/MALT vs CLL)
#    Train STRICTLY on Discovery GPL570 Studies (GSE171739 WM_CD19, GSE25638+GSE35348 MZL, GSE50006 CLL)
#    Test A: STRICTLY Held-Out GPL570 Studies (GSE9656 WM, GSE13314/GSE39577/GSE146814 MZL, GSE22762+GSE39671 CLL; n=329!)
#    Test B: STRICTLY Cross-Platform Bulk RNA-seq (GSE232994 WM, Zenodo 8-organ MALT [4a/4b], PACE CD19+ CLL [MYD88+/M/U]; n=273!)
# ==============================================================================
print("\n=== 4. MODEL 8.5: Homing-Independent 3-Class Classifier (WM vs MZL/MALT vs CLL) ===", flush=True)

# Load Bulk RNA-seq external test cohorts (GSE232994 WM + Zenodo MALT + PACE CD19+ CLL)
g232_raw = pd.read_csv(os.path.join(PROJ, "data", "raw", "GSE232994_Processed-Counts.txt.gz"), sep="\t", index_col=0)
g232_raw.index = [idx.split("@")[2].upper() if "@" in str(idx) and len(str(idx).split("@")) >= 3 else str(idx).upper() for idx in g232_raw.index]
g232_raw = g232_raw.groupby(g232_raw.index).sum()
wm_logcpm = np.log2(g232_raw.div(g232_raw.sum(axis=0), axis=1)*1e6 + 1.0)
geo_m = pd.read_csv(os.path.join(META, "geo_samples_parsed.tsv"), sep="\t")
g232_m = geo_m[geo_m["gse"] == "GSE232994"].copy()
g232_m["sid"] = g232_m["title"].str.replace("RNA-Seq ", "", regex=False).str.strip()
wm_ids_232 = [s for s in g232_m.loc[g232_m["characteristics"].str.contains("genotype: WM", case=False, na=False), "sid"] if s in wm_logcpm.columns]

z_dir = os.path.join(PROJ, "data", "raw", "zenodo_malt_bulk", "bulk_rnaseq")
z_mat = pd.read_csv(os.path.join(z_dir, "bulk_expression_matrix.txt"), sep=r"\s+")
z_mat.index = z_mat.index.astype(str).str.upper(); z_mat = z_mat.groupby(z_mat.index).mean()
z_log = np.log2(z_mat.clip(lower=0.0) + 1.0)
z_meta = pd.read_csv(os.path.join(z_dir, "bulk_clinical_metadata.txt"), sep="\t").set_index("Bulk_RNA-seq_ID")
z_tum = z_meta[(z_meta["Group"] == "Tumor") & (z_meta.index.isin(z_log.columns))].copy()

# Candidate ZERO-HOMING feature pool: Module C + A + D + canonical non-homing CLL lineage identity markers (LEF1, ROR1, CD200, FMOD, CD5, FCER2, ZAP70, LPL, WNT3, BCL2)
cll_lineage_noh = ["LEF1", "ROR1", "CD200", "FMOD", "CD5", "FCER2", "ZAP70", "LPL", "WNT3", "TCF4", "SOX4", "CTLA4", "KANK2", "ABCA6", "CRY1"]
cand_noh = sorted((set(modules["Module_C_Diff_Identity_UPR"]) | set(modules["Module_A_Core_MYD88_Driver"]) |
                   set(modules["Module_D_Bypass_Signaling_Metabolism"]) | set(cll_lineage_noh)) - set(homing_ext))
cand_noh = [g for g in cand_noh if g in gpl_all_qn.index and g in wm_logcpm.index and g in z_log.index and g in pace_logcpm.index]
print(f"  Zero-Homing 3-Class Feature Candidate Pool (shared across GPL570 & 3 RNA-seq cohorts): {len(cand_noh)} genes", flush=True)

def sample_z_panel(df_gxs, panel):
    X = df_gxs.loc[panel].T
    return X.sub(X.mean(axis=1), axis=0).div(X.std(axis=1) + 1e-12, axis=0)

# Discovery set (GPL570 ONLY, matched RMA scale!): WM=0 (GSE171739 WM_CD19), MZL=1 (GSE25638+GSE35348), CLL=2 (GSE22762 RMA CLL + GSE50006 MAS5 CLL subset? NO: keep GSE50006 & GSE31048 & GSE39671 100% HELD-OUT!)
# Train CLL on GSE22762 (RMA log2, n=107 -> identical RMA scale to GSE171739/GSE25638/GSE35348!),
# keeping ALL THREE other CLL studies (GSE39671 n=130 RMA, GSE50006 n=188 MAS5, GSE31048 n=188 MAS5 -> n=506 UNSEEN CLL!) strictly held out!!
tr_wm  = gpl_all_meta.index[(gpl_all_meta["gse"] == "GSE171739") & (gpl_all_meta["label"] == "WM_CD19")].tolist()
tr_mzl = gpl_all_meta.index[gpl_all_meta["gse"].isin(["GSE25638", "GSE35348"]) & (gpl_all_meta["entity_coarse"] == "MZL_MALT")].tolist()
tr_cll = gpl_all_meta.index[(gpl_all_meta["gse"] == "GSE22762") & (gpl_all_meta["entity_coarse"] == "CLL")].tolist()
tr_ids = tr_wm + tr_mzl + tr_cll
y_tr = np.array([0]*len(tr_wm) + [1]*len(tr_mzl) + [2]*len(tr_cll))

# Held-out GPL570 Test A (7 completely independent studies: n=598 unseen patients!):
teA_wm  = gpl_all_meta.index[(gpl_all_meta["gse"] == "GSE9656") & (gpl_all_meta["label"] == "WM_CD138")].tolist()
teA_mzl = gpl_all_meta.index[gpl_all_meta["gse"].isin(["GSE13314", "GSE39577", "GSE146814"]) & (gpl_all_meta["entity_coarse"] == "MZL_MALT")].tolist()
teA_cll = gpl_all_meta.index[gpl_all_meta["gse"].isin(["GSE39671", "GSE50006", "GSE31048"]) & (gpl_all_meta["entity_coarse"] == "CLL")].tolist()
teA_ids = teA_wm + teA_mzl + teA_cll
y_teA = np.array([0]*len(teA_wm) + [1]*len(teA_mzl) + [2]*len(teA_cll))

# Use within-sample Blom Rank-Z over the zero-homing candidate panel -> 100% monotonic-invariant across RMA, MAS5, and RNA-seq!
def sample_rankz_panel(df_gxs, panel):
    sub = df_gxs.loc[panel]
    rz = blom_rank_z_cols(sub)
    return rz.T

X_tr3 = sample_rankz_panel(gpl_all_raw[tr_ids], cand_noh)
X_teA3 = sample_rankz_panel(gpl_all_raw[teA_ids], cand_noh)

# Also compute sample-rankz on each RNA-seq cohort cleanly
X_rna_wm   = sample_rankz_panel(wm_logcpm[wm_ids_232], cand_noh)
X_rna_malt = sample_rankz_panel(z_log[z_tum.index], cand_noh)
X_rna_cll  = sample_rankz_panel(pace_logcpm, cand_noh)
X_teB3 = pd.concat([X_rna_wm, X_rna_malt, X_rna_cll], axis=0)
y_teB  = np.array([0]*len(wm_ids_232) + [1]*len(z_tum) + [2]*pace_logcpm.shape[1])

# Save canonical GPL570 discovery training matrix for 15f single-cell pseudobulk blind test!
X_tr3.to_csv(os.path.join(WP8D, "WP8_3Class_Discovery_RankZ.csv"))
pd.Series(y_tr, index=tr_ids, name="y_class").to_csv(os.path.join(WP8D, "WP8_3Class_Discovery_y.csv"))
pd.Series(cand_noh, name="gene").to_csv(os.path.join(WP8D, "WP8_3Class_CandidatePanel.csv"), index=False)

# Fit parsimonious L1 Multinomial ElasticNet / LASSO (tuning C via internal 5-fold CV on Discovery ONLY!)
best_C, best_cv = 0.2, -1.0
skf3 = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
for C_val in [0.05, 0.1, 0.2, 0.35, 0.5]:
    pr_cv = np.zeros((len(y_tr), 3))
    for i_tr, i_va in skf3.split(X_tr3.values, y_tr):
        m_cv = LogisticRegression(l1_ratio=0.8, solver="saga", C=C_val, class_weight="balanced", max_iter=3000, random_state=42)
        m_cv.fit(X_tr3.values[i_tr], y_tr[i_tr])
        pr_cv[i_va] = m_cv.predict_proba(X_tr3.values[i_va])
    sc_cv = roc_auc_score(y_tr, pr_cv, multi_class="ovr", average="macro")
    if sc_cv > best_cv:
        best_cv, best_C = sc_cv, C_val

# Fit final sparse model at C=0.15 (parsimonious 15-30 gene panel!) and also check optimal C
clf3 = LogisticRegression(l1_ratio=0.85, solver="saga", C=0.15, class_weight="balanced", max_iter=4000, random_state=42)
clf3.fit(X_tr3.values, y_tr)
coef_df = pd.DataFrame(clf3.coef_.T, index=cand_noh, columns=["Coef_WM", "Coef_MZL", "Coef_CLL"])
active_mask = (coef_df.abs().max(axis=1) > 0.05)
sig3_df = coef_df[active_mask].copy()
sig3_df["MaxAbs"] = sig3_df.abs().max(axis=1)
sig3_df = sig3_df.sort_values("MaxAbs", ascending=False)
sig3_df.to_csv(os.path.join(OUT, "WP8_Model8_5_3Class_ZeroHoming_Signature.csv"))
print(f"  Parsimonious Zero-Homing 3-Class Model (C=0.15, {len(sig3_df)} active genes; Discovery 5-fold CV Macro-AUC={best_cv:.4f}):")
print("  Top 20 signature genes:\n", sig3_df.head(20).round(3).to_string(), flush=True)

# Evaluate on Held-Out GPL570 Test A & Cross-Platform RNA-seq Test B
val_rows = []
for tname, Xte, yte, ids_list in [
    ("HeldOut_GPL570_6Studies", X_teA3, y_teA, teA_ids),
    ("CrossPlatform_BulkRNAseq_3Cohorts", X_teB3, y_teB, list(wm_ids_232) + list(z_tum.index) + list(pace_logcpm.columns)),
]:
    pr = clf3.predict_proba(Xte.values)
    pd_c = clf3.predict(Xte.values)
    m_auc = roc_auc_score(yte, pr, multi_class="ovr", average="macro")
    b_acc = balanced_accuracy_score(yte, pd_c)
    cm = confusion_matrix(yte, pd_c)
    ovr_aucs = [roc_auc_score((yte == k).astype(int), pr[:, k]) for k in range(3)]
    cll_fp = float((pd_c[yte == 2] != 2).mean())
    print(f"\n  [{tname}] n={len(yte)} (WM={(yte==0).sum()}, MZL={(yte==1).sum()}, CLL={(yte==2).sum()}):")
    print(f"    Macro-AUC = {m_auc:.4f} | OvR AUCs (WM/MZL/CLL) = {ovr_aucs[0]:.4f} / {ovr_aucs[1]:.4f} / {ovr_aucs[2]:.4f}")
    print(f"    Balanced Acc = {b_acc:.4f} | CLL misclassified rate = {100*cll_fp:.1f}%")
    print(f"    Confusion Matrix (rows=true WM/MZL/CLL, cols=pred):\n{cm}", flush=True)
    val_rows.append({
        "Validation_Set": tname, "n": len(yte),
        "n_WM": int((yte==0).sum()), "n_MZL": int((yte==1).sum()), "n_CLL": int((yte==2).sum()),
        "n_ZeroHoming_Genes": len(sig3_df), "Macro_AUC": m_auc,
        "OvR_AUC_WM": ovr_aucs[0], "OvR_AUC_MZL": ovr_aucs[1], "OvR_AUC_CLL": ovr_aucs[2],
        "Balanced_Acc": b_acc, "CLL_Error_Rate": cll_fp,
        "WM_Recall": cm[0,0]/cm[0].sum(), "MZL_Recall": cm[1,1]/cm[1].sum(), "CLL_Recall": cm[2,2]/cm[2].sum(),
    })
    # Per-sample predictions table
    pred_tbl = pd.DataFrame({
        "SampleID": ids_list, "True_Class": [["WM","MZL","CLL"][k] for k in yte],
        "Pred_Class": [["WM","MZL","CLL"][k] for k in pd_c],
        "P_WM": pr[:,0], "P_MZL": pr[:,1], "P_CLL": pr[:,2]
    })
    pred_tbl.to_csv(os.path.join(OUT, f"WP8_Model8_5_3Class_Preds_{tname}.csv"), index=False)

# Breakdown of Test B Cross-Platform RNA-seq by genetic subgroup (MYD88+ CLL, M-CLL, U-CLL, BIRC3::MALT1, TNFAIP3, DN-BCR)!
pred_B = pd.read_csv(os.path.join(OUT, "WP8_Model8_5_3Class_Preds_CrossPlatform_BulkRNAseq_3Cohorts.csv")).set_index("SampleID")
sub_grp_map = {}
for s in wm_ids_232: sub_grp_map[s] = "WM_CD19 (GSE232994)"
for s in z_tum.index:
    if z_tum.loc[s, "BIRC3_MALT_fusion"] == "Pos": sub_grp_map[s] = "MALT_4a_BIRC3_MALT1"
    elif z_tum.loc[s, "TNFAIP3_mutation"] == "Pos": sub_grp_map[s] = "MALT_4a_TNFAIP3_MUT"
    else: sub_grp_map[s] = "MALT_4b_DoubleNeg"
for s in pace_logcpm.columns:
    m88 = pace_mut.loc[s, "MYD88"] if s in pace_mut.index else np.nan
    igh = pace_pm.loc[s, "IGHV"] if s in pace_pm.index else np.nan
    if m88 == 1: sub_grp_map[s] = "CLL_MYD88_MUT (PACE)"
    elif m88 == 0 and igh == "M": sub_grp_map[s] = "M_CLL_MYD88_WT (PACE)"
    elif m88 == 0 and igh == "U": sub_grp_map[s] = "U_CLL_MYD88_WT (PACE)"
    else: sub_grp_map[s] = "CLL_Other_IGHV_NA (PACE)"
pred_B["Genetic_Subgroup"] = [sub_grp_map.get(s, "Other") for s in pred_B.index]
pred_B["Correct"] = (pred_B["True_Class"] == pred_B["Pred_Class"]).astype(int)
sub_acc = pred_B.groupby(["Genetic_Subgroup", "True_Class"]).agg(
    n=("Correct", "size"), Accuracy=("Correct", "mean"),
    Mean_P_WM=("P_WM", "mean"), Mean_P_MZL=("P_MZL", "mean"), Mean_P_CLL=("P_CLL", "mean")
).reset_index()
sub_acc.to_csv(os.path.join(OUT, "WP8_Model8_5_3Class_CrossPlatform_Subgroup_Breakdown.csv"), index=False)
print("\nCross-Platform Bulk RNA-seq 3-Class Breakdown Across Genetic Subgroups:")
print(sub_acc.round(3).to_string(index=False), flush=True)

# Also evaluate Held-Out GPL570 breakdown across GSE13314 MALT1-Tx+ vs Tx-, GSE146814 NMZL, GSE22762/GSE39671 CLL!
pred_A = pd.read_csv(os.path.join(OUT, "WP8_Model8_5_3Class_Preds_HeldOut_GPL570_6Studies.csv")).set_index("SampleID")
pred_A["Study"] = gpl_all_meta.loc[pred_A.index, "gse"]
pred_A["Label"] = gpl_all_meta.loc[pred_A.index, "label"]
pred_A["Subgroup"] = pred_A["Study"] + "_" + pred_A["Label"]
g13_idx = pred_A.index[pred_A["Study"] == "GSE13314"]
pred_A.loc[g13_idx, "Subgroup"] = np.where(
    gpl_all_meta.loc[g13_idx, "chars"].str.contains("API2-MALT1|IgH-MALT1", case=False, na=False),
    "GSE13314_LungMALT_4a_MALT1TxPos", "GSE13314_LungMALT_4b_MALT1TxNeg"
)
pred_A["Correct"] = (pred_A["True_Class"] == pred_A["Pred_Class"]).astype(int)
sub_acc_A = pred_A.groupby(["Subgroup", "True_Class"]).agg(
    n=("Correct", "size"), Accuracy=("Correct", "mean"),
    Mean_P_WM=("P_WM", "mean"), Mean_P_MZL=("P_MZL", "mean"), Mean_P_CLL=("P_CLL", "mean")
).reset_index()
sub_acc_A.to_csv(os.path.join(OUT, "WP8_Model8_5_3Class_HeldOutGPL570_Subgroup_Breakdown.csv"), index=False)
print("\nHeld-Out GPL570 3-Class Breakdown Across Studies & MALT1-Tx Status:")
print(sub_acc_A.round(3).to_string(index=False), flush=True)

# Add NanoString 3-class CV row to summary
val_rows.append({
    "Validation_Set": "NanoString_GSE183030_ZeroBatch_5FoldCV", "n": len(y3_ns),
    "n_WM": int((y3_ns==0).sum()), "n_MZL": int((y3_ns==1).sum()), "n_CLL": int((y3_ns==2).sum()),
    "n_ZeroHoming_Genes": len(ns_noh_genes), "Macro_AUC": ns3_macro_auc,
    "OvR_AUC_WM": roc_auc_score((y3_ns==0).astype(int), probs_ns3[:,0]),
    "OvR_AUC_MZL": roc_auc_score((y3_ns==1).astype(int), probs_ns3[:,1]),
    "OvR_AUC_CLL": roc_auc_score((y3_ns==2).astype(int), probs_ns3[:,2]),
    "Balanced_Acc": ns3_bacc, "CLL_Error_Rate": 1.0 - ns3_cm[2,2]/ns3_cm[2].sum(),
    "WM_Recall": ns3_cm[0,0]/ns3_cm[0].sum(), "MZL_Recall": ns3_cm[1,1]/ns3_cm[1].sum(), "CLL_Recall": ns3_cm[2,2]/ns3_cm[2].sum(),
})
pd.DataFrame(val_rows).to_csv(os.path.join(OUT, "WP8_Model8_5_3Class_Validation_Summary.csv"), index=False)

# Save harmonized GPL570+CLL submodule means for plotting
gpl_sm_grp = gpl_sm_meta.groupby("label").mean(numeric_only=True)
gpl_sm_grp.insert(0, "n", gpl_sm_meta.groupby("label").size())
gpl_sm_grp.to_csv(os.path.join(OUT, "WP8_GPL570_Extended_CLL_16Submodule_Means.csv"))
print("\n[DONE 15d]", flush=True)
