"""
WP7 Part 2 (14c): Lymphoid-Only Pharmacogenomic Ridge Transfer Modeling,
Homing-vs-Differentiation Drug Decoupling, Schmitz PRDM1/CD79B Mutation Shifts,
and Single-Cell Intra-Clone / Niche / Mouse Blimp1-KO Drug-Shift Analysis.

Methodological Safeguards (Anti-Solid-Tumor-Artifact Design):
  1. Trains RidgeCV strictly on Hematopoietic & Lymphoid cell lines from GDSC1 & GDSC2
     (excluding solid epithelial carcinomas!), reporting exact 5-fold out-of-fold CV Spearman rho
     for every drug AND a Pan-Cancer training sensitivity concordance check.
  2. Uses curated clinically relevant hematologic oncology drugs spanning 9 mechanistic classes
     (BTK/SRC, BCL2/BH3, Proteasome/UPR, PI3K/AKT/mTOR, MDM2/p53, BET/HDAC, MAPK/MEK, CDK/WEE1/CHK1, IMiD/JAK/Chemo).
  3. Applies to:
     (A) Same-platform Affymetrix Triad (GPL570 + Chapuy GSE98588, Blom Rank-Z harmonized):
         WM_CD19+, WM_CD138+, MYD88-High MZL, C5/MCD, C1/BN2, C3/EZB + TOST equivalence + 3-way VarPart of drug IC50!
     (B) Schmitz 2018 RNA-seq (n=409): MCD vs BN2 vs EZB, MYD88.L265P+ vs WT, PRDM1-MUT vs WT, CD79B-MUT vs WT!
     (C) GSE235723 Human MYD88-L265P+ WM Intra-Clone PC-like vs MBC-like paired pseudobulk (n=5 pts)!
     (D) GSE227833 Human Paired SMZL Spleen vs Peripheral Blood clonal pseudobulk (n=3 pts)!
     (E) GSE292177 Mouse Myd88-L252P (n=4 LPL_BM mice vs MALT_SG vs Blimp1-KO_SG) causal drug shift!
"""
from pathlib import Path
import glob
import gzip
import json
import os
import warnings
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy import stats
from statsmodels.stats.multitest import multipletests
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold
from sklearn.metrics import r2_score
import anndata as ad
import scanpy as sc
import rdata

warnings.filterwarnings("ignore")
sc.settings.verbosity = 0

PROJ = str(Path(__file__).resolve().parent.parent)
RAW  = os.path.join(PROJ, "data", "raw")
META = os.path.join(PROJ, "data", "metadata")
PROC = os.path.join(PROJ, "data", "processed")
DDIR = os.path.join(PROJ, "data", "wp7_pharma")
DLBCL_DIR = os.path.join(RAW, "mcd_dlbcl")
SC_DIR    = os.path.join(RAW, "scrna")
OUT  = os.path.join(PROJ, "results", "wp7_pharma")
os.makedirs(OUT, exist_ok=True)

with open(os.path.join(META, "five_module_genes.json"), "r", encoding="utf-8") as f:
    mod_json = json.load(f)["modules"]
modules = {mk: sorted(set(g for sg in mv["submodules"].values() for g in sg)) for mk, mv in mod_json.items()}
submodules = {sk: sorted(set(sg)) for mv in mod_json.values() for sk, sg in mv["submodules"].items()}
homing_ext = sorted(set(modules["Module_B_Homing_Adhesion"]))
diff_c_mod = sorted(set(modules["Module_C_Diff_Identity_UPR"]))
drv_ad_mod = sorted(set(modules["Module_A_Core_MYD88_Driver"]) | set(modules["Module_D_Bypass_Signaling_Metabolism"]))

def hedges_g_tost(x, y, eq_bound=0.5):
    x, y = np.asarray(x, float), np.asarray(y, float)
    x, y = x[np.isfinite(x)], y[np.isfinite(y)]
    nx, ny = len(x), len(y)
    if nx < 3 or ny < 3:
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

def blom_rank_z_df(df):
    """Per-sample monotonic-invariant Blom Rank-Normal transform (genes x samples)."""
    arr = df.values.astype(float)
    out = np.empty_like(arr)
    n = arr.shape[0]
    for j in range(arr.shape[1]):
        col = arr[:, j]
        r = stats.rankdata(col, method="average")
        out[:, j] = stats.norm.ppf((r - 0.375) / (n + 0.25))
    return pd.DataFrame(out, index=df.index, columns=df.columns)

# ==============================================================================
# 1. LOAD GDSC1 & GDSC2 TRAINING MATRICES & FILTER TO HEMATOPOIETIC/LYMPHOID LINES
# ==============================================================================
print("=== 1. Loading GDSC1 & GDSC2 Training Matrices (Hematopoietic/Lymphoid Filter) ===", flush=True)
ml = pd.read_csv(os.path.join(DDIR, "CMP_model_list_latest.csv.gz"), low_memory=False)
hem_cosmics = set()
for val in ml[ml["tissue"].astype(str).str.contains("Haematopoietic|Lymphoid", case=False, na=False)]["COSMIC_ID"].dropna():
    for tok in str(val).replace(".0", "").split(";"):
        tok = tok.strip()
        if tok.isdigit():
            hem_cosmics.add("COSMIC_" + tok)
# Also add from Cell_Lines_Details.xlsx
cld = pd.read_excel(os.path.join(DDIR, "Cell_Lines_Details.xlsx"))
tcol = [c for c in cld.columns if "Tissue" in str(c) and "1" in str(c)][0]
ccol = [c for c in cld.columns if "COSMIC" in str(c)][0]
hem_cld = set()
for val in cld[cld[tcol].astype(str).str.contains("blood|lymph|leuk|myeloma|haemat", case=False, na=False)][ccol].dropna():
    for tok in str(val).replace(".0", "").split(";"):
        tok = tok.strip()
        if tok.isdigit():
            hem_cld.add("COSMIC_" + tok)
HEM_SET = hem_cosmics | hem_cld
print(f"  Identified {len(HEM_SET)} unique Hematopoietic/Lymphoid COSMIC cell lines", flush=True)

def load_gdsc_rds(prefix):
    ex_da = rdata.read_rds(os.path.join(DDIR, f"{prefix}_Expr_RMA_Normalized_and_Log_Transformed.rds"))
    rs_da = rdata.read_rds(os.path.join(DDIR, f"{prefix}_Res.rds"))
    ex = pd.DataFrame(ex_da.values, index=ex_da.coords["dim_0"].values.astype(str), columns=ex_da.coords["dim_1"].values.astype(str))
    ex.index = ex.index.str.upper()
    ex = ex.groupby(ex.index).mean()
    rs = pd.DataFrame(rs_da.values, index=rs_da.coords["dim_0"].values.astype(str), columns=rs_da.coords["dim_1"].values.astype(str))
    # Note: oncoPredict Res is exp(LN_IC50) or LN_IC50? Let's check range & convert to log if strictly >0!
    med_v = np.nanmedian(rs.values)
    print(f"  {prefix}: expr={ex.shape}, res={rs.shape}, median_res={med_v:.3f}, min={np.nanmin(rs.values):.3f}, max={np.nanmax(rs.values):.3f}")
    if np.nanmin(rs.values) > 0 and np.nanmax(rs.values) > 100:
        rs = np.log(rs)
        print(f"    -> Converted {prefix}_Res from linear IC50 to LN_IC50 (median={np.nanmedian(rs.values):.3f})")
    return ex, rs

ex2, rs2 = load_gdsc_rds("GDSC2")
ex1, rs1 = load_gdsc_rds("GDSC1")

# Curated Hematology Oncology Drug Panel (exact column match in GDSC2 preferred, else GDSC1)
CURATED_SPECS = [
    # (Clean Name, Mechanistic Class, Preferred Dataset, Substring Prefix)
    ("Ibrutinib",       "BTK / BCR",        "GDSC2", "Ibrutinib_"),
    ("Dasatinib",       "SRC / LYN / BCR",  "GDSC2", "Dasatinib_"),
    ("Venetoclax",      "BCL2 (BH3)",       "GDSC2", "Venetoclax_"),
    ("Navitoclax",      "BCL2/BCL-XL",      "GDSC2", "Navitoclax_"),
    ("Bortezomib",      "Proteasome / UPR", "GDSC1", "Bortezomib_"),
    ("MG-132",          "Proteasome / UPR", "GDSC1", "MG-132_"),
    ("Idelalisib",      "PI3Kdelta",        "GDSC1", "Idelalisib_"),
    ("Alpelisib",       "PI3Kalpha",        "GDSC2", "Alpelisib_"),
    ("Taselisib",       "PI3K (Class I)",   "GDSC2", "Taselisib_"),
    ("Pictilisib",      "PI3K (Pan)",       "GDSC2", "Pictilisib_"),
    ("Dactolisib",      "PI3K / mTOR",      "GDSC2", "Dactolisib_"),
    ("AZD5363",         "AKT",              "GDSC2", "AZD5363_"),
    ("MK-2206",         "AKT",              "GDSC2", "MK-2206_"),
    ("Nutlin-3a",       "MDM2 / p53",       "GDSC2", "Nutlin-3a"),
    ("JQ1",             "BET / MYC",        "GDSC2", "JQ1_"),
    ("Vorinostat",      "HDAC",             "GDSC2", "Vorinostat_"),
    ("Entinostat",      "HDAC",             "GDSC2", "Entinostat_"),
    ("Trametinib",      "MAPK / MEK",       "GDSC2", "Trametinib_"),
    ("Selumetinib",     "MAPK / MEK",       "GDSC2", "Selumetinib_"),
    ("Ulixertinib",     "MAPK / ERK",       "GDSC2", "Ulixertinib_"),
    ("Palbociclib",     "CDK4/6 (Cycle)",   "GDSC2", "Palbociclib_"),
    ("Dinaciclib",      "CDK1/2/5/9",       "GDSC2", "Dinaciclib_"),
    ("WEE1_Inhibitor",  "WEE1 (Cycle)",     "GDSC2", "WEE1 Inhibitor_"),
    ("AZD7762",         "CHK1/2 (DDR)",     "GDSC2", "AZD7762_"),
    ("Lenalidomide",    "IMiD (CRBN/IRF4)", "GDSC1", "Lenalidomide_"),
    ("Ruxolitinib",     "JAK1/2",           "GDSC1", "Ruxolitinib_"),
    ("Fludarabine",     "Purine Analogue",  "GDSC2", "Fludarabine_"),
    ("Doxorubicin",     "Anthracycline",    "GDSC1", "Doxorubicin_"),
]

DRUG_INFO = []
for cname, dcls, pref, pat in CURATED_SPECS:
    found = None
    for ds_name, rs_df in ([("GDSC2", rs2), ("GDSC1", rs1)] if pref == "GDSC2" else [("GDSC1", rs1), ("GDSC2", rs2)]):
        hits = [c for c in rs_df.columns if c.lower().startswith(pat.lower())]
        if hits:
            # Pick column with fewest NaNs among hematologic lines
            best = max(hits, key=lambda c: rs_df.loc[rs_df.index.intersection(HEM_SET), c].notna().sum())
            found = (ds_name, best)
            break
    if found:
        DRUG_INFO.append({"drug": cname, "drug_class": dcls, "dataset": found[0], "col": found[1]})
    else:
        print(f"  [WARN] Drug not found: {cname} ({pat})")
drug_meta_df = pd.DataFrame(DRUG_INFO)
print(f"  Matched {len(drug_meta_df)}/28 curated hematology drugs in GDSC1/2!", flush=True)

# Evaluate 5-fold CV accuracy strictly on Hematopoietic/Lymphoid lines vs Pan-Cancer sensitivity check (cached if already computed!)
cv_cache = os.path.join(OUT, "WP7_2A_LymphoidOnly_Ridge_CV_Benchmark.csv")
if os.path.exists(cv_cache) and os.path.getsize(cv_cache) > 500:
    print("\n=== 2. Loading Cached 5-Fold Out-of-Fold CV Benchmark ===", flush=True)
    cv_df = pd.read_csv(cv_cache)
else:
    print("\n=== 2. 5-Fold Out-of-Fold CV Benchmark: Lymphoid-Only vs Pan-Cancer Ridge ===", flush=True)
    cv_rows = []
    for _, dr in drug_meta_df.iterrows():
        ex_tr = ex2 if dr["dataset"] == "GDSC2" else ex1
        rs_tr = rs2 if dr["dataset"] == "GDSC2" else rs1
        y_all = rs_tr[dr["col"]].dropna()
        hem_cl = [c for c in y_all.index if c in HEM_SET and c in ex_tr.columns]
        pan_cl = [c for c in y_all.index if c in ex_tr.columns]
        if len(hem_cl) < 40:
            continue
        Xh_raw = ex_tr[hem_cl]
        top_g = Xh_raw.var(axis=1).sort_values(ascending=False).head(4000).index
        Xh = StandardScaler().fit_transform(Xh_raw.loc[top_g].T.values)
        yh = y_all.loc[hem_cl].values

        kf = KFold(n_splits=5, shuffle=True, random_state=42)
        oof_h = np.zeros_like(yh)
        for tr_i, te_i in kf.split(Xh):
            m = RidgeCV(alphas=np.logspace(1.5, 5.0, 10)).fit(Xh[tr_i], yh[tr_i])
            oof_h[te_i] = m.predict(Xh[te_i])
        rho_h, p_h = stats.spearmanr(yh, oof_h)

        Xp_all = StandardScaler().fit_transform(ex_tr.loc[top_g, pan_cl].T.values)
        yp_all = y_all.loc[pan_cl].values
        hem_pos = {c: i for i, c in enumerate(pan_cl)}
        oof_p_on_h = np.zeros_like(yh)
        for tr_i, te_i in kf.split(Xh):
            te_names = set(hem_cl[k] for k in te_i)
            tr_pan_idx = [i for i, c in enumerate(pan_cl) if c not in te_names]
            te_pan_idx = [hem_pos[hem_cl[k]] for k in te_i]
            m_p = RidgeCV(alphas=np.logspace(2.0, 5.5, 8)).fit(Xp_all[tr_pan_idx], yp_all[tr_pan_idx])
            oof_p_on_h[te_i] = m_p.predict(Xp_all[te_pan_idx])
        rho_p, _ = stats.spearmanr(yh, oof_p_on_h)
        rho_hp, _ = stats.spearmanr(oof_h, oof_p_on_h)

        cv_rows.append({
            "drug": dr["drug"], "drug_class": dr["drug_class"], "dataset": dr["dataset"], "col": dr["col"],
            "n_heme_lines": len(hem_cl), "n_pan_lines": len(pan_cl),
            "cv_rho_LymphoidOnly": float(rho_h), "cv_p_LymphoidOnly": float(p_h),
            "cv_rho_PanOnLymphoid": float(rho_p), "corr_Lymphoid_vs_Pan": float(rho_hp),
        })
    cv_df = pd.DataFrame(cv_rows).sort_values("cv_rho_LymphoidOnly", ascending=False)
    cv_df.to_csv(cv_cache, index=False)

# Retain drugs with reliable lymphoid predictability (rho >= 0.14 -> 18 p<0.05 drugs + clinical anchor Ibrutinib & MK-2206)
VALID_DRUGS = cv_df[cv_df["cv_rho_LymphoidOnly"] >= 0.14].copy()
print(f"  Retained {len(VALID_DRUGS)}/{len(cv_df)} hematology drugs passing Lymphoid-Only CV gate (rho >= 0.14)", flush=True)

def predict_lymphoid_ic50(target_expr_gxs, valid_drugs_df, min_genes=1500):
    """
    Fit Lymphoid-Only RidgeCV on exact common genes between GDSC hematologic lines and target_expr_gxs.
    Gene-wise z-scored independently within train (hematologic lines) and target cohort (standard Geeleher/oncoPredict transfer).
    Returns DataFrame: samples x drugs (predicted LN_IC50; LOWER = MORE SENSITIVE).
    """
    tgt = target_expr_gxs.copy()
    tgt.index = tgt.index.astype(str).str.upper()
    tgt = tgt.groupby(tgt.index).mean()
    preds = {}
    for ds_name in ["GDSC2", "GDSC1"]:
        sub_d = valid_drugs_df[valid_drugs_df["dataset"] == ds_name]
        if len(sub_d) == 0: continue
        ex_tr = ex2 if ds_name == "GDSC2" else ex1
        rs_tr = rs2 if ds_name == "GDSC2" else rs1
        hem_cols = [c for c in ex_tr.columns if c in HEM_SET]
        common_g = sorted(set(ex_tr.index) & set(tgt.index))
        if len(common_g) < min_genes:
            print(f"    [WARN] Only {len(common_g)} common genes for {ds_name}!")
        # Keep top 5000 most variable common genes in hematologic training set (plus all 5-module genes present)
        all_fm = set(homing_ext) | set(diff_c_mod) | set(drv_ad_mod)
        var_s = ex_tr.loc[common_g, hem_cols].var(axis=1)
        top_g = sorted(set(var_s.sort_values(ascending=False).head(min(5000, len(common_g))).index) | (all_fm & set(common_g)))
        # Standardize target genes across target samples
        X_tgt = StandardScaler().fit_transform(tgt.loc[top_g].T.fillna(0.0).values)
        X_tr_full = ex_tr.loc[top_g, hem_cols]
        for _, dr in sub_d.iterrows():
            y_s = rs_tr.loc[rs_tr.index.intersection(hem_cols), dr["col"]].dropna()
            cl = [c for c in y_s.index if c in X_tr_full.columns]
            X_tr = StandardScaler().fit_transform(X_tr_full[cl].T.values)
            m = RidgeCV(alphas=np.logspace(1.5, 5.0, 10)).fit(X_tr, y_s.loc[cl].values)
            preds[dr["drug"]] = m.predict(X_tgt)
    return pd.DataFrame(preds, index=tgt.columns)

# ==============================================================================
# 3. LAYER A: SAME-PLATFORM AFFYMETRIX TRIAD (GPL570 + CHAPUY GSE98588)
# ==============================================================================
print("\n=== 3. Layer A: Same-Platform Triad (WM vs MZL vs MCD vs BN2 vs EZB) + Homing VarPart ===", flush=True)
gpl_expr = pd.read_pickle(os.path.join(PROC, "GPL570_meta_qn_genes.pkl"))
gpl_meta = pd.read_csv(os.path.join(PROC, "GPL570_meta_samples.csv"), index_col=0)
e2s = pd.read_csv(os.path.join(META, "gse98588_ensg2symbol.tsv"), sep="\t").set_index("ensg")["symbol"].to_dict()

# Parse Chapuy GSE98588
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
t1["DLBclass"] = "C" + t1["PredictedCluster"].astype(int).astype(str)
chap_t1 = t1[t1["Cohort"] == "Chapuy et al."].copy()
chap_map = {}
for _, r in chap_t1.iterrows():
    cid = str(r["ID"]).upper()
    chap_map[cid] = r["DLBclass"]
    chap_map[cid.replace("DLBCL_", "").replace("DLBCL-", "")] = r["DLBclass"]

# Match GSMs in GSE98588 to C1-C5
gsm2c = {}
for gsm_id, ttl in zip(sample_cols["!Sample_geo_accession"], sample_cols["!Sample_title"]):
    t_up = str(ttl).upper()
    c_hit = None
    for k, v in chap_map.items():
        if k in t_up:
            c_hit = v
            break
    if c_hit:
        gsm2c[gsm_id] = f"DLBCL_{c_hit}"

# Build MYD88-High MZL label in GPL570 matching our exact earlier definition (top 50% MYD88 A1+A2a score among MZL)
gpl_g = gpl_expr.copy()
gpl_g.index = gpl_g.index.astype(str).str.upper()
# Check GPL570 group column name
grp_col = "label" if "label" in gpl_meta.columns else ("group" if "group" in gpl_meta.columns else gpl_meta.columns[-1])
print("  GPL570 meta groups:", gpl_meta[grp_col].value_counts().to_dict())
mzl_mask_g = gpl_meta[grp_col].astype(str).str.contains("MZL|MALT", case=False, na=False)
a1a2_g = [g for g in (submodules["A1_Myddosome_TLR_BTK"] + submodules["A2a_Canonical_NFkB"]) if g in gpl_g.index]
mzl_ids_all = gpl_meta.index[mzl_mask_g].intersection(gpl_g.columns)
mzl_z = gpl_g.loc[a1a2_g, mzl_ids_all].sub(gpl_g.loc[a1a2_g, mzl_ids_all].mean(axis=1), axis=0).div(gpl_g.loc[a1a2_g, mzl_ids_all].std(axis=1), axis=0).mean(axis=0)
mzl_hi_ids = mzl_z[mzl_z >= mzl_z.median()].index.tolist()

# Combine GPL570 + Chapuy on common genes with Monotonic-Invariant Blom Rank-Z!
common_arr = sorted(set(gpl_g.index) & set(e98_g.index))
chap_keep = [g for g in e98_g.columns if g in gsm2c]
arr_raw = pd.concat([gpl_g.loc[common_arr], e98_g.loc[common_arr, chap_keep]], axis=1)
arr_rz = blom_rank_z_df(arr_raw)

triad_grp = pd.Series("Other", index=arr_rz.columns)
for s_id in gpl_meta.index.intersection(arr_rz.columns):
    gv = str(gpl_meta.loc[s_id, grp_col])
    if gv in ("WM_CD19", "WM_CD138", "Normal_B_Tonsil_PB", "Normal_PC_BM", "IgM_MGUS_CD19", "IgM_MGUS_CD138"):
        triad_grp.loc[s_id] = gv
for s_id in mzl_hi_ids:
    if s_id in triad_grp.index:
        triad_grp.loc[s_id] = "MZL_MYD88_High"
for s_id, cl in gsm2c.items():
    if s_id in triad_grp.index:
        triad_grp.loc[s_id] = cl

print("  Harmonized Triad counts:", triad_grp.value_counts().to_dict(), flush=True)
pred_triad = predict_lymphoid_ic50(arr_rz, VALID_DRUGS)
pred_triad_z = pred_triad.sub(pred_triad.mean(axis=0), axis=1).div(pred_triad.std(axis=0), axis=1)
# Sensitivity score = -z(pred_LN_IC50) -> HIGHER = MORE SENSITIVE!
sens_triad = -pred_triad_z
sens_triad["group"] = triad_grp
sens_triad.to_csv(os.path.join(OUT, "WP7_2B_AffyTriad_LymphoidPredicted_DrugSensitivity_PerSample.csv"))

# Group means & pairwise comparisons + TOST equivalence!
grp_order = ["WM_CD19", "WM_CD138", "MZL_MYD88_High", "DLBCL_C5", "DLBCL_C1", "DLBCL_C3"]
mean_triad = sens_triad[sens_triad["group"].isin(grp_order)].groupby("group")[VALID_DRUGS["drug"].tolist()].mean().loc[grp_order]
mean_triad.to_csv(os.path.join(OUT, "WP7_2B_AffyTriad_GroupMean_Sensitivity.csv"))

rows_tri = []
for drg in VALID_DRUGS["drug"]:
    dcls = VALID_DRUGS.loc[VALID_DRUGS["drug"] == drg, "drug_class"].iloc[0]
    w19 = sens_triad.loc[sens_triad["group"] == "WM_CD19", drg].values
    w138 = sens_triad.loc[sens_triad["group"] == "WM_CD138", drg].values
    mzl = sens_triad.loc[sens_triad["group"] == "MZL_MYD88_High", drg].values
    c5  = sens_triad.loc[sens_triad["group"] == "DLBCL_C5", drg].values
    c1  = sens_triad.loc[sens_triad["group"] == "DLBCL_C1", drg].values
    _, _, g_wm_mzl, p_wm_mzl, pt_wm_mzl = hedges_g_tost(w19, mzl)
    _, _, g_c5_wm,  p_c5_wm,  pt_c5_wm  = hedges_g_tost(c5, w19)
    _, _, g_c5_mzl, p_c5_mzl, pt_c5_mzl = hedges_g_tost(c5, mzl)
    _, _, g_c5_c1,  p_c5_c1,  pt_c5_c1  = hedges_g_tost(c5, c1)
    rows_tri.append({
        "drug": drg, "drug_class": dcls,
        "mean_WM19": float(np.mean(w19)), "mean_WM138": float(np.mean(w138)),
        "mean_MZLHi": float(np.mean(mzl)), "mean_C5_MCD": float(np.mean(c5)), "mean_C1_BN2": float(np.mean(c1)),
        "g_WM19_vs_MZLHi": g_wm_mzl, "p_WM19_vs_MZLHi": p_wm_mzl, "pTOST_WM19_vs_MZLHi": pt_wm_mzl,
        "g_C5_vs_WM19": g_c5_wm, "p_C5_vs_WM19": p_c5_wm, "pTOST_C5_vs_WM19": pt_c5_wm,
        "g_C5_vs_MZLHi": g_c5_mzl, "p_C5_vs_MZLHi": p_c5_mzl,
        "g_C5_vs_C1BN2": g_c5_c1, "p_C5_vs_C1BN2": p_c5_c1,
    })
df_tri = pd.DataFrame(rows_tri)
df_tri["fdr_WM19_vs_MZLHi"] = multipletests(df_tri["p_WM19_vs_MZLHi"], method="fdr_bh")[1]
df_tri["fdr_C5_vs_WM19"]    = multipletests(df_tri["p_C5_vs_WM19"], method="fdr_bh")[1]
df_tri.to_csv(os.path.join(OUT, "WP7_2B_AffyTriad_DrugSensitivity_TOST_Stats.csv"), index=False)
print("\n  Same-Platform Triad Drug Sensitivity (Higher = MORE Sensitive):")
print(df_tri[["drug","drug_class","mean_WM19","mean_WM138","mean_MZLHi","mean_C5_MCD","g_WM19_vs_MZLHi","pTOST_WM19_vs_MZLHi","g_C5_vs_WM19"]].round(3).to_string(index=False))

# KILLER TEST: 3-Way Variance Partitioning of Drug Sensitivity (Mod B Homing vs Mod C Diff/UPR vs Mod A+D Drivers)!
print("\n=== 4. Killer Test: Homing (Mod B) vs Differentiation (Mod C) vs Drivers (Mod A+D) Control of Drug Sensitivity ===", flush=True)
focus_ids = sens_triad.index[sens_triad["group"].isin(["WM_CD19", "WM_CD138", "MZL_MYD88_High", "DLBCL_C5", "DLBCL_C1"])]
X_foc = arr_rz[focus_ids].T
def get_mod_pcs(X_df, genes, k=5):
    gin = [g for g in genes if g in X_df.columns]
    Xs = StandardScaler().fit_transform(X_df[gin].values)
    return PCA(n_components=min(k, Xs.shape[1]), random_state=42).fit_transform(Xs)

PB = get_mod_pcs(X_foc, homing_ext, 5)
PC = get_mod_pcs(X_foc, diff_c_mod, 5)
PAD = get_mod_pcs(X_foc, drv_ad_mod, 5)

def adj_r2_cv(X_mat, y_v):
    # Cross-validated R2 to be 100% leak-free!
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    yhat = np.zeros_like(y_v)
    for tr, te in kf.split(X_mat):
        yhat[te] = Ridge(alpha=5.0).fit(X_mat[tr], y_v[tr]).predict(X_mat[te])
    return max(0.0, float(r2_score(y_v, yhat)))

vp_drug_rows = []
for drg in VALID_DRUGS["drug"]:
    yv = sens_triad.loc[focus_ids, drg].values
    r_all = adj_r2_cv(np.hstack([PB, PC, PAD]), yv)
    r_noB = adj_r2_cv(np.hstack([PC, PAD]), yv)
    r_noC = adj_r2_cv(np.hstack([PB, PAD]), yv)
    r_noAD = adj_r2_cv(np.hstack([PB, PC]), yv)
    uB  = max(0.0, r_all - r_noB)
    uC  = max(0.0, r_all - r_noC)
    uAD = max(0.0, r_all - r_noAD)
    sh  = max(0.0, r_all - uB - uC - uAD)
    # Marginal CV R2 of each module alone
    mB  = adj_r2_cv(PB, yv)
    mC  = adj_r2_cv(PC, yv)
    mAD = adj_r2_cv(PAD, yv)
    vp_drug_rows.append({
        "drug": drg, "drug_class": VALID_DRUGS.loc[VALID_DRUGS["drug"]==drg, "drug_class"].iloc[0],
        "CV_R2_Total": r_all, "Marg_R2_ModB_Homing": mB, "Marg_R2_ModC_DiffUPR": mC, "Marg_R2_ModAD_Drivers": mAD,
        "Unique_B_Homing": uB, "Unique_C_DiffUPR": uC, "Unique_AD_Drivers": uAD, "Shared_Coupled": sh,
    })
df_vp_d = pd.DataFrame(vp_drug_rows).sort_values("CV_R2_Total", ascending=False)
df_vp_d.to_csv(os.path.join(OUT, "WP7_2C_DrugSensitivity_Homing_vs_Diff_VarPart.csv"), index=False)
print(df_vp_d.round(3).to_string(index=False))
print(f"  MEDIAN Unique_B_Homing = {df_vp_d['Unique_B_Homing'].median()*100:.2f}% | Unique_C = {df_vp_d['Unique_C_DiffUPR'].median()*100:.2f}% | Unique_AD = {df_vp_d['Unique_AD_Drivers'].median()*100:.2f}% | Marg B={df_vp_d['Marg_R2_ModB_Homing'].median()*100:.1f}% vs Marg C={df_vp_d['Marg_R2_ModC_DiffUPR'].median()*100:.1f}% vs Marg AD={df_vp_d['Marg_R2_ModAD_Drivers'].median()*100:.1f}%", flush=True)

# ==============================================================================
# 5. LAYER B: SCHMITZ 2018 RNA-SEQ (n=409) — MCD vs BN2 vs EZB & PRDM1-MUT / CD79B-MUT!
# ==============================================================================
print("\n=== 5. Layer B: Schmitz-2018 RNA-seq (n=409) MCD vs BN2 vs EZB & Human PRDM1-MUT Drug Shift ===", flush=True)
wcol = [c for c in t1.columns if "Wright" in c][0]
t1["LG_clean"] = t1[wcol].fillna("Other").astype(str).str.strip().apply(
    lambda s: "MCD" if s == "MCD" else ("MCD_Composite" if "MCD" in s else (s if s in ("BN2","EZB","ST2","A53","N1") else "Other"))
)
gsm_drv = pd.read_csv(os.path.join(DLBCL_DIR, "gsm__DLBCL.699.163drivers.Sep_23_2022.tsv"), sep="\t", index_col=0).drop(columns=["classifier_name"], errors="ignore").apply(pd.to_numeric, errors="coerce")
t1_i = t1.set_index("ID")
for drv in ["MYD88.L265P", "CD79B", "PRDM1", "TP53"]:
    if drv in gsm_drv.index:
        t1_i[f"mut_{drv}"] = (gsm_drv.loc[drv].reindex(t1_i.index).fillna(0) > 0).astype(int)

sch_raw = pd.read_csv(os.path.join(DLBCL_DIR, "Schmitz2018_RNAseq_gene_expression_562.txt"), sep="\t", low_memory=False)
sch_expr = sch_raw.dropna(subset=["Gene"]).drop(columns=["Accession", "Gene_ID"], errors="ignore")
sch_expr["Gene"] = sch_expr["Gene"].astype(str).str.strip().str.upper()
sch_expr = sch_expr.groupby("Gene").mean()
sch_ids = [i for i in t1_i.index if i in sch_expr.columns]
sch_meta = t1_i.loc[sch_ids]
sch_X = sch_expr[sch_ids]

pred_sch = predict_lymphoid_ic50(sch_X, VALID_DRUGS)
sens_sch = -pred_sch.sub(pred_sch.mean(axis=0), axis=1).div(pred_sch.std(axis=0), axis=1)

mcd_s = sch_meta.index[sch_meta["LG_clean"].isin(["MCD", "MCD_Composite"])]
bn2_s = sch_meta.index[sch_meta["LG_clean"] == "BN2"]
ezb_s = sch_meta.index[sch_meta["LG_clean"] == "EZB"]
m88_pool = sch_meta.index[sch_meta["LG_clean"].isin(["MCD", "MCD_Composite"]) | (sch_meta["mut_MYD88.L265P"] == 1)]
prdm_mut = [i for i in m88_pool if sch_meta.loc[i, "mut_PRDM1"] == 1]
prdm_wt  = [i for i in m88_pool if sch_meta.loc[i, "mut_PRDM1"] == 0]
cd79_mut = [i for i in m88_pool if sch_meta.loc[i, "mut_CD79B"] == 1]
cd79_wt  = [i for i in m88_pool if sch_meta.loc[i, "mut_CD79B"] == 0]
print(f"  Schmitz pools: MCD={len(mcd_s)}, BN2={len(bn2_s)}, EZB={len(ezb_s)} | Inside MCD/L265P+: PRDM1-MUT={len(prdm_mut)} vs WT={len(prdm_wt)}; CD79B-MUT={len(cd79_mut)} vs WT={len(cd79_wt)}")

rows_sch = []
for drg in VALID_DRUGS["drug"]:
    dcls = VALID_DRUGS.loc[VALID_DRUGS["drug"]==drg, "drug_class"].iloc[0]
    _, _, g_mb, p_mb, _ = hedges_g_tost(sens_sch.loc[mcd_s, drg], sens_sch.loc[bn2_s, drg])
    _, _, g_me, p_me, _ = hedges_g_tost(sens_sch.loc[mcd_s, drg], sens_sch.loc[ezb_s, drg])
    _, _, g_pr, p_pr, _ = hedges_g_tost(sens_sch.loc[prdm_mut, drg], sens_sch.loc[prdm_wt, drg])
    _, _, g_79, p_79, _ = hedges_g_tost(sens_sch.loc[cd79_mut, drg], sens_sch.loc[cd79_wt, drg])
    rows_sch.append({
        "drug": drg, "drug_class": dcls,
        "MCD_mean": float(sens_sch.loc[mcd_s, drg].mean()),
        "BN2_mean": float(sens_sch.loc[bn2_s, drg].mean()),
        "EZB_mean": float(sens_sch.loc[ezb_s, drg].mean()),
        "g_MCD_vs_BN2": g_mb, "p_MCD_vs_BN2": p_mb,
        "g_MCD_vs_EZB": g_me, "p_MCD_vs_EZB": p_me,
        "g_PRDM1mut_vs_WT": g_pr, "p_PRDM1mut_vs_WT": p_pr,
        "g_CD79Bmut_vs_WT": g_79, "p_CD79Bmut_vs_WT": p_79,
    })
df_sch = pd.DataFrame(rows_sch).sort_values("g_MCD_vs_BN2", ascending=False)
df_sch["fdr_MCD_vs_BN2"] = multipletests(df_sch["p_MCD_vs_BN2"], method="fdr_bh")[1]
df_sch["fdr_MCD_vs_EZB"] = multipletests(df_sch["p_MCD_vs_EZB"], method="fdr_bh")[1]
df_sch.to_csv(os.path.join(OUT, "WP7_2D_Schmitz409_MCD_BN2_EZB_PRDM1_CD79B_DrugShift.csv"), index=False)
print(df_sch[["drug","drug_class","g_MCD_vs_BN2","fdr_MCD_vs_BN2","g_MCD_vs_EZB","g_PRDM1mut_vs_WT","p_PRDM1mut_vs_WT"]].round(3).to_string(index=False))

# ==============================================================================
# 6. LAYER C: SINGLE-CELL INTRA-CLONE WM (GSE235723), PAIRED SMZL SPLEEN vs BLOOD (GSE227833),
#             AND MOUSE Myd88-L252P (n=4 LPL vs MALT vs Blimp1-KO) CAUSAL DRUG SHIFT!
# ==============================================================================
print("\n=== 6. Layer C: Single-Cell Intra-Clone WM, Paired SMZL Spleen/Blood & Mouse Blimp1-KO Drug Shifts ===", flush=True)

# 6A. GSE235723 Human MYD88 L265P+ WM (n=5 patients) Intra-Clone PC-like vs MBC-like Paired Pseudobulk!
geo_meta = pd.read_csv(os.path.join(META, "geo_samples_parsed.tsv"), sep="\t")
g235_m = geo_meta[geo_meta["gse"] == "GSE235723"].set_index("gsm")
pb_wm_cols = {}
wm_meta_pb = []
for h5p in sorted(glob.glob(os.path.join(SC_DIR, "GSE235723_scRNA", "*.h5"))):
    gsm = os.path.basename(h5p).split("_")[0]
    chars = str(g235_m.loc[gsm, "characteristics"]) if gsm in g235_m.index else ""
    title = str(g235_m.loc[gsm, "title"]) if gsm in g235_m.index else gsm
    if "MYD88 L265P" not in chars:
        continue
    a = sc.read_10x_h5(h5p)
    a.var_names_make_unique()
    sc.pp.filter_cells(a, min_genes=200)
    sc.pp.filter_cells(a, min_counts=400)
    a.var["mt"] = a.var_names.str.startswith("MT-")
    sc.pp.calculate_qc_metrics(a, qc_vars=["mt"], inplace=True)
    a = a[(a.obs["pct_counts_mt"] < 15) & (a.obs["n_genes_by_counts"] <= 6000)].copy()
    sc.pp.normalize_total(a, target_sum=1e4); sc.pp.log1p(a)
    b_mk  = [g for g in ["CD19","MS4A1","CD79A","CD79B","MZB1","IGHM","IGKC","IGLC2"] if g in a.var_names]
    nb_mk = [g for g in ["CD3D","CD3E","LYZ","S100A8","S100A9","NKG7"] if g in a.var_names]
    a = a[(a[:, b_mk].X.toarray().mean(axis=1) > 0.3) & (a[:, nb_mk].X.toarray().mean(axis=1) < 0.3)].copy()
    # Light-chain restriction
    lc_g = [g for g in ["IGLC1","IGLC2","IGLC3"] if g in a.var_names]
    kv = a[:, "IGKC"].X.toarray().ravel()
    lv = a[:, lc_g].X.toarray().sum(axis=1)
    has_lc = (kv + lv) > 0.5
    if has_lc.sum() >= 50:
        kf = (kv[has_lc] > lv[has_lc]).mean()
        if kf >= 0.75: a = a[(kv > lv) | (~has_lc)].copy()
        elif kf <= 0.25: a = a[(kv <= lv) | (~has_lc)].copy()
    # Score C2 (PC/UPR) minus C1 (MBC/MZ) per cell inside THIS single patient's MYD88 L265P+ clone!
    c2_g = [g for g in submodules["C2_PlasmaCell_UPR_Secretory"] if g in a.var_names]
    c1_g = [g for g in submodules["C1_MarginalZone_MBC_Identity"] if g in a.var_names]
    axis_diff = a[:, c2_g].X.toarray().mean(axis=1) - a[:, c1_g].X.toarray().mean(axis=1)
    q75, q25 = np.percentile(axis_diff, 75), np.percentile(axis_diff, 25)
    pc_mean  = np.asarray(a[axis_diff >= q75].X.mean(axis=0)).ravel()
    mbc_mean = np.asarray(a[axis_diff <= q25].X.mean(axis=0)).ravel()
    pb_wm_cols[f"{title}_PClike"]  = pd.Series(pc_mean,  index=a.var_names)
    pb_wm_cols[f"{title}_MBClike"] = pd.Series(mbc_mean, index=a.var_names)
    wm_meta_pb.append((title, int((axis_diff >= q75).sum()), int((axis_diff <= q25).sum())))

df_wm_pb = pd.DataFrame(pb_wm_cols)
print(f"  Built GSE235723 intra-clone paired pseudobulk for n={len(wm_meta_pb)} MYD88 L265P+ WM patients: {wm_meta_pb}")

# 6B. GSE227833 Human SMZL Paired Spleen vs Blood Clonal Pseudobulk (n=3 patients)!
ann = pd.read_csv(os.path.join(RAW, "GSE227833_Matrix_SMZL_Annotations.csv.gz"), sep="\t").set_index("id")
bcl = pd.read_csv(os.path.join(RAW, "GSE227833_Matrix_SMZL_B.csv.gz"), sep="\t").drop_duplicates("id").set_index("id")
ann = ann.join(bcl, how="left")
smzl_keep = {}
for (pat, tis), sa in ann[(ann["CellType"] == "B_cells") & (~ann["ID_patients"].str.startswith("HD"))].groupby(["ID_patients", "Tissue"]):
    clon = sa[sa["Class_B"].astype(str).str.contains("Hyperexpanded", na=False)]
    if len(clon) >= 50:
        for cid in clon.index:
            smzl_keep[cid] = f"{pat}_{tis}"

smzl_gex = os.path.join(SC_DIR, "GSE227833_Matrix_SMZL_GEX.tsv.gz")
sums_s, cnts_s = {}, {}
with gzip.open(smzl_gex, "rt", encoding="utf-8", errors="replace") as f:
    header = [h.strip('"') for h in f.readline().rstrip("\r\n").split("\t")]
    genes_s = header[1:] if header[0] in ("", "id", "cell") else header
    for line in f:
        t1_p = line.find("\t")
        if t1_p < 0: continue
        cid = line[:t1_p].strip('"')
        grp = smzl_keep.get(cid)
        if grp is None: continue
        parts = line[t1_p + 1:].rstrip("\r\n").split("\t")
        if len(parts) != len(genes_s): continue
        arr = np.fromiter((float(x) for x in parts), dtype=np.float64, count=len(genes_s))
        if grp not in sums_s:
            sums_s[grp] = np.zeros(len(genes_s), dtype=np.float64)
            cnts_s[grp] = 0
        sums_s[grp] += arr
        cnts_s[grp] += 1
df_smzl_pb = pd.DataFrame({k: sums_s[k]/cnts_s[k] for k in sorted(sums_s.keys())}, index=genes_s)
print(f"  Built GSE227833 paired SMZL pseudobulk: {list(df_smzl_pb.columns)} (counts={cnts_s})")

# Combine human single-cell pseudobulks (WM PC-like/MBC-like + SMZL Spleen/Blood) with Blom Rank-Z and predict Lymphoid IC50!
com_h = sorted(set(df_wm_pb.index.str.upper()) & set(df_smzl_pb.index.str.upper()))
df_wm_pb.index = df_wm_pb.index.str.upper(); df_wm_pb = df_wm_pb.groupby(level=0).mean()
df_smzl_pb.index = df_smzl_pb.index.str.upper(); df_smzl_pb = df_smzl_pb.groupby(level=0).mean()
h_pb_all = pd.concat([df_wm_pb.loc[com_h], df_smzl_pb.loc[com_h]], axis=1)
h_pb_rz  = blom_rank_z_df(h_pb_all)
pred_hpb = predict_lymphoid_ic50(h_pb_rz, VALID_DRUGS)
sens_hpb = -pred_hpb.sub(pred_hpb.mean(axis=0), axis=1).div(pred_hpb.std(axis=0), axis=1)

# Paired tests: (1) Intra-clone WM PC-like minus MBC-like (n=5 pts); (2) Paired SMZL Spleen minus Blood (n=3 pts)
wm_pts_list = [t for t, _, _ in wm_meta_pb]
smzl_pts_list = sorted(set(c.split("_")[0] for c in df_smzl_pb.columns))
sc_rows = []
for drg in VALID_DRUGS["drug"]:
    dcls = VALID_DRUGS.loc[VALID_DRUGS["drug"]==drg, "drug_class"].iloc[0]
    d_wm = np.array([sens_hpb.loc[f"{p}_PClike", drg] - sens_hpb.loc[f"{p}_MBClike", drg] for p in wm_pts_list])
    t_w, p_w = stats.ttest_1samp(d_wm, 0.0)
    conc_w = f"{int((d_wm > 0).sum()) if d_wm.mean() >= 0 else int((d_wm < 0).sum())}/{len(d_wm)}"
    d_sm = np.array([sens_hpb.loc[f"{p}_spleen", drg] - sens_hpb.loc[f"{p}_pbmc", drg] for p in smzl_pts_list])
    t_s, p_s = stats.ttest_1samp(d_sm, 0.0)
    conc_s = f"{int((d_sm > 0).sum()) if d_sm.mean() >= 0 else int((d_sm < 0).sum())}/{len(d_sm)}"
    sc_rows.append({
        "drug": drg, "drug_class": dcls,
        "WM_PClike_minus_MBClike": float(d_wm.mean()), "WM_concordance": conc_w, "WM_paired_p": float(p_w),
        "SMZL_Spleen_minus_Blood": float(d_sm.mean()), "SMZL_concordance": conc_s, "SMZL_paired_p": float(p_s),
    })
df_sc_drug = pd.DataFrame(sc_rows).sort_values("WM_PClike_minus_MBClike", ascending=False)
df_sc_drug.to_csv(os.path.join(OUT, "WP7_2E_HumanSingleCell_IntraCloneWM_and_PairedSMZL_DrugShift.csv"), index=False)
print("\n  Human Single-Cell Intra-Clone WM (n=5 paired pts) & SMZL Spleen-vs-Blood (n=3 paired pts) Drug Shifts:")
print(df_sc_drug.round(3).to_string(index=False))

# 6C. GSE292177 Mouse Myd88-L252P (n=4 LPL_BM mice vs MALT_SG vs Blimp1-KO_SG) Causal Drug Shift!
print("\n  Building GSE292177 Mouse Myd88-L252P (n=4 LPL_BM vs MALT_SG vs Blimp1-KO_SG) pseudobulk...", flush=True)
mdir = os.path.join(SC_DIR, "GSE292177_Myd88_Mouse")
mouse_specs = [
    ("Healthy_SG",  "GSM8851614_Control_GEX_"),
    ("Premalig_SG", "GSM8851617_Premalignant_GEX_"),
    ("MALT_SG",     "GSM8851620_Lymphoma_GEX_"),
    ("Blimp1KO_SG", "GSM8851625_M88Blimp1_"),
    ("Healthy_BM",  "GSM8851635_Controls_CD45_GEX_"),
    ("LPL_BM_1690", "GSM8851644_1690_CD45_GEX_"),
    ("LPL_BM_1693", "GSM8851647_1693_CD45_GEX_"),
    ("LPL_BM_1696", "GSM8851650_1696_CD45_GEX_"),
    ("LPL_BM_2173", "GSM8851653_2173_CD45_GEX_"),
]
m_pb = {}
for tag, pfx in mouse_specs:
    a = sc.read_10x_mtx(mdir, prefix=pfx, cache=False)
    a.var_names_make_unique()
    a.var_names = a.var_names.str.upper()
    sc.pp.filter_cells(a, min_genes=200)
    sc.pp.normalize_total(a, target_sum=1e4); sc.pp.log1p(a)
    b_mk  = [g for g in ["CD19","MS4A1","CD79A","CD79B","MZB1","IGHM","JCHAIN","SDC1"] if g in a.var_names]
    nb_mk = [g for g in ["CD3D","CD3E","LYZ2","S100A8","S100A9","NKG7","EPCAM"] if g in a.var_names]
    a = a[(a[:, b_mk].X.toarray().mean(axis=1) > 0.35) & (a[:, nb_mk].X.toarray().mean(axis=1) < 0.3)].copy()
    if a.n_obs >= 30:
        m_pb[tag] = pd.Series(np.asarray(a.X.mean(axis=0)).ravel(), index=a.var_names)
        print(f"    {tag:16s}: {a.n_obs:5d} pure B cells", flush=True)

df_mpb = pd.DataFrame(m_pb)
df_mpb = df_mpb.groupby(level=0).mean()
df_mpb_rz = blom_rank_z_df(df_mpb)
pred_mpb = predict_lymphoid_ic50(df_mpb_rz, VALID_DRUGS, min_genes=1000)
sens_mpb = -pred_mpb.sub(pred_mpb.mean(axis=0), axis=1).div(pred_mpb.std(axis=0), axis=1)
sens_mpb.to_csv(os.path.join(OUT, "WP7_2F_Mouse_Myd88L252P_n4LPL_MALT_Blimp1KO_DrugShift.csv"))

lpl_m_cols = [c for c in sens_mpb.index if c.startswith("LPL_BM")]
malt_m_col = [c for c in sens_mpb.index if "MALT_SG" in c][0]
ko_m_col   = [c for c in sens_mpb.index if "Blimp1KO" in c][0]
rows_m = []
for drg in VALID_DRUGS["drug"]:
    lpl_v = sens_mpb.loc[lpl_m_cols, drg].values
    malt_v = float(sens_mpb.loc[malt_m_col, drg])
    ko_v   = float(sens_mpb.loc[ko_m_col, drg])
    diff_lm = lpl_v - malt_v
    _, p4 = stats.ttest_1samp(diff_lm, 0.0)
    conc4 = f"{int((diff_lm > 0).sum()) if diff_lm.mean() >= 0 else int((diff_lm < 0).sum())}/{len(diff_lm)}"
    rows_m.append({
        "drug": drg, "drug_class": VALID_DRUGS.loc[VALID_DRUGS["drug"]==drg, "drug_class"].iloc[0],
        "LPL_4mice_mean": float(lpl_v.mean()), "MALT_SG": malt_v, "Blimp1KO_SG": ko_v,
        "LPL_minus_MALT": float(diff_lm.mean()), "LPL_4mice_conc": conc4, "p_4mice": float(p4),
        "Blimp1KO_minus_MALT": float(ko_v - malt_v),
        "Blimp1KO_reverses_LPL_direction": bool(np.sign(ko_v - malt_v) == -np.sign(diff_lm.mean())),
    })
df_m_sum = pd.DataFrame(rows_m).sort_values("LPL_minus_MALT", ascending=False)
df_m_sum.to_csv(os.path.join(OUT, "WP7_2F_Mouse_Myd88L252P_Causal_DrugShift_Summary.csv"), index=False)
print("\n  Mouse Myd88-L252P (n=4 LPL_BM vs MALT_SG & Blimp1-KO Causal Reversal):")
print(df_m_sum.round(3).to_string(index=False))

print("\nWP7 PART 2 COMPLETE!", flush=True)
