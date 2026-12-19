"""
WP6 Extension Study: Does MCD-DLBCL (MYD88 L265P + CD79B) Share Core Driver Pathways,
Master TF Regulons, and Transcriptomic Architecture with MYD88+ WM and MZL?

Two Independent Gold-Standard Genotyped DLBCL Tracks:
  Track A (Full-Transcriptome Bulk RNA-seq):
    - Schmitz NEJM 2018 / Wright Cancer Cell 2020 (NCI-DLBCL, n=562 RNA-seq; 409 matched to exact
      LymphGen [MCD, BN2, N1, EZB, ST2, A53], DLBclass [C1-C5], MYD88.L265P, MYD88.OTHER, CD79B, PRDM1, NOTCH2, PFS/OS)
    - Cross-entity comparison vs GSE232994 BM WM (n=17 + HD n=5), Zenodo 145 MALT (8 organs), GSE171059 Ocular DLBCL (n=7)
  Track B (Same-Platform Affymetrix HG-U133 Plus 2.0 Array Harmonization):
    - Chapuy Nat Med 2018 (GSE98588, n=137; 125 matched to exact C1-C5, LymphGen, MYD88.L265P, CD79B, PRDM1, CNS/Testis homing!)
    - Harmonized directly with our 6-study GPL570 WM + MZL + Normal-B Meta-Cohort (n=333)

Key Analyses:
  1. Within-DLBCL Genetic Subtype Dissection (zero batch!): MCD/MYD88.L265P vs BN2(MZL-like NOTCH2+) vs EZB(GCB control) vs ST2/A53/N1.
  2. Cross-Entity Triad Comparison (WM vs MYD88-High MZL vs MCD-DLBCL vs BN2-DLBCL vs EZB-DLBCL):
       - PROGENy 14 signaling pathways (delta vectors & direct comparisons)
       - CollecTRI Master TF Regulons (IRF4, PRDM1, XBP1, PAX5, BACH2, BCL6, NFKB1, RELA, MYC, STAT3, E2F1, KLF2, FOXO1)
       - 5-Module / 16-Submodule TOST Equivalence & Divergence (Same-Platform Array + RNA-seq)
  3. Natural Human Genetic Perturbation inside MYD88.L265P+/MCD DLBCL:
       - PRDM1-MUT vs PRDM1-WT (human clinical test of mouse GSE292177 Blimp1-KO homing/differentiation switch!)
       - MYD88.L265P vs MYD88.OTHER vs MYD88-WT
       - Extranodal Immune-Privileged (CNS/Testis) vs Nodal C5/MCD (within-MCD homing test!)
  4. Leak-Free Homing Ablation, 3-Way Variance Partitioning & 200x Permutation Null:
       - MCD/C5 vs WM_CD19+ (same MYD88 L265P driver, aggressive vs indolent!)
       - MCD/C5 vs MYD88-High MZL
       - MCD vs BN2 (both ABC/non-GCB DLBCL: MYD88 L265P vs NOTCH2!)
  5. WP5 9-Gene Homing-Independent WM-vs-MZL Classifier Projection onto MCD, BN2, EZB, ST2, A53, N1, and Ocular DLBCL!
  6. Survival (PFS/OS) association of the 5 modules inside MCD/C5 DLBCL.
"""
from pathlib import Path
import os
import gzip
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
from sklearn.metrics import roc_auc_score, r2_score
import decoupler as dc
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings("ignore")

PROJ = str(Path(__file__).resolve().parent.parent)
RAW = os.path.join(PROJ, "data", "raw")
DLBCL_DIR = os.path.join(RAW, "mcd_dlbcl")
META = os.path.join(PROJ, "data", "metadata")
PROC = os.path.join(PROJ, "data", "processed")
RES_W2 = os.path.join(PROJ, "results", "wp2_drivers")
RES_W3 = os.path.join(PROJ, "results", "wp3_homing")
RES_W6 = os.path.join(PROJ, "results", "wp6_mcd_dlbcl")
FIGS = os.path.join(PROJ, "figures")
os.makedirs(RES_W6, exist_ok=True)

with open(os.path.join(META, "five_module_genes.json"), "r", encoding="utf-8") as f:
    mod_json = json.load(f)["modules"]
modules = {mk: sorted(set(g for sg in mv["submodules"].values() for g in sg)) for mk, mv in mod_json.items()}
submodules = {sk: sorted(set(sg)) for mv in mod_json.values() for sk, sg in mv["submodules"].items()}
homing_strict = sorted(set(mod_json["Module_B_Homing_Adhesion"]["strict_receptors_only"]))

def load_progeny():
    pc = os.path.join(META, "progeny_human_top500.csv")
    if os.path.exists(pc) and os.path.getsize(pc) > 10000:
        return pd.read_csv(pc)
    p = dc.op.progeny(organism="human", top=500)
    p.to_csv(pc, index=False)
    return p

def load_collectri():
    cc = os.path.join(META, "collectri_human.csv")
    if os.path.exists(cc) and os.path.getsize(cc) > 100000:
        return pd.read_csv(cc)
    for att in range(5):
        try:
            c = dc.op.collectri(organism="human")
            c.to_csv(cc, index=False)
            return c
        except Exception as e:
            print(f"  CollecTRI fetch retry {att+1}/5: {e}", flush=True)
            time.sleep(2.5)
    return None

def hedges_g_tost(x, y, eq_bound=0.5):
    x, y = np.asarray(x, float), np.asarray(y, float)
    x, y = x[~np.isnan(x)], y[~np.isnan(y)]
    nx, ny = len(x), len(y)
    if nx < 3 or ny < 3:
        return np.nan, np.nan, np.nan, np.nan, np.nan
    mx, my = x.mean(), y.mean()
    sx, sy = x.std(ddof=1), y.std(ddof=1)
    sp = np.sqrt(((nx - 1)*sx**2 + (ny - 1)*sy**2) / max(1, nx + ny - 2))
    J = 1.0 - 3.0 / max(1.0, 4.0*(nx + ny - 2) - 1.0)
    g = ((mx - my) / sp * J) if sp > 1e-12 else 0.0
    se = np.sqrt(sx**2/nx + sy**2/ny)
    df_w = (sx**2/nx + sy**2/ny)**2 / ((sx**2/nx)**2/max(1, nx-1) + (sy**2/ny)**2/max(1, ny-1)) if se > 1e-12 else nx+ny-2
    _, p_val = stats.ttest_ind(x, y, equal_var=False)
    d = eq_bound * sp
    p1 = 1.0 - stats.t.cdf(((mx - my) + d) / se, df_w) if se > 1e-12 else 0.0
    p2 = stats.t.cdf(((mx - my) - d) / se, df_w) if se > 1e-12 else 0.0
    return mx, my, g, p_val, max(p1, p2)

def permanova_r2(X_mat, y_bin):
    Xc = X_mat - X_mat.mean(axis=0, keepdims=True)
    ss_tot = np.sum(Xc**2)
    ss_w = sum(np.sum((X_mat[y_bin == g] - X_mat[y_bin == g].mean(axis=0, keepdims=True))**2) for g in np.unique(y_bin))
    return (ss_tot - ss_w) / ss_tot if ss_tot > 0 else 0.0

def run_ablation_suite(X_df, y_bin, tag, n_perm=200):
    """Leak-free Homing Ablation, Residualization, 3-Way Variance Partitioning & Permutation Null."""
    all_5mod = sorted(set(g for gl in modules.values() for g in gl if g in X_df.columns))
    top2k = X_df.var(axis=0).sort_values(ascending=False).head(2000).index.tolist()
    feat = sorted(set(top2k) | set(all_5mod))
    Xp = X_df[feat].copy()

    def eval_c(rem=None, resid=False, n_pcs=5):
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        if rem is None:
            r2 = permanova_r2(StandardScaler().fit_transform(Xp.values), y_bin)
            alr, arf = [], []
            for tr, te in cv.split(Xp.values, y_bin):
                lr = make_pipeline(StandardScaler(), LogisticRegression(C=0.2, max_iter=1000, class_weight="balanced")).fit(Xp.values[tr], y_bin[tr])
                rf = RandomForestClassifier(n_estimators=150, max_depth=5, class_weight="balanced", random_state=42).fit(Xp.values[tr], y_bin[tr])
                alr.append(roc_auc_score(y_bin[te], lr.predict_proba(Xp.values[te])[:, 1]))
                arf.append(roc_auc_score(y_bin[te], rf.predict_proba(Xp.values[te])[:, 1]))
            return Xp.shape[1], r2, float(np.mean(alr)), float(np.mean(arf))
        rem_in = [g for g in rem if g in Xp.columns]
        keep = [g for g in Xp.columns if g not in rem_in]
        if not resid:
            r2 = permanova_r2(StandardScaler().fit_transform(Xp[keep].values), y_bin)
            alr, arf = [], []
            for tr, te in cv.split(Xp[keep].values, y_bin):
                lr = make_pipeline(StandardScaler(), LogisticRegression(C=0.2, max_iter=1000, class_weight="balanced")).fit(Xp[keep].values[tr], y_bin[tr])
                rf = RandomForestClassifier(n_estimators=150, max_depth=5, class_weight="balanced", random_state=42).fit(Xp[keep].values[tr], y_bin[tr])
                alr.append(roc_auc_score(y_bin[te], lr.predict_proba(Xp[keep].values[te])[:, 1]))
                arf.append(roc_auc_score(y_bin[te], rf.predict_proba(Xp[keep].values[te])[:, 1]))
            return len(keep), r2, float(np.mean(alr)), float(np.mean(arf))
        Xr = StandardScaler().fit_transform(Xp[rem_in].values)
        k = min(n_pcs, Xr.shape[1], Xr.shape[0] - 2)
        pcs = PCA(n_components=k, random_state=42).fit_transform(Xr)
        res_all = Xp[keep].values - Ridge(alpha=1.0).fit(pcs, Xp[keep].values).predict(pcs)
        r2 = permanova_r2(StandardScaler().fit_transform(res_all), y_bin)
        alr, arf = [], []
        Xa, Xk = Xp[rem_in].values, Xp[keep].values
        for tr, te in cv.split(Xk, y_bin):
            sc_r = StandardScaler().fit(Xa[tr])
            kk = min(n_pcs, Xa.shape[1], len(tr) - 2)
            pca = PCA(n_components=kk, random_state=42).fit(sc_r.transform(Xa[tr]))
            p_tr, p_te = pca.transform(sc_r.transform(Xa[tr])), pca.transform(sc_r.transform(Xa[te]))
            reg = Ridge(alpha=1.0).fit(p_tr, Xk[tr])
            r_tr, r_te = Xk[tr] - reg.predict(p_tr), Xk[te] - reg.predict(p_te)
            lr = make_pipeline(StandardScaler(), LogisticRegression(C=0.2, max_iter=1000, class_weight="balanced")).fit(r_tr, y_bin[tr])
            rf = RandomForestClassifier(n_estimators=150, max_depth=5, class_weight="balanced", random_state=42).fit(r_tr, y_bin[tr])
            alr.append(roc_auc_score(y_bin[te], lr.predict_proba(r_te)[:, 1]))
            arf.append(roc_auc_score(y_bin[te], rf.predict_proba(r_te)[:, 1]))
        return len(keep), r2, float(np.mean(alr)), float(np.mean(arf))

    b_ext = [g for g in modules["Module_B_Homing_Adhesion"] if g in Xp.columns]
    b_str = [g for g in homing_strict if g in Xp.columns]
    c_mod = [g for g in modules["Module_C_Diff_Identity_UPR"] if g in Xp.columns]
    ad_mod = [g for g in modules["Module_A_Core_MYD88_Driver"] + modules["Module_D_Bypass_Signaling_Metabolism"] if g in Xp.columns]
    rows = []
    for lbl, rem, rf_f in [
        ("0_Full_2000", None, False),
        ("1_HardAblate_Homing_Strict", b_str, False),
        ("2_HardAblate_Homing_Extended", b_ext, False),
        ("3_Resid_Homing_Strict_PC5", b_str, True),
        ("4_Resid_Homing_Extended_PC5", b_ext, True),
        ("5_Resid_Diff_UPR_ModC_PC5", c_mod, True),
        ("6_Only_Homing_Strict", [g for g in feat if g not in b_str], False),
        ("7_Only_Homing_Extended", [g for g in feat if g not in b_ext], False),
        ("8_Only_Diff_UPR_ModC", [g for g in feat if g not in c_mod], False),
        ("9_Only_Core_Driver_ModA", [g for g in feat if g not in modules["Module_A_Core_MYD88_Driver"]], False),
        ("10_Only_Bypass_Prolif_ModD", [g for g in feat if g not in modules["Module_D_Bypass_Signaling_Metabolism"]], False),
    ]:
        ng, r2, alr, arf = eval_c(rem, rf_f)
        rows.append({"condition": lbl, "n_genes": ng, "PERMANOVA_R2": r2, "CV_AUC_LR": alr, "CV_AUC_RF": arf})
    ab_df = pd.DataFrame(rows)

    def get_pcs(cols, k=5):
        Xs = StandardScaler().fit_transform(Xp[cols].values)
        return PCA(n_components=min(k, Xs.shape[1]), random_state=42).fit_transform(Xs)
    def adj_r2(Xpr, yv):
        n, p = Xpr.shape
        r2 = r2_score(yv, Ridge(alpha=1.0).fit(Xpr, yv).predict(Xpr))
        return 1.0 - (1.0 - r2) * (n - 1) / max(1, n - p - 1)

    PB, PC, PAD = get_pcs(b_ext, 5), get_pcs(c_mod, 5), get_pcs(ad_mod, 5)
    r2_ALL = adj_r2(np.hstack([PB, PC, PAD]), y_bin)
    uB = max(0, r2_ALL - adj_r2(np.hstack([PC, PAD]), y_bin))
    uC = max(0, r2_ALL - adj_r2(np.hstack([PB, PAD]), y_bin))
    uAD = max(0, r2_ALL - adj_r2(np.hstack([PB, PC]), y_bin))
    sh = max(0, r2_ALL - uB - uC - uAD)

    rng = np.random.default_rng(42)
    bins = pd.qcut(Xp.mean(axis=0).rank(method="first"), q=5, labels=False)
    r2_base = ab_df.loc[ab_df["condition"] == "0_Full_2000", "PERMANOVA_R2"].values[0]
    r2_b = ab_df.loc[ab_df["condition"] == "4_Resid_Homing_Extended_PC5", "PERMANOVA_R2"].values[0]
    r2_c = ab_df.loc[ab_df["condition"] == "5_Resid_Diff_UPR_ModC_PC5", "PERMANOVA_R2"].values[0]
    def perm_drop(cols):
        bc = bins.loc[cols].value_counts().to_dict()
        drops = []
        for _ in range(n_perm):
            samp = []
            for bid, cnt in bc.items():
                pool = bins.index[bins == bid].tolist()
                samp.extend(rng.choice(pool, size=min(cnt, len(pool)), replace=False))
            keep = [g for g in Xp.columns if g not in samp]
            pcs = PCA(n_components=5, random_state=42).fit_transform(StandardScaler().fit_transform(Xp[samp].values))
            res = Xp[keep].values - Ridge(alpha=1.0).fit(pcs, Xp[keep].values).predict(pcs)
            drops.append(r2_base - permanova_r2(StandardScaler().fit_transform(res), y_bin))
        return np.array(drops)
    nb, nc = perm_drop(b_ext), perm_drop(c_mod)
    ob, oc = r2_base - r2_b, r2_base - r2_c
    vp = {
        "tag": tag, "total_R2": r2_ALL, "unique_B": uB, "unique_C": uC, "unique_AD": uAD, "shared": sh,
        "perm_Z_B": float((ob - nb.mean()) / (nb.std() + 1e-12)), "perm_p_B": float((np.sum(nb >= ob) + 1) / (len(nb) + 1)),
        "perm_Z_C": float((oc - nc.mean()) / (nc.std() + 1e-12)), "perm_p_C": float((np.sum(nc >= oc) + 1) / (len(nc) + 1)),
    }
    ab_df.to_csv(os.path.join(RES_W6, f"{tag}_ablation.csv"), index=False)
    pd.Series(vp).to_csv(os.path.join(RES_W6, f"{tag}_varpart.csv"))
    print(f"  [{tag}] R2_full={r2_base:.3f} | HardAbl_Homing={ab_df.loc[ab_df['condition']=='2_HardAblate_Homing_Extended','PERMANOVA_R2'].values[0]:.3f} | Resid_Homing RF_AUC={ab_df.loc[ab_df['condition']=='4_Resid_Homing_Extended_PC5','CV_AUC_RF'].values[0]:.3f} | Perm Z_B={vp['perm_Z_B']:.2f}(p={vp['perm_p_B']:.3f}), Z_C={vp['perm_Z_C']:.2f}(p={vp['perm_p_C']:.3f}) | VP: uB={uB:.3f}, uC={uC:.3f}, uAD={uAD:.3f}, Sh={sh:.3f}")
    return ab_df, vp

def quantile_normalize(df):
    arr = df.values.copy().astype(float)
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

# ==============================================================================
# 1. LOAD MASTER GENOMIC METADATA (699 DLBCL: Schmitz 422 + Chapuy 277)
# ==============================================================================
print("=== 1. Loading Master DLBCL Genomic & Clinical Annotations (699 patients) ===", flush=True)
t1 = pd.read_csv(os.path.join(DLBCL_DIR, "tableS1_classifier_merged.tsv"), sep="\t")
wcol = [c for c in t1.columns if "Wright" in c][0]
scol = [c for c in t1.columns if "Schmitz" in c][0]
t1["LymphGen_Wright"] = t1[wcol].fillna("Other").astype(str).str.strip()
t1["LymphGen_Schmitz"] = t1[scol].fillna("NA").astype(str).str.strip()
# Collapse composite MCD/A53 into MCD_core vs MCD_any; keep pure subtypes clean
def simplify_lg(s):
    if s == "MCD": return "MCD"
    if "MCD" in s: return "MCD_Composite"
    if s == "BN2": return "BN2"
    if s == "EZB": return "EZB"
    if s == "ST2": return "ST2"
    if s == "A53": return "A53"
    if s == "N1": return "N1"
    return "Other"
t1["LG_clean"] = t1["LymphGen_Wright"].apply(simplify_lg)
t1["DLBclass"] = "C" + t1["PredictedCluster"].astype(int).astype(str)

gsm = pd.read_csv(os.path.join(DLBCL_DIR, "gsm__DLBCL.699.163drivers.Sep_23_2022.tsv"), sep="\t", index_col=0).drop(columns=["classifier_name"], errors="ignore").apply(pd.to_numeric, errors="coerce")
t1_idx = t1.set_index("ID")
for drv in ["MYD88.L265P", "MYD88.OTHER", "MYD88", "CD79B", "PRDM1", "PIM1", "TBL1XR1", "NOTCH2", "CXCR4", "B2M", "CD58", "HLA.A", "HLA.B", "BCL2", "EZH2", "TP53"]:
    if drv in gsm.index:
        t1_idx[f"mut_{drv}"] = (gsm.loc[drv].reindex(t1_idx.index).fillna(0) > 0).astype(int)

progeny = load_progeny()
collectri = load_collectri()

# ==============================================================================
# 2. TRACK A: SCHMITZ 2018 FULL-TRANSCRIPTOME BULK RNA-SEQ (n=562, 409 GENOTYPED)
# ==============================================================================
print("\n=== 2. Track A: Schmitz-2018 Bulk RNA-seq (n=562) Internal & Triad Analysis ===", flush=True)
sch_raw = pd.read_csv(os.path.join(DLBCL_DIR, "Schmitz2018_RNAseq_gene_expression_562.txt"), sep="\t", low_memory=False)
sch_expr = sch_raw.dropna(subset=["Gene"]).drop(columns=["Accession", "Gene_ID"], errors="ignore")
sch_expr["Gene"] = sch_expr["Gene"].astype(str).str.strip()
sch_expr = sch_expr.groupby("Gene").mean()

sch_ids = [i for i in t1_idx.index if i in sch_expr.columns]
sch_meta = t1_idx.loc[sch_ids].copy()
sch_X = sch_expr[sch_ids].copy()
print(f"Schmitz RNA-seq matched with full WES/LymphGen/DLBclass: genes={sch_X.shape[0]}, samples={sch_X.shape[1]}")
print("  LymphGen_clean:", sch_meta["LG_clean"].value_counts().to_dict())
print("  DLBclass:", sch_meta["DLBclass"].value_counts().to_dict())
print(f"  MYD88.L265P+: {sch_meta['mut_MYD88.L265P'].sum()} | MYD88.OTHER+: {sch_meta['mut_MYD88.OTHER'].sum()} | CD79B+: {sch_meta['mut_CD79B'].sum()} | PRDM1+: {sch_meta['mut_PRDM1'].sum()}")

def tvec_df(X_gxs, c1, c2):
    t, _ = stats.ttest_ind(X_gxs[c1].values, X_gxs[c2].values, axis=1, equal_var=False)
    return pd.Series(np.nan_to_num(t), index=X_gxs.index)

mcd_ids = sch_meta.index[sch_meta["LG_clean"].isin(["MCD", "MCD_Composite"])]
mcd_pure = sch_meta.index[sch_meta["LG_clean"] == "MCD"]
bn2_ids = sch_meta.index[sch_meta["LG_clean"] == "BN2"]
ezb_ids = sch_meta.index[sch_meta["LG_clean"] == "EZB"]
st2_ids = sch_meta.index[sch_meta["LG_clean"] == "ST2"]
a53_ids = sch_meta.index[sch_meta["LG_clean"] == "A53"]
n1_ids  = sch_meta.index[sch_meta["LG_clean"] == "N1"]
c5_ids  = sch_meta.index[sch_meta["DLBclass"] == "C5"]
c1_ids  = sch_meta.index[sch_meta["DLBclass"] == "C1"]
c3_ids  = sch_meta.index[sch_meta["DLBclass"] == "C3"]
myd_l265p_ids = sch_meta.index[sch_meta["mut_MYD88.L265P"] == 1]
myd_other_ids = sch_meta.index[(sch_meta["mut_MYD88.OTHER"] == 1) & (sch_meta["mut_MYD88.L265P"] == 0)]
myd_wt_ids    = sch_meta.index[(sch_meta["mut_MYD88.L265P"] == 0) & (sch_meta["mut_MYD88.OTHER"] == 0)]
abc_wt_ids    = sch_meta.index[(sch_meta["COO"] == "ABC") & (sch_meta["mut_MYD88.L265P"] == 0) & (sch_meta["mut_MYD88.OTHER"] == 0)]

# Natural Human PRDM1 Genetic Knock-out inside MYD88 L265P+ / MCD DLBCL!
mcd_or_l265p = sch_meta.index[(sch_meta["LG_clean"].isin(["MCD", "MCD_Composite"])) | (sch_meta["mut_MYD88.L265P"] == 1)]
prdm1_mut_ids = [i for i in mcd_or_l265p if sch_meta.loc[i, "mut_PRDM1"] == 1]
prdm1_wt_ids  = [i for i in mcd_or_l265p if sch_meta.loc[i, "mut_PRDM1"] == 0]
print(f"  Human MCD/MYD88.L265P+ natural PRDM1 perturbation: PRDM1-MUT n={len(prdm1_mut_ids)} vs PRDM1-WT n={len(prdm1_wt_ids)}")

# Within-Schmitz PROGENy & CollecTRI contrasts (ZERO cross-study batch!)
t_sch = pd.DataFrame({
    "DLBCL_MCD_vs_EZB": tvec_df(sch_X, mcd_ids, ezb_ids),
    "DLBCL_MCD_vs_BN2": tvec_df(sch_X, mcd_ids, bn2_ids),
    "DLBCL_BN2_vs_EZB": tvec_df(sch_X, bn2_ids, ezb_ids),
    "DLBCL_MYD88L265P_vs_WT": tvec_df(sch_X, myd_l265p_ids, myd_wt_ids),
    "DLBCL_MYD88L265P_vs_ABCWT": tvec_df(sch_X, myd_l265p_ids, abc_wt_ids),
    "DLBCL_MYD88L265P_vs_OTHER": tvec_df(sch_X, myd_l265p_ids, myd_other_ids),
    "DLBCL_MCD_PRDM1mut_vs_WT": tvec_df(sch_X, prdm1_mut_ids, prdm1_wt_ids),
    "DLBCL_C5_vs_C3": tvec_df(sch_X, c5_ids, c3_ids),
    "DLBCL_C5_vs_C1": tvec_df(sch_X, c5_ids, c1_ids),
}).T

prog_sch, _ = dc.mt.ulm(data=t_sch, net=progeny)
# Combine with previously computed Bulk WM & MALT PROGENy for side-by-side Triad!
prog_bulk_prev = pd.read_csv(os.path.join(RES_W2, "Bulk_PROGENy_ULM_activities.csv"), index_col=0)
prog_triad = pd.concat([prog_bulk_prev, prog_sch], axis=0)
print("\n=== PROGENy Pathway Footprints: WM & MALT (Bulk) + MCD/MYD88-L265P/BN2/EZB DLBCL ===")
print(prog_sch.round(2).to_string())
prog_triad.to_csv(os.path.join(RES_W6, "Triad_Bulk_RNAseq_PROGENy_WM_MALT_MCD.csv"))

# CollecTRI Master TF Regulons in Schmitz DLBCL + Merge with WM/MALT CollecTRI!
tf_triad = None
if collectri is not None:
    tf_sch, _ = dc.mt.ulm(data=t_sch, net=collectri, tmin=5)
    tf_bulk_prev = pd.read_csv(os.path.join(RES_W2, "Bulk_CollecTRI_TF_activities.csv"), index_col=0)
    shared_tfs = [c for c in tf_bulk_prev.columns if c in tf_sch.columns]
    tf_triad = pd.concat([tf_bulk_prev[shared_tfs], tf_sch[shared_tfs]], axis=0)
    key_tfs = [t for t in ["NFKB1","RELA","REL","RELB","IRF4","PRDM1","XBP1","ATF4","ATF6","PAX5","EBF1","SPIB","BACH2","BCL6","FOXO1","KLF2","STAT3","MYC","E2F1","E2F4","TP53","SPI1"] if t in tf_triad.columns]
    print("\n=== CollecTRI Master TF Activities: WM vs MALT vs MCD/BN2/MYD88-L265P DLBCL ===")
    keep_rows_tf = [r for r in ["WM_vs_HDBM", "OAML_vs_NormOcular", "OrbMALT_vs_IgG4ROD", "DLBCL_MCD_vs_EZB", "DLBCL_MYD88L265P_vs_WT", "DLBCL_MYD88L265P_vs_ABCWT", "DLBCL_BN2_vs_EZB", "DLBCL_MCD_vs_BN2", "DLBCL_MCD_PRDM1mut_vs_WT"] if r in tf_triad.index]
    print(tf_triad.loc[keep_rows_tf, key_tfs].round(2).to_string())
    tf_triad.to_csv(os.path.join(RES_W6, "Triad_CollecTRI_MasterTF_WM_MALT_MCD.csv"))
    # Genome-wide TF correlation between WM_vs_HD, MALT_vs_Norm, and DLBCL contrasts!
    tf_corr = tf_triad.loc[keep_rows_tf].T.corr(method="spearman")
    print("\n=== All-TF Spearman Correlation Across Triad (n={} human TFs) ===".format(len(shared_tfs)))
    print(tf_corr.round(3).to_string())
    tf_corr.to_csv(os.path.join(RES_W6, "Triad_CollecTRI_AllTF_SpearmanCorr.csv"))

# Submodule Z-scores across ALL Schmitz DLBCL genetic subtypes!
sch_Xz = sch_X.sub(sch_X.mean(axis=1), axis=0).div(sch_X.std(axis=1, ddof=1).clip(lower=1e-6), axis=0)
sch_sub = pd.DataFrame(index=sch_meta.index)
for sk, sg in submodules.items():
    gs = [g for g in sg if g in sch_Xz.index]
    if len(gs) >= 3:
        sch_sub[sk] = sch_Xz.loc[gs].mean(axis=0)
sch_sub["LG_clean"] = sch_meta["LG_clean"]
sch_sub["DLBclass"] = sch_meta["DLBclass"]
sch_sub["MYD88_L265P"] = sch_meta["mut_MYD88.L265P"]
print("\n=== Schmitz RNA-seq 5-Module Submodule Means by Wright LymphGen Subtype ===")
lg_means = sch_sub.groupby("LG_clean").mean(numeric_only=True).drop(columns=["MYD88_L265P"])
print(lg_means.loc[[x for x in ["MCD","MCD_Composite","BN2","N1","A53","ST2","EZB","Other"] if x in lg_means.index]].round(3).to_string())
lg_means.to_csv(os.path.join(RES_W6, "Schmitz562_LymphGen_Submodule_Means.csv"))

# Natural Human PRDM1-MUT vs PRDM1-WT Perturbation Effect inside MCD/MYD88.L265P+ DLBCL!
prdm1_genes = [g for g in ["PRDM1","XBP1","IRF4","MZB1","JCHAIN","SDC1","IGHM","PAX5","MS4A1","BACH2","KLF2","BCL6","CXCR4","ITGA4","ITGB1","CD44","ITGB7","S1PR1","CCR6","CCR7","CXCR5","SELL","PIM1","MYD88","NFKB1","BCL2","MKI67"] if g in sch_X.index]
p_rows = []
for g in prdm1_genes:
    v_mut = sch_X.loc[g, prdm1_mut_ids].values
    v_wt  = sch_X.loc[g, prdm1_wt_ids].values
    _, _, g_eff, pv, _ = hedges_g_tost(v_mut, v_wt)
    p_rows.append({"gene": g, "PRDM1_MUT_mean": v_mut.mean(), "PRDM1_WT_mean": v_wt.mean(), "diff_MUT_minus_WT": v_mut.mean()-v_wt.mean(), "hedges_g": g_eff, "p_val": pv})
prdm1_df = pd.DataFrame(p_rows).sort_values("hedges_g")
print("\n=== Natural Human PRDM1 Knock-out Test Inside MCD/MYD88.L265P+ DLBCL (MUT n={} vs WT n={}) ===".format(len(prdm1_mut_ids), len(prdm1_wt_ids)))
print(prdm1_df.round(3).to_string(index=False))
prdm1_df.to_csv(os.path.join(RES_W6, "Schmitz_MCD_PRDM1mut_vs_WT_HumanPerturbation.csv"), index=False)

# Leak-free Homing Ablation & Variance Partitioning: MCD vs BN2 (both ABC/non-GCB, MYD88 L265P vs NOTCH2!)
print("\n=== WP3-style Homing Ablation Inside DLBCL: MCD vs BN2 & MCD vs EZB ===")
pair_mb = list(mcd_ids) + list(bn2_ids)
ab_mb, vp_mb = run_ablation_suite(sch_X[pair_mb].T, np.array([1]*len(mcd_ids) + [0]*len(bn2_ids)), "Schmitz_MCD_vs_BN2", n_perm=200)
pair_me = list(mcd_ids) + list(ezb_ids)
ab_me, vp_me = run_ablation_suite(sch_X[pair_me].T, np.array([1]*len(mcd_ids) + [0]*len(ezb_ids)), "Schmitz_MCD_vs_EZB", n_perm=200)

# Survival (PFS & OS) inside MCD / C5 DLBCL across the 5 Modules (Mann-Whitney / Cox-like univariate t-test & Spearman)!
c5_meta = sch_meta.loc[c5_ids].copy()
c5_sub = sch_sub.loc[c5_ids].drop(columns=["LG_clean","DLBclass","MYD88_L265P"])
surv_rows = []
for col in c5_sub.columns:
    valid_pfs = c5_meta["PFS_STAT"].notna() & c5_meta["PFS-years"].notna()
    v1 = c5_sub.loc[valid_pfs & (c5_meta["PFS_STAT"] == 1), col].values
    v0 = c5_sub.loc[valid_pfs & (c5_meta["PFS_STAT"] == 0), col].values
    _, p_pfs = stats.mannwhitneyu(v1, v0) if len(v1) >= 5 and len(v0) >= 5 else (np.nan, np.nan)
    valid_os = c5_meta["OS.status (1=dead)"].notna()
    o1 = c5_sub.loc[valid_os & (c5_meta["OS.status (1=dead)"] == 1), col].values
    o0 = c5_sub.loc[valid_os & (c5_meta["OS.status (1=dead)"] == 0), col].values
    _, p_os = stats.mannwhitneyu(o1, o0) if len(o1) >= 5 and len(o0) >= 5 else (np.nan, np.nan)
    surv_rows.append({"submodule": col, "PFS_event_mean": v1.mean(), "PFS_cens_mean": v0.mean(), "PFS_diff": v1.mean()-v0.mean(), "PFS_p": p_pfs, "OS_dead_mean": o1.mean(), "OS_alive_mean": o0.mean(), "OS_p": p_os})
surv_df = pd.DataFrame(surv_rows).sort_values("PFS_p")
print("\n=== Clinical Survival (PFS/OS) Association of 5 Modules Inside C5/MCD DLBCL (n={}) ===".format(len(c5_ids)))
print(surv_df.round(4).to_string(index=False))
surv_df.to_csv(os.path.join(RES_W6, "Schmitz_C5_MCD_5Module_Survival.csv"), index=False)

# ==============================================================================
# 3. TRACK B: SAME-PLATFORM AFFYMETRIX ARRAY HARMONIZED TRIAD (GPL570 + GSE98588 CHAPUY)
# ==============================================================================
print("\n=== 3. Track B: Same-Platform Affymetrix Array Triad (WM + MZL + Chapuy GSE98588 C1-C5/MCD) ===", flush=True)
gp98 = os.path.join(DLBCL_DIR, "GSE98588_series_matrix.txt.gz")
sample_cols, data_lines, in_t = {}, [], False
with gzip.open(gp98, "rt", encoding="utf-8", errors="replace") as f:
    for line in f:
        s = line.rstrip("\r\n")
        if s.startswith("!series_matrix_table_begin"): in_t = True; continue
        if s.startswith("!series_matrix_table_end"): break
        if not in_t:
            if s.startswith("!Sample_geo_accession") or s.startswith("!Sample_title"):
                parts = [p.strip('"') for p in s.split("\t")]
                sample_cols[parts[0]] = parts[1:]
        else:
            data_lines.append(s)

gsms98 = sample_cols["!Sample_geo_accession"]
titles98 = sample_cols["!Sample_title"]
hdr98 = [h.strip('"') for h in data_lines[0].split("\t")]
idx98, rows98 = [], []
for dl in data_lines[1:]:
    p = dl.split("\t")
    if len(p) == len(hdr98):
        idx98.append(p[0].strip('"').replace("_at", ""))
        rows98.append(p[1:])
e98 = pd.DataFrame(rows98, index=idx98, columns=hdr98[1:]).apply(pd.to_numeric, errors="coerce")
if np.nanpercentile(e98.values, 99) > 50:
    e98 = np.log2(e98.clip(lower=1.0))

# Map ENSG -> HGNC via cached MyGene.info
e98_map_p = os.path.join(META, "gse98588_ensg2symbol.tsv")
if os.path.exists(e98_map_p) and os.path.getsize(e98_map_p) > 20000:
    e2s = pd.read_csv(e98_map_p, sep="\t").set_index("ensg")["symbol"].to_dict()
else:
    print(f"Mapping {len(e98.index)} GSE98588 Ensembl IDs -> HGNC via MyGene.info...", flush=True)
    e2s = {}
    all_e = list(e98.index)
    for i in range(0, len(all_e), 1000):
        batch = all_e[i:i+1000]
        for _ in range(3):
            try:
                r = requests.post("https://mygene.info/v3/query", json={"q": batch, "scopes": "ensembl.gene", "fields": "symbol", "species": "human"}, timeout=30)
                r.raise_for_status()
                for it in r.json():
                    if "symbol" in it and not it.get("notfound"):
                        e2s[it["query"]] = it["symbol"]
                break
            except Exception:
                time.sleep(1.5)
    pd.DataFrame({"ensg": list(e2s.keys()), "symbol": list(e2s.values())}).to_csv(e98_map_p, sep="\t", index=False)
print(f"Mapped {len(e2s)}/{len(e98.index)} GSE98588 ENSG genes -> HGNC symbols")

e98_m = e98.loc[[g for g in e98.index if g in e2s]].copy()
e98_m["__sym__"] = [e2s[g] for g in e98_m.index]
e98_gene = e98_m.groupby("__sym__").mean()

# Match GSE98588 sample titles to Chapuy tableS1 (C1-C5, Wright LymphGen, MYD88.L265P, CNS/Testis!)
chap_t1 = t1[t1["Cohort"] == "Chapuy et al."].copy()
# Build flexible lookup: ID, MatchID, normalized hyphen/underscore, prefix without _NULLPAIR
chap_lookup = {}
for _, r in chap_t1.iterrows():
    for k in [str(r["ID"]), str(r["MatchID"]), str(r["ID"]).replace("_NULLPAIR", ""), str(r["MatchID"]).replace("-", "_")]:
        chap_lookup[k.upper()] = r

meta98_rows = []
for gsm_id, ttl in zip(gsms98, titles98):
    k1 = ttl.upper()
    k2 = ttl.replace("-", "_").upper()
    rec = chap_lookup.get(k1)
    if rec is None:
        rec = chap_lookup.get(k2)
    if rec is not None:
        cid = rec["ID"]
        myd_l265p = int(t1_idx.loc[cid, "mut_MYD88.L265P"]) if cid in t1_idx.index else 0
        cd79b = int(t1_idx.loc[cid, "mut_CD79B"]) if cid in t1_idx.index else 0
        prdm1 = int(t1_idx.loc[cid, "mut_PRDM1"]) if cid in t1_idx.index else 0
        cns = rec.get("ob24z (CNS involvment)", np.nan)
        testis = rec.get("hodz (Testicular invovlement)", np.nan)
        orig_c = rec.get("OriginalCluster [chapuy et al Nature Med 2018]", np.nan)
        pred_c = rec.get("PredictedCluster", np.nan)
        clust = f"C{int(orig_c)}" if pd.notna(orig_c) else (f"C{int(pred_c)}" if pd.notna(pred_c) else "C_NA")
        lg_c = simplify_lg(str(rec["LymphGen_Wright"]))
        meta98_rows.append({
            "gsm": gsm_id, "gse": "GSE98588", "title": ttl, "chapuy_id": cid,
            "COO": rec["COO"], "DLBclass": clust, "LG_clean": lg_c,
            "MYD88_L265P": myd_l265p, "CD79B": cd79b, "PRDM1": prdm1,
            "CNS": cns, "Testis": testis,
            "label": f"DLBCL_{clust}"
        })
    else:
        meta98_rows.append({"gsm": gsm_id, "gse": "GSE98588", "title": ttl, "chapuy_id": "", "COO": "NA", "DLBclass": "Unmatched", "LG_clean": "Unmatched", "MYD88_L265P": 0, "CD79B": 0, "PRDM1": 0, "CNS": np.nan, "Testis": np.nan, "label": "DLBCL_Unmatched"})
meta98 = pd.DataFrame(meta98_rows).set_index("gsm")
print("GSE98588 matched Chapuy clusters:", meta98["DLBclass"].value_counts().to_dict())
print("GSE98588 matched Wright LymphGen:", meta98["LG_clean"].value_counts().to_dict())
print("GSE98588 MYD88.L265P+:", meta98["MYD88_L265P"].sum(), "| CNS+:", int((meta98["CNS"]==1).sum()), "| Testis+:", int((meta98["Testis"]==1).sum()))

# Test Extranodal Immune-Privileged (CNS/Testis) vs Nodal inside Chapuy C5/MCD (Within-MCD Homing Test!)
c5_98 = meta98[meta98["DLBclass"] == "C5"]
ip_ids = c5_98.index[(c5_98["CNS"] == 1) | (c5_98["Testis"] == 1)]
nonip_ids = c5_98.index[(c5_98["CNS"] == 0) & (c5_98["Testis"] == 0)]
print(f"  Chapuy C5/MCD Immune-Privileged Homing Check: CNS/Testis+ n={len(ip_ids)} vs Non-CNS/Testis n={len(nonip_ids)}")
if len(ip_ids) >= 3 and len(nonip_ids) >= 5:
    e98_z = e98_gene.sub(e98_gene.mean(axis=1), axis=0).div(e98_gene.std(axis=1, ddof=1).clip(lower=1e-6), axis=0)
    ip_rows = []
    for sk, sg in submodules.items():
        gs = [g for g in sg if g in e98_z.index]
        if len(gs) >= 3:
            sv = e98_z.loc[gs].mean(axis=0)
            m1, m2, g_e, pv, pt = hedges_g_tost(sv.loc[ip_ids], sv.loc[nonip_ids])
            ip_rows.append({"submodule": sk, "IP_CNS_Testis_mean": m1, "Nodal_C5_mean": m2, "hedges_g": g_e, "p_val": pv, "p_tost": pt})
    ip_df = pd.DataFrame(ip_rows).sort_values("p_val")
    print("  Chapuy C5/MCD CNS/Testis vs Non-IP Submodules:")
    print(ip_df.head(8).round(3).to_string(index=False))
    ip_df.to_csv(os.path.join(RES_W6, "Chapuy_C5_MCD_CNS_Testis_vs_Nodal.csv"), index=False)

# Harmonize GSE98588 (Chapuy Affy HG-U133 Plus 2.0) directly with our 6-study GPL570 WM + MZL Meta-Cohort!
gpl_expr = pd.read_pickle(os.path.join(PROC, "GPL570_meta_qn_genes.pkl"))
gpl_meta = pd.read_csv(os.path.join(PROC, "GPL570_meta_samples.csv"), index_col=0)
shared_g = sorted(set(gpl_expr.index) & set(e98_gene.index))
print(f"\nHarmonized Same-Platform Affymetrix Triad Matrix: shared genes={len(shared_g)}")
comb_raw = pd.concat([gpl_expr.loc[shared_g], e98_gene.loc[shared_g]], axis=1)
comb_qn = quantile_normalize(comb_raw)

# Build unified entity labels (including MYD88-High MZL, WM_CD19, WM_CD138, DLBCL_C5_MCD, DLBCL_C1_BN2, DLBCL_C3_EZB, DLBCL_MYD88L265P)
comb_meta = pd.concat([
    gpl_meta[["gse", "label"]],
    meta98[["gse", "label", "DLBclass", "LG_clean", "MYD88_L265P", "COO"]]
], axis=0)

# Re-tag MYD88-High MZL in the unified GPL570 cohort
mzl_mask = comb_meta["label"].isin(["SMZL", "MALT_MultiSite", "MALT_Lung", "MALT_Gastric_Small"])
comb_z = comb_qn.sub(comb_qn.mean(axis=1), axis=0).div(comb_qn.std(axis=1, ddof=1).clip(lower=1e-6), axis=0)
myd_sig = [g for g in ["MYD88","IRAK1","IRAK4","BTK","HCK","NFKBIZ","NFKB1","BCL2","PIM1","TRAF6"] if g in comb_z.index]
comb_meta["MYD88_score"] = comb_z.loc[myd_sig].mean(axis=0)
q67_m = comb_meta.loc[mzl_mask, "MYD88_score"].quantile(0.67)
comb_meta["triad_group"] = comb_meta["label"].copy()
comb_meta.loc[mzl_mask & (comb_meta["MYD88_score"] >= q67_m), "triad_group"] = "MZL_MYD88_High"
comb_meta.loc[mzl_mask & (comb_meta["MYD88_score"] < q67_m), "triad_group"] = "MZL_MYD88_LowMid"
comb_meta.loc[(comb_meta["gse"] == "GSE98588") & (comb_meta["DLBclass"] == "C5"), "triad_group"] = "DLBCL_C5_MCD"
comb_meta.loc[(comb_meta["gse"] == "GSE98588") & (comb_meta["DLBclass"] == "C1"), "triad_group"] = "DLBCL_C1_BN2"
comb_meta.loc[(comb_meta["gse"] == "GSE98588") & (comb_meta["DLBclass"] == "C3"), "triad_group"] = "DLBCL_C3_EZB"
comb_meta.loc[(comb_meta["gse"] == "GSE98588") & (comb_meta["DLBclass"] == "C2"), "triad_group"] = "DLBCL_C2_A53"
comb_meta.loc[(comb_meta["gse"] == "GSE98588") & (comb_meta["DLBclass"] == "C4"), "triad_group"] = "DLBCL_C4_ST2"

# Also check GSE25638's 12 SMZL and 26 DLBCL!
print("Triad Group Sizes (Same-Platform Affymetrix HG-U133 Plus 2.0):")
print(comb_meta["triad_group"].value_counts().head(14))

# Compute 16 Submodule scores across the Same-Platform Triad!
triad_sub = pd.DataFrame(index=comb_meta.index)
for sk, sg in submodules.items():
    gs = [g for g in sg if g in comb_z.index]
    if len(gs) >= 3:
        triad_sub[sk] = comb_z.loc[gs].mean(axis=0)
triad_sub["triad_group"] = comb_meta["triad_group"]

focus_groups = ["Normal_B_Tonsil_PB", "Normal_B_BM", "MZL_MYD88_High", "WM_CD19", "WM_CD138", "DLBCL_C5_MCD", "DLBCL_C1_BN2", "DLBCL_C3_EZB", "DLBCL_C2_A53", "DLBCL_C4_ST2"]
triad_means = triad_sub[triad_sub["triad_group"].isin(focus_groups)].groupby("triad_group").mean().loc[[g for g in focus_groups if g in set(triad_sub["triad_group"])]]
print("\n=== Same-Platform Affymetrix 5-Module Triad Landscape (Z-scores) ===")
print(triad_means.round(3).to_string())
triad_means.to_csv(os.path.join(RES_W6, "Affy_Triad_5Module_Means_WM_MZL_MCD_BN2_EZB.csv"))

# Submodule TOST Equivalence & Divergence:
#   (1) DLBCL_C5_MCD vs WM_CD19+
#   (2) DLBCL_C5_MCD vs MZL_MYD88_High
#   (3) DLBCL_MYD88_L265P+ (n=20+ in Chapuy!) vs WM_CD19+
c5_g_ids = comb_meta.index[comb_meta["triad_group"] == "DLBCL_C5_MCD"]
c1_g_ids = comb_meta.index[comb_meta["triad_group"] == "DLBCL_C1_BN2"]
c3_g_ids = comb_meta.index[comb_meta["triad_group"] == "DLBCL_C3_EZB"]
wm19_ids = comb_meta.index[comb_meta["triad_group"] == "WM_CD19"]
wm138_ids = comb_meta.index[comb_meta["triad_group"] == "WM_CD138"]
mzl_hi_ids = comb_meta.index[comb_meta["triad_group"] == "MZL_MYD88_High"]
dlbcl_l265p_ids = comb_meta.index[(comb_meta["gse"] == "GSE98588") & (comb_meta["MYD88_L265P"] == 1)]
print(f"\nSame-Platform Direct Contrasts: WM_CD19(n={len(wm19_ids)}), MZL_MYD88Hi(n={len(mzl_hi_ids)}), DLBCL_C5_MCD(n={len(c5_g_ids)}), DLBCL_MYD88_L265P+(n={len(dlbcl_l265p_ids)}), DLBCL_C1_BN2(n={len(c1_g_ids)}), DLBCL_C3_EZB(n={len(c3_g_ids)})")

tost_tri_rows = []
for sk in [c for c in triad_sub.columns if c != "triad_group"]:
    _, _, g_wm, p_wm, pt_wm = hedges_g_tost(triad_sub.loc[c5_g_ids, sk], triad_sub.loc[wm19_ids, sk])
    _, _, g_mz, p_mz, pt_mz = hedges_g_tost(triad_sub.loc[c5_g_ids, sk], triad_sub.loc[mzl_hi_ids, sk])
    _, _, g_l2_wm, p_l2_wm, pt_l2_wm = hedges_g_tost(triad_sub.loc[dlbcl_l265p_ids, sk], triad_sub.loc[wm19_ids, sk])
    _, _, g_c1_mz, p_c1_mz, pt_c1_mz = hedges_g_tost(triad_sub.loc[c1_g_ids, sk], triad_sub.loc[mzl_hi_ids, sk])
    tost_tri_rows.append({
        "submodule": sk,
        "g_C5MCD_vs_WM19": g_wm, "p_C5MCD_vs_WM19": p_wm, "pTOST_C5MCD_vs_WM19": pt_wm,
        "g_C5MCD_vs_MZLHi": g_mz, "p_C5MCD_vs_MZLHi": p_mz, "pTOST_C5MCD_vs_MZLHi": pt_mz,
        "g_DLBCL_L265P_vs_WM19": g_l2_wm, "pTOST_L265P_vs_WM19": pt_l2_wm,
        "g_C1BN2_vs_MZLHi": g_c1_mz, "pTOST_C1BN2_vs_MZLHi": pt_c1_mz,
    })
tost_tri = pd.DataFrame(tost_tri_rows)
tost_tri["fdr_C5MCD_vs_WM19"] = multipletests(tost_tri["p_C5MCD_vs_WM19"], method="fdr_bh")[1]
tost_tri["fdr_C5MCD_vs_MZLHi"] = multipletests(tost_tri["p_C5MCD_vs_MZLHi"], method="fdr_bh")[1]
print("\n=== Same-Platform Submodule TOST: C5/MCD-DLBCL vs WM_CD19+ & vs MYD88-High MZL ===")
print(tost_tri[["submodule","g_C5MCD_vs_WM19","fdr_C5MCD_vs_WM19","pTOST_C5MCD_vs_WM19","g_C5MCD_vs_MZLHi","fdr_C5MCD_vs_MZLHi","pTOST_C5MCD_vs_MZLHi","g_DLBCL_L265P_vs_WM19"]].round(3).to_string(index=False))
tost_tri.to_csv(os.path.join(RES_W6, "Affy_Triad_TOST_C5MCD_vs_WM19_and_MZLHi.csv"), index=False)

# Same-Platform PROGENy Triad (anchored to Normal B!)
norm_b_ids = comb_meta.index[comb_meta["triad_group"].isin(["Normal_B_BM", "Normal_B_Tonsil_PB"])]
t_affy = pd.DataFrame({
    "WM_CD19_vs_NormB": tvec_df(comb_qn, wm19_ids, norm_b_ids),
    "WM_CD138_vs_NormB": tvec_df(comb_qn, wm138_ids, norm_b_ids),
    "MZL_MYD88Hi_vs_NormB": tvec_df(comb_qn, mzl_hi_ids, norm_b_ids),
    "DLBCL_C5_MCD_vs_NormB": tvec_df(comb_qn, c5_g_ids, norm_b_ids),
    "DLBCL_MYD88L265P_vs_NormB": tvec_df(comb_qn, dlbcl_l265p_ids, norm_b_ids),
    "DLBCL_C1_BN2_vs_NormB": tvec_df(comb_qn, c1_g_ids, norm_b_ids),
    "DLBCL_C3_EZB_vs_NormB": tvec_df(comb_qn, c3_g_ids, norm_b_ids),
    "C5_MCD_vs_WM_CD19": tvec_df(comb_qn, c5_g_ids, wm19_ids),
    "C5_MCD_vs_MZL_MYD88Hi": tvec_df(comb_qn, c5_g_ids, mzl_hi_ids),
}).T
prog_affy, _ = dc.mt.ulm(data=t_affy, net=progeny)
print("\n=== Same-Platform Affymetrix PROGENy Triad (Anchored to Normal B!) ===")
print(prog_affy.round(2).to_string())
prog_affy.to_csv(os.path.join(RES_W6, "Affy_Triad_PROGENy_WM_MZL_MCD_BN2_EZB.csv"))

# Same-Platform Leak-Free Homing Ablation: C5/MCD vs WM_CD19+ AND C5/MCD vs MYD88-High MZL!
print("\n=== Same-Platform Homing Ablation & Variance Partitioning: C5/MCD vs WM_CD19+ & vs MZL_MYD88Hi ===")
ab_c5_wm, vp_c5_wm = run_ablation_suite(comb_qn[list(c5_g_ids) + list(wm19_ids)].T, np.array([1]*len(c5_g_ids) + [0]*len(wm19_ids)), "Affy_C5MCD_vs_WM19", n_perm=200)
ab_c5_mz, vp_c5_mz = run_ablation_suite(comb_qn[list(c5_g_ids) + list(mzl_hi_ids)].T, np.array([1]*len(c5_g_ids) + [0]*len(mzl_hi_ids)), "Affy_C5MCD_vs_MZLHi", n_perm=200)

# ==============================================================================
# 4. WP5 HOMING-INDEPENDENT WM-vs-MZL CLASSIFIER PROJECTION ONTO ALL DLBCL SUBTYPES!
#    Where do MCD/C5, BN2/C1, EZB/C3, ST2/C4, A53/C2, N1, and Ocular DLBCL project?
# ==============================================================================
print("\n=== 4. Projecting DLBCL Genetic Subtypes onto WP5 Homing-Independent WM-vs-MZL Classifier ===", flush=True)
# Re-fit our exact WP5 non-homing classifier on GPL570 Discovery (GSE171739 WM_CD19 vs GSE25638+GSE35348 MZL)
# using genes shared across GPL570 + GSE98588 + Schmitz562 + GSE171059!
c_cols_all = [g for g in modules["Module_C_Diff_Identity_UPR"] + modules["Module_A_Core_MYD88_Driver"] + modules["Module_D_Bypass_Signaling_Metabolism"]
              if g in comb_qn.index and g in sch_X.index]
c_cols_all = sorted(set(c_cols_all))

tr_ids = comb_meta.index[
    ((comb_meta["gse"] == "GSE171739") & (comb_meta["label"] == "WM_CD19")) |
    (comb_meta["gse"].isin(["GSE25638", "GSE35348"]) & comb_meta["label"].isin(["MALT_MultiSite", "SMZL"]))
]
y_tr = (comb_meta.loc[tr_ids, "label"] == "WM_CD19").astype(int).values
X_tr = comb_qn.loc[c_cols_all, tr_ids].T
X_tr = X_tr.sub(X_tr.mean(axis=1), axis=0).div(X_tr.std(axis=1), axis=0)
clf_wp5 = LogisticRegression(l1_ratio=1.0, solver="liblinear", C=0.5, class_weight="balanced", random_state=42).fit(X_tr.values, y_tr)

def score_matrix(mat_gxs, labels_series, cohort_tag):
    Xm = mat_gxs.loc[c_cols_all].T
    Xm = Xm.sub(Xm.mean(axis=1), axis=0).div(Xm.std(axis=1), axis=0)
    probs = clf_wp5.predict_proba(Xm.values)[:, 1]
    out = pd.DataFrame({"cohort": cohort_tag, "group": labels_series.values, "P_WM_like": probs}, index=Xm.index)
    return out

proj_parts = []
# 1. Held-out WM & MZL benchmarks (Affy)
ho_ids = comb_meta.index[comb_meta["gse"].isin(["GSE9656", "GSE13314", "GSE39577"]) & comb_meta["label"].isin(["WM_CD138", "MALT_Lung", "MALT_Gastric_Small"])]
proj_parts.append(score_matrix(comb_qn[ho_ids], comb_meta.loc[ho_ids, "label"], "Affy_HeldOut_WM_MZL"))
# 2. Chapuy GSE98588 C1-C5 DLBCL (Affy)
ch_ids = meta98.index[meta98["DLBclass"].isin(["C1","C2","C3","C4","C5"])]
proj_parts.append(score_matrix(comb_qn[ch_ids], "Chapuy_" + meta98.loc[ch_ids, "DLBclass"], "Chapuy_GSE98588_Affy"))
# 3. Schmitz 562 DLBCL by Wright LymphGen (RNA-seq)
proj_parts.append(score_matrix(sch_X, "Schmitz_" + sch_meta["LG_clean"], "Schmitz_RNAseq_LymphGen"))
# 4. Also score Schmitz by exact MYD88.L265P status!
myd_lbl = np.where(sch_meta["mut_MYD88.L265P"] == 1, "Schmitz_MYD88_L265P+",
          np.where(sch_meta["mut_MYD88.OTHER"] == 1, "Schmitz_MYD88_OTHER+", "Schmitz_MYD88_WT"))
proj_parts.append(score_matrix(sch_X, pd.Series(myd_lbl, index=sch_meta.index), "Schmitz_RNAseq_MYD88"))

# 5. Also score GSE171059 7 Ocular Adnexal DLBCLs + 21 OAMLs (Same-Organ Ocular benchmark!)
try:
    import openpyxl
    wb = openpyxl.load_workbook(os.path.join(RAW, "GSE171059_20210323_rawcount.xlsx"), read_only=True, data_only=True)
    ws = wb.active
    rit = ws.iter_rows(values_only=True)
    hd = list(next(rit))
    si = hd.index("Symbol")
    cidx = [i for i, c in enumerate(hd) if isinstance(c, str) and (c.startswith("L_M_") or c.startswith("L_DB_"))]
    scols = [hd[i] for i in cidx]
    dd = {}
    cset = set(c_cols_all)
    for row in rit:
        sym = str(row[si]).strip() if row[si] is not None else ""
        if sym in cset:
            v = np.array([float(row[i]) if row[i] is not None else 0.0 for i in cidx], dtype=float)
            dd[sym] = dd[sym] + v if sym in dd else v
    wb.close()
    o_df = pd.DataFrame.from_dict(dd, orient="index", columns=scols).reindex(c_cols_all).fillna(0.0)
    o_log = np.log2(o_df + 1.0)
    o_lbl = pd.Series(["GSE171059_Ocular_DLBCL" if c.startswith("L_DB_") else "GSE171059_OAML" for c in scols], index=scols)
    proj_parts.append(score_matrix(o_log, o_lbl, "GSE171059_Ocular"))
except Exception as ex_o:
    print("  NOTE GSE171059 projection skipped:", ex_o)

proj_all = pd.concat(proj_parts, axis=0)
proj_sum = proj_all.groupby(["cohort", "group"])["P_WM_like"].agg(["count", "mean", "median", "std"]).reset_index()
print(proj_sum.round(3).to_string(index=False))
proj_all.to_csv(os.path.join(RES_W6, "WP5_WM_vs_MZL_Projection_on_DLBCL_Subtypes.csv"))
proj_sum.to_csv(os.path.join(RES_W6, "WP5_WM_vs_MZL_Projection_Summary.csv"), index=False)

# Statistical test inside Schmitz RNA-seq: Is MCD significantly more WM-like than BN2, EZB, ST2?
p_mcd = proj_all.loc[proj_all["group"] == "Schmitz_MCD", "P_WM_like"].values
p_bn2 = proj_all.loc[proj_all["group"] == "Schmitz_BN2", "P_WM_like"].values
p_ezb = proj_all.loc[proj_all["group"] == "Schmitz_EZB", "P_WM_like"].values
p_l265 = proj_all.loc[proj_all["group"] == "Schmitz_MYD88_L265P+", "P_WM_like"].values
p_wt = proj_all.loc[proj_all["group"] == "Schmitz_MYD88_WT", "P_WM_like"].values
print(f"  Mann-Whitney P(WM-like) inside Schmitz DLBCL:")
print(f"    MCD ({p_mcd.mean():.3f}) vs BN2 ({p_bn2.mean():.3f}): p = {stats.mannwhitneyu(p_mcd, p_bn2).pvalue:.2e}")
print(f"    MCD ({p_mcd.mean():.3f}) vs EZB ({p_ezb.mean():.3f}): p = {stats.mannwhitneyu(p_mcd, p_ezb).pvalue:.2e}")
print(f"    MYD88_L265P+ ({p_l265.mean():.3f}) vs MYD88_WT ({p_wt.mean():.3f}): p = {stats.mannwhitneyu(p_l265, p_wt).pvalue:.2e}")

# ==============================================================================
# 5. PLOT FIGURE 7 & FIGURE 8 (PUBLICATION-GRADE, VISUALIZED & CHECKED!)
# ==============================================================================
# --- FIGURE 7: WM vs MZL vs MCD-DLBCL Triad (PROGENy, CollecTRI TFs, 5-Module Landscape, Homing Ablation) ---
fig, axes = plt.subplots(2, 2, figsize=(16, 12), dpi=220)

# Panel A: Same-Platform Affy PROGENy Triad Heatmap
ax = axes[0, 0]
p_show = prog_affy.loc[["WM_CD19_vs_NormB", "WM_CD138_vs_NormB", "MZL_MYD88Hi_vs_NormB", "DLBCL_C5_MCD_vs_NormB", "DLBCL_MYD88L265P_vs_NormB", "DLBCL_C1_BN2_vs_NormB", "DLBCL_C3_EZB_vs_NormB"]]
sns.heatmap(p_show.T, cmap="RdBu_r", center=0, annot=True, fmt=".1f", ax=ax, cbar_kws={"label": "PROGENy Activity (ULM)"})
ax.set_title("A. Same-Platform PROGENy Triad: WM vs MZL vs DLBCL Subtypes")
ax.tick_params(axis="x", rotation=26, labelsize=8)

# Panel B: CollecTRI Master TF Heatmap across Bulk WM, MALT, and Schmitz DLBCL Subtypes
ax = axes[0, 1]
if tf_triad is not None:
    tf_rows_plot = [r for r in ["WM_vs_HDBM", "OAML_vs_NormOcular", "OrbMALT_vs_IgG4ROD", "DLBCL_MCD_vs_EZB", "DLBCL_MYD88L265P_vs_WT", "DLBCL_BN2_vs_EZB", "DLBCL_MCD_vs_BN2"] if r in tf_triad.index]
    tf_cols_plot = [t for t in ["NFKB1","RELA","IRF4","PRDM1","XBP1","ATF4","ATF6","STAT3","MYC","E2F1","PAX5","EBF1","SPIB","BACH2","BCL6","FOXO1","KLF2","TP53"] if t in tf_triad.columns]
    sns.heatmap(tf_triad.loc[tf_rows_plot, tf_cols_plot].T, cmap="RdBu_r", center=0, annot=True, fmt=".1f", ax=ax, cbar_kws={"label": "CollecTRI TF Activity (ULM)"})
    ax.set_title("B. Master TF Regulon Convergence & Divergence (CollecTRI)")
    ax.tick_params(axis="x", rotation=26, labelsize=8)

# Panel C: Same-Platform 5-Module Triad Heatmap (WM vs MZL vs C5/MCD vs C1/BN2 vs C3/EZB)
ax = axes[1, 0]
grp_plot = ["MZL_MYD88_High", "WM_CD19", "WM_CD138", "DLBCL_C5_MCD", "DLBCL_C1_BN2", "DLBCL_C3_EZB"]
sns.heatmap(triad_means.loc[grp_plot].T, cmap="RdBu_r", center=0, annot=True, fmt=".2f", ax=ax, cbar_kws={"label": "Mean Submodule Z-Score"})
ax.set_title("C. 5-Module Transcriptomic Architecture Across the MYD88 Triad")
ax.tick_params(axis="x", rotation=22, labelsize=8.5)
ax.tick_params(axis="y", labelsize=8)

# Panel D: Leak-Free Homing Ablation & Single-Module R^2 Comparison (C5/MCD vs WM_CD19+, C5/MCD vs MZL_Hi, MCD vs BN2)
ax = axes[1, 1]
cond_keys = ["0_Full_2000", "2_HardAblate_Homing_Extended", "6_Only_Homing_Strict", "8_Only_Diff_UPR_ModC", "9_Only_Core_Driver_ModA", "10_Only_Bypass_Prolif_ModD"]
cond_lbls = ["Full 2000", "No Homing\n(Hard Abl)", "Only Homing\n(Strict B)", "Only Diff/UPR\n(Mod C)", "Only Drivers\n(Mod A)", "Only Prolif/\nBypass (Mod D)"]
r2_c5wm = [ab_c5_wm.set_index("condition").loc[k, "PERMANOVA_R2"]*100 for k in cond_keys]
r2_c5mz = [ab_c5_mz.set_index("condition").loc[k, "PERMANOVA_R2"]*100 for k in cond_keys]
r2_mb   = [ab_mb.set_index("condition").loc[k, "PERMANOVA_R2"]*100 for k in cond_keys]
x = np.arange(len(cond_keys))
w = 0.26
ax.bar(x - w, r2_c5wm, width=w, color="#8e44ad", edgecolor="black", label=f"C5/MCD vs WM_CD19 (Z_B={vp_c5_wm['perm_Z_B']:.1f})")
ax.bar(x,     r2_c5mz, width=w, color="#2980b9", edgecolor="black", label=f"C5/MCD vs MZL_Hi (Z_B={vp_c5_mz['perm_Z_B']:.1f})")
ax.bar(x + w, r2_mb,   width=w, color="#e67e22", edgecolor="black", label=f"MCD vs BN2 DLBCL (Z_B={vp_mb['perm_Z_B']:.1f})")
ax.set_xticks(x); ax.set_xticklabels(cond_lbls, fontsize=8)
ax.set_ylabel("PERMANOVA R² Explained (%)")
ax.set_title("D. Homing Ablation & Module Dominance Across Triad Contrasts")
ax.legend(fontsize=8, loc="upper right")

plt.tight_layout()
f7 = os.path.join(FIGS, "Fig7_MCD_DLBCL_vs_WM_vs_MZL_Triad_Drivers_Homing.png")
plt.savefig(f7, dpi=220); plt.close()
print(f"\nSaved figure -> {f7}")

# --- FIGURE 8: MCD Internal Mechanisms (Schmitz LymphGen Submodules, PRDM1-MUT Human KO, WP5 Projection, Survival) ---
fig, axes = plt.subplots(2, 2, figsize=(16, 11.5), dpi=220)

# Panel A: Schmitz 562 RNA-seq 5-Module Profile across ALL Wright LymphGen Genetic Subtypes
ax = axes[0, 0]
lg_order = [x for x in ["MCD", "MCD_Composite", "BN2", "N1", "A53", "ST2", "EZB", "Other"] if x in lg_means.index]
sns.heatmap(lg_means.loc[lg_order].T, cmap="RdBu_r", center=0, annot=True, fmt=".2f", ax=ax, cbar_kws={"label": "Mean Z-Score (Schmitz RNA-seq)"})
ax.set_title("A. Schmitz-2018 RNA-seq (n=409): 5-Module Landscape by LymphGen")
ax.tick_params(axis="x", rotation=24, labelsize=8.5)
ax.tick_params(axis="y", labelsize=8)

# Panel B: Natural Human PRDM1 Knock-out inside MCD/MYD88.L265P+ DLBCL!
ax = axes[0, 1]
top_p = pd.concat([prdm1_df.head(10), prdm1_df.tail(10)]).drop_duplicates("gene")
cols_p = ["#2980b9" if v > 0 else "#e74c3c" for v in top_p["hedges_g"]]
yp = np.arange(len(top_p))
ax.barh(yp, top_p["hedges_g"], color=cols_p, edgecolor="black", linewidth=0.5)
for i, (_, r) in enumerate(top_p.iterrows()):
    if r["p_val"] < 0.05:
        off = 0.03 if r["hedges_g"] > 0 else -0.07
        ax.text(r["hedges_g"] + off, i, "*", va="center", fontsize=11, fontweight="bold")
ax.set_yticks(yp); ax.set_yticklabels(top_p["gene"], fontsize=8.5)
ax.axvline(0, color="black", lw=0.8)
ax.set_xlabel("Hedges' g (PRDM1-MUT minus PRDM1-WT inside MCD/MYD88 L265P+ DLBCL)")
ax.set_title(f"B. Natural Human PRDM1 Loss in MCD/MYD88 L265P+ DLBCL\n(PRDM1-MUT n={len(prdm1_mut_ids)} vs WT n={len(prdm1_wt_ids)}; *p<0.05)")

# Panel C: WP5 Homing-Independent WM-vs-MZL Classifier Projection onto DLBCL Subtypes!
ax = axes[1, 0]
order_proj = [
    "WM_CD138", "MALT_Lung", "MALT_Gastric_Small",
    "Chapuy_C5", "Chapuy_C1", "Chapuy_C3",
    "Schmitz_MCD", "Schmitz_BN2", "Schmitz_N1", "Schmitz_EZB", "Schmitz_ST2",
    "GSE171059_Ocular_DLBCL", "GSE171059_OAML"
]
p_sub = proj_all[proj_all["group"].isin(order_proj)].copy()
p_order_present = [g for g in order_proj if g in set(p_sub["group"])]
pal = []
for g in p_order_present:
    if "WM" in g: pal.append("#8e44ad")
    elif "MCD" in g or "C5" in g or "Ocular_DLBCL" in g: pal.append("#e74c3c")
    elif "BN2" in g or "C1" in g: pal.append("#f39c12")
    elif "EZB" in g or "C3" in g or "ST2" in g: pal.append("#95a5a6")
    else: pal.append("#2980b9")
sns.boxplot(data=p_sub, y="group", x="P_WM_like", order=p_order_present, palette=pal, fliersize=2.5, ax=ax)
ax.axvline(0.5, color="black", ls="--", lw=1)
ax.set_xlabel("WP5 Homing-Independent Classifier Score: P(WM-like) vs P(MZL-like)")
ax.set_ylabel("")
ax.set_title("C. Projection of DLBCL Subtypes onto Homing-Independent WM-vs-MZL Axis")
ax.tick_params(axis="y", labelsize=8)

# Panel D: Clinical Outcome (PFS) Association of 5 Modules inside C5/MCD DLBCL
ax = axes[1, 1]
s_plot = surv_df.sort_values("PFS_diff")
cols_s = ["#e74c3c" if v > 0 else "#27ae60" for v in s_plot["PFS_diff"]]
ys = np.arange(len(s_plot))
ax.barh(ys, s_plot["PFS_diff"], color=cols_s, edgecolor="black", linewidth=0.5)
for i, (_, r) in enumerate(s_plot.iterrows()):
    if r["PFS_p"] < 0.05:
        off = 0.015 if r["PFS_diff"] > 0 else -0.025
        ax.text(r["PFS_diff"] + off, i, f"p={r['PFS_p']:.3f}", va="center", ha="left" if r["PFS_diff"]>0 else "right", fontsize=7.5, fontweight="bold")
ax.set_yticks(ys); ax.set_yticklabels(s_plot["submodule"], fontsize=8)
ax.axvline(0, color="black", lw=0.8)
ax.set_xlabel("Submodule Shift in Progressed vs Non-Progressed C5/MCD DLBCL")
ax.set_title(f"D. PFS Association of 5 Modules Inside C5/MCD DLBCL (n={len(c5_ids)})")

plt.tight_layout()
f8 = os.path.join(FIGS, "Fig8_MCD_Internal_MYD88L265P_PRDM1_Projection_Survival.png")
plt.savefig(f8, dpi=220); plt.close()
print(f"Saved figure -> {f8}")
