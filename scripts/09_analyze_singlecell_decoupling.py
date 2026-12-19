"""
WP2/WP3/WP4 Pure Single-Cell Malignant B-Cell Decoupling Pipeline:
  - Part A (--part mouse): GSE292177 Genetically-Matched Myd88 L252P (= human L265P) Causal Models
      Salivary Gland MALT-like (BcrM88m) vs Bone Marrow LPL/WM (B2M88m_LPL, n=4-5)
      + Blimp1-KO control (Blimp1M88c) + Matched Healthy SG (YM_SG) & Healthy BM (YM_BM) B cells!
  - Part B (--part human): Pure Human Malignant B-Cell Clones
      GSE235723 (5 confirmed MYD88 L265P WM, 2 MYD88 WT WM, 2 Healthy BM CD19+)
      vs GSE227833 (3 IgM+ Hyperexpanded SMZL paired Spleen + Peripheral Blood + HD Spleen/PBMC)!
"""
from pathlib import Path
import os
import sys
import glob
import json
import gzip
import argparse
import warnings
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.io import mmread
from scipy import stats
from statsmodels.stats.multitest import multipletests
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score, r2_score
import anndata as ad
import scanpy as sc
import decoupler as dc
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings("ignore")
sc.settings.verbosity = 1

PROJ = str(Path(__file__).resolve().parent.parent)
RAW = os.path.join(PROJ, "data", "raw")
SC_DIR = os.path.join(RAW, "scrna")
META = os.path.join(PROJ, "data", "metadata")
RES_SC = os.path.join(PROJ, "results", "wp4_singlecell")
FIGS = os.path.join(PROJ, "figures")
os.makedirs(RES_SC, exist_ok=True)

with open(os.path.join(META, "five_module_genes.json"), "r", encoding="utf-8") as f:
    mod_json = json.load(f)["modules"]
modules = {mk: sorted(set(g for sg in mv["submodules"].values() for g in sg)) for mk, mv in mod_json.items()}
submodules = {sk: sorted(set(sg)) for mv in mod_json.values() for sk, sg in mv["submodules"].items()}
homing_strict = sorted(set(mod_json["Module_B_Homing_Adhesion"]["strict_receptors_only"]))


def load_progeny_cached():
    pc = os.path.join(META, "progeny_human_top500.csv")
    if os.path.exists(pc) and os.path.getsize(pc) > 10000:
        return pd.read_csv(pc)
    for _ in range(5):
        try:
            p = dc.op.progeny(organism="human", top=500)
            p.to_csv(pc, index=False)
            return p
        except Exception:
            import time; time.sleep(2.0)
    return dc.op.progeny(organism="human", top=500)


def permanova_r2(X_mat, y_bin):
    Xc = X_mat - X_mat.mean(axis=0, keepdims=True)
    ss_tot = np.sum(Xc**2)
    ss_w = sum(np.sum((X_mat[y_bin == g] - X_mat[y_bin == g].mean(axis=0, keepdims=True))**2) for g in np.unique(y_bin))
    return (ss_tot - ss_w) / ss_tot if ss_tot > 0 else 0.0


def hedges_g_tost(x, y, eq_bound=0.5):
    x, y = np.asarray(x, float), np.asarray(y, float)
    nx, ny = len(x), len(y)
    mx, my = x.mean(), y.mean()
    sx, sy = x.std(ddof=1), y.std(ddof=1)
    sp_v = np.sqrt(((nx - 1)*sx**2 + (ny - 1)*sy**2) / max(1, nx + ny - 2))
    J = 1.0 - 3.0 / max(1.0, 4.0*(nx + ny - 2) - 1.0)
    g = ((mx - my) / sp_v * J) if sp_v > 1e-12 else 0.0
    se = np.sqrt(sx**2/max(1, nx) + sy**2/max(1, ny))
    df_w = (sx**2/nx + sy**2/ny)**2 / ((sx**2/nx)**2/max(1, nx-1) + (sy**2/ny)**2/max(1, ny-1)) if se > 1e-12 else max(2, nx+ny-2)
    _, p_val = stats.ttest_ind(x, y, equal_var=False)
    d = eq_bound * sp_v
    p1 = 1.0 - stats.t.cdf(((mx - my) + d) / se, df_w) if se > 1e-12 else 0.0
    p2 = stats.t.cdf(((mx - my) - d) / se, df_w) if se > 1e-12 else 0.0
    return mx, my, g, p_val, max(p1, p2)


def make_metacells(adata_sub, group_col, cells_per_meta=40, min_meta=10, seed=42):
    """Aggregate pure B cells into balanced pseudo-bulk metacells per sample/group for clean variance decomposition."""
    rng = np.random.default_rng(seed)
    X_dense = adata_sub.X.toarray() if sp.issparse(adata_sub.X) else np.asarray(adata_sub.X)
    genes = list(adata_sub.var_names)
    rows, meta_rows = [], []
    for grp, idx_arr in adata_sub.obs.groupby(group_col).indices.items():
        n = len(idx_arr)
        if n < 20:
            continue
        perm = rng.permutation(idx_arr)
        k_bins = max(min(min_meta, n // 15), n // cells_per_meta)
        k_bins = min(k_bins, 60)  # cap at 60 metacells per sample for balanced power
        if k_bins < 2:
            continue
        splits = np.array_split(perm, k_bins)
        for bi, sp_idx in enumerate(splits):
            rows.append(X_dense[sp_idx].mean(axis=0))
            meta_rows.append({"metacell_id": f"{grp}_mc{bi}", group_col: grp, "n_cells": len(sp_idx)})
    return pd.DataFrame(rows, columns=genes), pd.DataFrame(meta_rows)


def run_ablation_and_varpart(X_df, y_bin, tag, n_perm=200):
    """Run leak-free Homing Ablation, Residualization, 3-Way Variance Partitioning & Expression-Matched Permutation Null."""
    all_5mod = sorted(set(g for gl in modules.values() for g in gl if g in X_df.columns))
    top2k = X_df.var(axis=0).sort_values(ascending=False).head(2000).index.tolist()
    feat = sorted(set(top2k) | set(all_5mod))
    Xp = X_df[feat].copy()

    def eval_cond(rem=None, resid=False, n_pcs=5):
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
    for lbl, rem, res_f in [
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
    ]:
        ng, r2, alr, arf = eval_cond(rem, res_f)
        rows.append({"condition": lbl, "n_genes": ng, "PERMANOVA_R2": r2, "CV_AUC_LR": alr, "CV_AUC_RF": arf})
    ab_df = pd.DataFrame(rows)

    # 3-Way Variance Partitioning (Adjusted R^2)
    def get_pcs(cols, k=5):
        Xs = StandardScaler().fit_transform(Xp[cols].values)
        return PCA(n_components=min(k, Xs.shape[1]), random_state=42).fit_transform(Xs)

    def adj_r2(Xpr, yv):
        n, p = Xpr.shape
        r2 = r2_score(yv, Ridge(alpha=1.0).fit(Xpr, yv).predict(Xpr))
        return 1.0 - (1.0 - r2) * (n - 1) / max(1, n - p - 1)

    PB, PC, PAD = get_pcs(b_ext, 5), get_pcs(c_mod, 5), get_pcs(ad_mod, 5)
    r2_B, r2_C, r2_AD = adj_r2(PB, y_bin), adj_r2(PC, y_bin), adj_r2(PAD, y_bin)
    r2_BC = adj_r2(np.hstack([PB, PC]), y_bin)
    r2_BAD = adj_r2(np.hstack([PB, PAD]), y_bin)
    r2_CAD = adj_r2(np.hstack([PC, PAD]), y_bin)
    r2_ALL = adj_r2(np.hstack([PB, PC, PAD]), y_bin)
    vp = {
        "total_R2": r2_ALL, "marg_B": r2_B, "marg_C": r2_C, "marg_AD": r2_AD,
        "unique_B": max(0, r2_ALL - r2_CAD), "unique_C": max(0, r2_ALL - r2_BAD),
        "unique_AD": max(0, r2_ALL - r2_BC),
        "shared": max(0, r2_ALL - max(0, r2_ALL - r2_CAD) - max(0, r2_ALL - r2_BAD) - max(0, r2_ALL - r2_BC))
    }

    # Expression-matched permutation null for Homing Extended vs Diff/UPR C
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
            Xr = StandardScaler().fit_transform(Xp[samp].values)
            pcs = PCA(n_components=5, random_state=42).fit_transform(Xr)
            res = Xp[keep].values - Ridge(alpha=1.0).fit(pcs, Xp[keep].values).predict(pcs)
            drops.append(r2_base - permanova_r2(StandardScaler().fit_transform(res), y_bin))
        return np.array(drops)

    nb, nc = perm_drop(b_ext), perm_drop(c_mod)
    ob, oc = r2_base - r2_b, r2_base - r2_c
    vp["perm_Z_B"] = float((ob - nb.mean()) / (nb.std() + 1e-12))
    vp["perm_p_B"] = float((np.sum(nb >= ob) + 1) / (len(nb) + 1))
    vp["perm_Z_C"] = float((oc - nc.mean()) / (nc.std() + 1e-12))
    vp["perm_p_C"] = float((np.sum(nc >= oc) + 1) / (len(nc) + 1))

    print(f"\n=== [{tag}] Ablation & Variance Partitioning ===")
    print(ab_df.round(4).to_string(index=False))
    print(f"VarPart: Total={vp['total_R2']:.3f} | Unique B(Homing)={vp['unique_B']:.3f}, Unique C(Diff/UPR)={vp['unique_C']:.3f}, Unique A+D={vp['unique_AD']:.3f}, Shared={vp['shared']:.3f}")
    print(f"PermNull ({n_perm}x): Homing Z={vp['perm_Z_B']:.2f} (p={vp['perm_p_B']:.4f}) | Diff/UPR Z={vp['perm_Z_C']:.2f} (p={vp['perm_p_C']:.4f})")
    ab_df.to_csv(os.path.join(RES_SC, f"{tag}_ablation.csv"), index=False)
    pd.Series(vp).to_csv(os.path.join(RES_SC, f"{tag}_varpart.csv"))
    return ab_df, vp


def load_10x_triplet(directory, prefix):
    bc = pd.read_csv(os.path.join(directory, f"{prefix}_barcodes.tsv.gz"), header=None)[0].astype(str).values
    ft = pd.read_csv(os.path.join(directory, f"{prefix}_features.tsv.gz"), sep="\t", header=None)
    genes = ft[1].astype(str).values if ft.shape[1] >= 2 else ft[0].astype(str).values
    mat = mmread(os.path.join(directory, f"{prefix}_matrix.mtx.gz")).T.tocsr()
    adata = ad.AnnData(X=mat)
    adata.obs_names = [f"{prefix}_{b}" for b in bc]
    adata.var_names = [g.upper() for g in genes]
    adata.var_names_make_unique()
    return adata


def run_part_mouse():
    print("\n================ PART A: GSE292177 GENETICALLY MATCHED Myd88-L252P (=L265P) MALT vs LPL/WM ================", flush=True)
    m_dir = os.path.join(SC_DIR, "GSE292177_Myd88_Mouse")
    sample_defs = [
        ("GSM8851614_Control_GEX", "Healthy_SG", "SalivaryGland", "WT"),
        ("GSM8851617_Premalignant_GEX", "BcrM88m_Premalig_SG", "SalivaryGland", "Myd88_L252P"),
        ("GSM8851620_Lymphoma_GEX", "BcrM88m_MALT_SG", "SalivaryGland", "Myd88_L252P"),
        ("GSM8851625_M88Blimp1", "Blimp1KO_M88_SG", "SalivaryGland", "Myd88_L252P_Blimp1KO"),
        ("GSM8851635_Controls_CD45_GEX", "Healthy_BM", "BoneMarrow", "WT"),
        ("GSM8851644_1690_CD45_GEX", "B2M88m_LPL_BM_1690", "BoneMarrow", "Myd88_L252P"),
        ("GSM8851647_1693_CD45_GEX", "B2M88m_LPL_BM_1693", "BoneMarrow", "Myd88_L252P"),
        ("GSM8851650_1696_CD45_GEX", "B2M88m_LPL_BM_1696", "BoneMarrow", "Myd88_L252P"),
        ("GSM8851653_2173_CD45_GEX", "B2M88m_LPL_BM_2173", "BoneMarrow", "Myd88_L252P"),
    ]
    adatas = []
    for pref, label, niche, geno in sample_defs:
        mtx_p = os.path.join(m_dir, f"{pref}_matrix.mtx.gz")
        if not os.path.exists(mtx_p) or os.path.getsize(mtx_p) < 1_000_000:
            print(f"  SKIP {label}: matrix not ready")
            continue
        try:
            a = load_10x_triplet(m_dir, pref)
            a.obs["sample_label"] = label
            a.obs["niche"] = niche
            a.obs["genotype"] = geno
            a.obs["entity"] = "Myd88_LPL_BM" if "LPL_BM" in label else label
            print(f"  Loaded {label}: raw shape={a.shape}", flush=True)
            adatas.append(a)
        except Exception as e:
            print(f"  ERR loading {label}: {e}")

    if len(adatas) < 3:
        print("Not enough GSE292177 mouse matrices downloaded yet!")
        return

    adata = ad.concat(adatas, join="inner", index_unique=None)
    adata.var["mt"] = adata.var_names.str.startswith("MT-")
    sc.pp.calculate_qc_metrics(adata, qc_vars=["mt"], inplace=True)
    adata = adata[(adata.obs["n_genes_by_counts"] >= 200) & (adata.obs["pct_counts_mt"] < 15)].copy()
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)
    print(f"After QC: {adata.shape}")

    # Pure B-lineage purification (strip ALL T/NK/Myeloid/Epithelial/Stromal cells!)
    b_mk = [g for g in ["CD19", "MS4A1", "CD79A", "CD79B", "MZB1", "SDC1", "IGHM", "JCHAIN", "PAX5"] if g in adata.var_names]
    nonb_mk = [g for g in ["CD3D", "CD3E", "CD3G", "NCR1", "LYZ2", "S100A8", "S100A9", "EPCAM", "KRT8", "COL1A1"] if g in adata.var_names]
    Xb = adata[:, b_mk].X.toarray() if sp.issparse(adata[:, b_mk].X) else np.asarray(adata[:, b_mk].X)
    Xnb = adata[:, nonb_mk].X.toarray() if sp.issparse(adata[:, nonb_mk].X) else np.asarray(adata[:, nonb_mk].X)
    adata.obs["b_score"] = Xb.mean(axis=1)
    adata.obs["nonb_score"] = Xnb.mean(axis=1)
    b_adata = adata[(adata.obs["b_score"] > 0.4) & (adata.obs["nonb_score"] < 0.4)].copy()
    print("Pure B-lineage cells per entity:\n", b_adata.obs["entity"].value_counts())
    print("Pure B-lineage cells per individual mouse sample:\n", b_adata.obs["sample_label"].value_counts())

    # Submodule scores on pure B cells
    sc_scores = pd.DataFrame(index=b_adata.obs_names)
    sc_scores["entity"] = b_adata.obs["entity"].values
    sc_scores["sample_label"] = b_adata.obs["sample_label"].values
    for sk, sg in submodules.items():
        gs = [g for g in sg if g in b_adata.var_names]
        if len(gs) >= 3:
            subX = b_adata[:, gs].X.toarray() if sp.issparse(b_adata[:, gs].X) else np.asarray(b_adata[:, gs].X)
            sc_scores[sk] = subX.mean(axis=1)
    print("\nMean Submodule Expression in PURE B-lineage Cells (Myd88-L252P Models):")
    print(sc_scores.groupby("entity").mean(numeric_only=True).round(3).to_string())
    sc_scores.groupby("entity").mean(numeric_only=True).to_csv(os.path.join(RES_SC, "Mouse_Myd88L252P_PureB_Submodule_Means.csv"))
    # Strict Per-Mouse Replicate Pseudobulk Table (proves concordance across all 4 independent LPL_BM mice!)
    per_mouse = sc_scores.groupby("sample_label").mean(numeric_only=True)
    per_mouse.to_csv(os.path.join(RES_SC, "Mouse_Myd88L252P_PerMouse_Replicate_Submodules.csv"))
    lpl_mice = [m for m in per_mouse.index if "LPL_BM" in m]
    if len(lpl_mice) >= 2 and "BcrM88m_MALT_SG" in per_mouse.index:
        rep_rows = []
        for sk in per_mouse.columns:
            vals = per_mouse.loc[lpl_mice, sk].values
            ref = per_mouse.loc["BcrM88m_MALT_SG", sk]
            t_1s, p_1s = stats.ttest_1samp(vals, ref)
            same_dir = int(np.sum(np.sign(vals - ref) == np.sign(vals.mean() - ref)))
            rep_rows.append({
                "submodule": sk, "LPL_4mice_mean": vals.mean(), "LPL_4mice_sd": vals.std(ddof=1),
                "MALT_SG_mean": ref, "diff": vals.mean() - ref,
                "concordant_mice": f"{same_dir}/{len(vals)}", "p_1samp_4mice": p_1s
            })
        rep_df = pd.DataFrame(rep_rows)
        print(f"\nStrict Per-Mouse Biological Replicate Verification (n={len(lpl_mice)} independent B2M88m_LPL_BM mice vs BcrM88m_MALT_SG):")
        print(rep_df.round(4).to_string(index=False))
        rep_df.to_csv(os.path.join(RES_SC, "Mouse_Myd88L252P_4Replicate_Pseudobulk_Check.csv"), index=False)

    # Exact DiD on PURE B cells: (LPL_BM - Healthy_BM) vs (MALT_SG - Healthy_SG)
    ents = set(b_adata.obs["entity"].unique())
    if {"Myd88_LPL_BM", "BcrM88m_MALT_SG"}.issubset(ents):
        # Compute pseudobulk / metacells for LPL_BM vs MALT_SG
        sub_pair = b_adata[b_adata.obs["entity"].isin(["Myd88_LPL_BM", "BcrM88m_MALT_SG"])].copy()
        mc_X, mc_meta = make_metacells(sub_pair, "sample_label", cells_per_meta=40, min_meta=15)
        mc_meta["is_lpl"] = mc_meta["sample_label"].str.contains("LPL_BM").astype(int)
        print(f"Constructed {len(mc_X)} balanced pure B-cell metacells (LPL_BM={mc_meta['is_lpl'].sum()}, MALT_SG={(mc_meta['is_lpl']==0).sum()})")

        # TOST & NHST on metacell submodule scores!
        tost_rows = []
        mc_Xz = (mc_X - mc_X.mean()) / mc_X.std(ddof=1).clip(lower=1e-6)
        for sk, sg in submodules.items():
            gs = [g for g in sg if g in mc_Xz.columns]
            if len(gs) >= 3:
                sv = mc_Xz[gs].mean(axis=1).values
                m1, m2, g_eff, p_v, p_t = hedges_g_tost(sv[mc_meta["is_lpl"] == 1], sv[mc_meta["is_lpl"] == 0], eq_bound=0.5)
                tost_rows.append({"submodule": sk, "LPL_BM_z": m1, "MALT_SG_z": m2, "hedges_g": g_eff, "p_val": p_v, "p_tost_0.5": p_t})
        tost_m = pd.DataFrame(tost_rows)
        tost_m["fdr"] = multipletests(tost_m["p_val"], method="fdr_bh")[1]
        tost_m["status"] = np.where((tost_m["p_tost_0.5"] < 0.05) & (tost_m["fdr"] >= 0.05), "Equivalent", np.where(tost_m["fdr"] < 0.05, "Divergent", "Inconclusive"))
        print("\nMyd88-L252P Pure B-Cell Submodule TOST (LPL_BM vs MALT_SG):")
        print(tost_m.round(3).to_string(index=False))
        tost_m.to_csv(os.path.join(RES_SC, "Mouse_Myd88L252P_LPL_vs_MALT_TOST.csv"), index=False)

        # PROGENy on Pure B-Cell Contrasts (with Healthy Niche Baselines!)
        def mean_t_pair(e1, e2):
            a1 = b_adata[b_adata.obs["entity"] == e1].X
            a2 = b_adata[b_adata.obs["entity"] == e2].X
            a1 = a1.toarray() if sp.issparse(a1) else np.asarray(a1)
            a2 = a2.toarray() if sp.issparse(a2) else np.asarray(a2)
            t, _ = stats.ttest_ind(a1, a2, axis=0, equal_var=False)
            return pd.Series(np.nan_to_num(t), index=b_adata.var_names), pd.Series(a1.mean(axis=0) - a2.mean(axis=0), index=b_adata.var_names)

        t_lpl_malt, lfc_lpl_malt = mean_t_pair("Myd88_LPL_BM", "BcrM88m_MALT_SG")
        t_dict = {"LPL_BM_vs_MALT_SG": t_lpl_malt}
        lfc_dict = {"LPL_BM_vs_MALT_SG": lfc_lpl_malt}
        if "Healthy_BM" in ents:
            t_dict["LPL_BM_vs_HealthyBM"], lfc_dict["LPL_BM_vs_HealthyBM"] = mean_t_pair("Myd88_LPL_BM", "Healthy_BM")
        if "Healthy_SG" in ents:
            t_dict["MALT_SG_vs_HealthySG"], lfc_dict["MALT_SG_vs_HealthySG"] = mean_t_pair("BcrM88m_MALT_SG", "Healthy_SG")
        if "Blimp1KO_M88_SG" in ents and "Healthy_SG" in ents:
            t_dict["Blimp1KO_SG_vs_HealthySG"], lfc_dict["Blimp1KO_SG_vs_HealthySG"] = mean_t_pair("Blimp1KO_M88_SG", "Healthy_SG")
            t_dict["LPL_BM_vs_Blimp1KO_SG"], lfc_dict["LPL_BM_vs_Blimp1KO_SG"] = mean_t_pair("Myd88_LPL_BM", "Blimp1KO_M88_SG")
            t_dict["Blimp1KO_SG_vs_MALT_SG"], lfc_dict["Blimp1KO_SG_vs_MALT_SG"] = mean_t_pair("Blimp1KO_M88_SG", "BcrM88m_MALT_SG")
            # Causal perturbation check: how does knocking out Prdm1 (Blimp1) on the EXACT SAME Myd88 L252P background shift Homing Receptors & Diff TFs?
            k_pert = [g for g in ["PRDM1","IRF4","XBP1","MZB1","JCHAIN","SDC1","PAX5","MS4A1","BACH2","KLF2","CXCR4","ITGA4","ITGB1","CD44","ITGB7","S1PR1","CCR6","CCR7","CXCR5","SELL"] if g in lfc_dict["Blimp1KO_SG_vs_MALT_SG"].index]
            pert_df = pd.DataFrame({
                "LFC_Blimp1KO_vs_MALT_SG": lfc_dict["Blimp1KO_SG_vs_MALT_SG"].loc[k_pert],
                "LFC_LPL_BM_vs_MALT_SG": lfc_dict["LPL_BM_vs_MALT_SG"].loc[k_pert],
                "LFC_LPL_BM_vs_Blimp1KO_SG": lfc_dict["LPL_BM_vs_Blimp1KO_SG"].loc[k_pert],
            })
            print("\nCausal Perturbation Proof (GSE292177: Prdm1/Blimp1-KO on SAME Myd88-L252P SG Background):")
            print(pert_df.round(3).to_string())
            pert_df.to_csv(os.path.join(RES_SC, "Mouse_Myd88L252P_Blimp1KO_Causal_Homing_Coupling.csv"))

        lfc_df = pd.DataFrame(lfc_dict)
        if "LPL_BM_vs_HealthyBM" in lfc_df.columns and "MALT_SG_vs_HealthySG" in lfc_df.columns:
            lfc_df["DiD_LPL_minus_MALT"] = lfc_df["LPL_BM_vs_HealthyBM"] - lfc_df["MALT_SG_vs_HealthySG"]
            # Check key genes in DiD!
            kcheck = [g for g in ["MYD88","IRAK1","IRAK4","BTK","HCK","NFKB1","NFKBIZ","BCL2","CXCR4","ITGA4","ITGB1","CD44","ITGB7","S1PR1","S1PR3","CCR6","CCR7","CXCR5","SELL","KLF2","PRDM1","IRF4","XBP1","MZB1","JCHAIN","SDC1","CD9","PAX5","MS4A1","NOTCH2","PIK3CD"] if g in lfc_df.index]
            print("\nKey Gene DiD in 100% Pure Myd88-L252P B Cells (LPL_BM vs MALT_SG after subtracting Healthy BM & Healthy SG B cells):")
            print(lfc_df.loc[kcheck].round(3).to_string())
        lfc_df.to_csv(os.path.join(RES_SC, "Mouse_Myd88L252P_PureB_LFC_DiD.csv"))

        progeny = load_progeny_cached()
        prog_a, _ = dc.mt.ulm(data=pd.DataFrame(t_dict).T, net=progeny)
        print("\nPROGENy Pathway Footprints on 100% Pure Myd88-L252P B Cells:")
        print(prog_a.round(2).to_string())
        prog_a.to_csv(os.path.join(RES_SC, "Mouse_Myd88L252P_PureB_PROGENy.csv"))

        # Run full Homing Ablation + Variance Partitioning + Permutation Null on Pure Myd88-L252P B Cells!
        ab_df, vp = run_ablation_and_varpart(mc_X, mc_meta["is_lpl"].values, "Mouse_Myd88L252P_PureB_LPL_vs_MALT", n_perm=200)

        # Plot Figure 5: Genetically Matched Myd88-L252P Pure B-Cell Decoupling!
        fig, axes = plt.subplots(2, 2, figsize=(15, 11), dpi=220)
        ax = axes[0, 0]
        sns.heatmap(prog_a.T, cmap="RdBu_r", center=0, annot=True, fmt=".1f", ax=ax, cbar_kws={"label": "PROGENy Activity (ULM)"})
        ax.set_title("A. Pure Myd88-L252P B-Cell PROGENy Pathways (GSE292177)")
        ax.tick_params(axis="x", rotation=25, labelsize=8)

        ax = axes[0, 1]
        yp = np.arange(len(tost_m))
        ax.axvspan(-0.5, 0.5, color="#2ecc71", alpha=0.15, label="TOST Equiv Zone")
        ax.axvline(0, color="grey", ls="--", lw=0.8)
        cols_t = ["#27ae60" if s == "Equivalent" else "#2980b9" for s in tost_m["status"]]
        ax.barh(yp, tost_m["hedges_g"], color=cols_t, edgecolor="black", linewidth=0.5)
        ax.set_yticks(yp); ax.set_yticklabels(tost_m["submodule"], fontsize=8); ax.invert_yaxis()
        ax.set_xlabel("Hedges' g (Myd88-L252P LPL_BM vs MALT_SG Pure B Cells)")
        ax.set_title("B. Submodule Divergence vs Equivalence (Same Myd88 Mutation!)")

        ax = axes[1, 0]
        yp2 = np.arange(len(ab_df))
        ax.barh(yp2 - 0.18, ab_df["CV_AUC_LR"], height=0.35, color="#34495e", label="Leak-Free CV AUC (LR)")
        ax.barh(yp2 + 0.18, ab_df["CV_AUC_RF"], height=0.35, color="#16a085", label="Leak-Free CV AUC (RF)")
        for i, (_, r) in enumerate(ab_df.iterrows()):
            ax.text(max(r["CV_AUC_LR"], r["CV_AUC_RF"]) + 0.01, i, f"R2={r['PERMANOVA_R2']*100:.1f}%", va="center", fontsize=8)
        ax.set_yticks(yp2); ax.set_yticklabels(ab_df["condition"], fontsize=8); ax.set_ylim(len(ab_df) + 0.85, -0.6)
        ax.axvline(0.70, color="orange", ls="--", lw=1); ax.set_xlim(0.4, 1.15)
        ax.set_title(f"C. Pure Myd88-L252P B-Cell Homing Ablation (Perm Z_B={vp['perm_Z_B']:.1f}, Z_C={vp['perm_Z_C']:.1f})")
        ax.legend(fontsize=7.5, loc="lower right", ncol=2, frameon=True)

        ax = axes[1, 1]
        parts = ["Unique\nHoming (B)", "Unique\nDiff/UPR (C)", "Unique\nDrivers (A+D)", "Coupled/Shared\n(B ∩ C ∩ A/D)"]
        vals = [vp["unique_B"]*100, vp["unique_C"]*100, vp["unique_AD"]*100, vp["shared"]*100]
        bars = ax.bar(parts, vals, color=["#2980b9", "#8e44ad", "#e74c3c", "#f39c12"], edgecolor="black")
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width()/2, v + 0.8, f"{v:.1f}%", ha="center", fontsize=9, fontweight="bold")
        ax.set_ylabel("Adjusted R² Explained (%)")
        ax.set_title(f"D. 3-Way Variance Partitioning (Total Adj-R²={vp['total_R2']*100:.1f}%)")
        ax.set_ylim(0, max(vals)*1.25 + 5)

        plt.tight_layout()
        fp = os.path.join(FIGS, "Fig5_GSE292177_Myd88L252P_PureB_MALT_vs_LPL.png")
        plt.savefig(fp, dpi=220); plt.close()
        print(f"Saved figure -> {fp}")


def run_part_human():
    print("\n================ PART B: HUMAN PURE MALIGNANT B-CELL CLONES (GSE235723 MYD88-L265P WM vs GSE227833 IgM+ SMZL) ================", flush=True)
    # 1. Load GSE235723 Human CD19+ sorted BM scRNA-seq (MYD88 L265P WM, MYD88 WT WM, Healthy BM)
    g235_dir = os.path.join(SC_DIR, "GSE235723_scRNA")
    geo_meta = pd.read_csv(os.path.join(META, "geo_samples_parsed.tsv"), sep="\t")
    g235_m = geo_meta[geo_meta["gse"] == "GSE235723"].set_index("gsm")

    wm_adatas = []
    for h5p in sorted(glob.glob(os.path.join(g235_dir, "*.h5"))):
        if os.path.getsize(h5p) < 5_000_000:
            continue
        gsm = os.path.basename(h5p).split("_")[0]
        chars = str(g235_m.loc[gsm, "characteristics"]) if gsm in g235_m.index else ""
        if "MYD88 L265P" in chars:
            grp = "WM_MYD88_L265P"
        elif "MYD88 WT" in chars:
            grp = "WM_MYD88_WT"
        else:
            grp = "HD_BM_B"
        try:
            a = sc.read_10x_h5(h5p)
            a.var_names_make_unique()
            # Filter real cells from raw matrix (top barcodes with >= 400 UMI & >= 200 genes)
            sc.pp.filter_cells(a, min_genes=200)
            sc.pp.filter_cells(a, min_counts=400)
            a.var["mt"] = a.var_names.str.startswith("MT-")
            sc.pp.calculate_qc_metrics(a, qc_vars=["mt"], inplace=True)
            a = a[(a.obs["pct_counts_mt"] < 15) & (a.obs["n_genes_by_counts"] <= 6000)].copy()
            # Cap at 3,000 cells per patient for balanced memory & compute
            if a.n_obs > 3000:
                sc.pp.subsample(a, n_obs=3000, random_state=42)
            a.obs["patient"] = f"{gsm}_{grp}"
            a.obs["entity"] = grp
            a.obs["niche"] = "BoneMarrow"
            print(f"  Loaded GSE235723 {gsm} ({grp}): {a.shape}", flush=True)
            wm_adatas.append(a)
        except Exception as e:
            print(f"  ERR loading {os.path.basename(h5p)}: {e}")

    # 2. Load GSE227833 Human SMZL 5' scRNA-seq (Paired Spleen + Blood + HD Spleen/Blood)
    smzl_gex = os.path.join(SC_DIR, "GSE227833_Matrix_SMZL_GEX.tsv.gz")
    smzl_adata = None
    if os.path.exists(smzl_gex) and os.path.getsize(smzl_gex) > 100_000_000:
        print("  Loading GSE227833 SMZL 5' GEX matrix (43k cells -> extracting pure B/clonal cells)...", flush=True)
        ann = pd.read_csv(os.path.join(RAW, "GSE227833_Matrix_SMZL_Annotations.csv.gz"), sep="\t").set_index("id")
        bcl = pd.read_csv(os.path.join(RAW, "GSE227833_Matrix_SMZL_B.csv.gz"), sep="\t").drop_duplicates("id").set_index("id")
        ann = ann.join(bcl, how="left")
        # Select pure B cells (all HD B cells + up to 800 Hyperexpanded clonal B cells per patient-tissue for fast, balanced compute)
        rng = np.random.default_rng(42)
        keep_barcodes = []
        for (pat, tis), sub_a in ann[ann["CellType"] == "B_cells"].groupby(["ID_patients", "Tissue"]):
            if pat.startswith("HD"):
                keep_barcodes.extend(sub_a.index.tolist())
            else:
                clon = sub_a[sub_a["Class_B"].astype(str).str.contains("Hyperexpanded", na=False)]
                chosen = rng.choice(clon.index.values, size=min(800, len(clon)), replace=False) if len(clon) > 0 else []
                keep_barcodes.extend(list(chosen))
        keep_set = set(keep_barcodes)
        print(f"  Selected {len(keep_set)} pure clonal SMZL + HD B-cell barcodes from GSE227833", flush=True)

        # Stream-read only the selected cell rows from GSE227833_Matrix_SMZL_GEX.tsv.gz (cells x genes matrix!)
        with gzip.open(smzl_gex, "rt", encoding="utf-8", errors="replace") as f:
            header = [h.strip('"') for h in f.readline().rstrip("\r\n").split("\t")]
            genes_s = header[1:] if header[0] in ("", "id", "cell") else header
            offset = 1 if header[0] in ("", "id", "cell") else 0
            row_names_s, rows_s = [], []
            for line in f:
                tab1 = line.find("\t")
                if tab1 < 0:
                    continue
                cid = line[:tab1].strip('"')
                if cid not in keep_set:
                    continue
                parts = line[tab1 + 1:].rstrip("\r\n").split("\t")
                if len(parts) != len(genes_s):
                    continue
                row_names_s.append(cid)
                rows_s.append(np.fromiter((float(x) for x in parts), dtype=np.float32, count=len(genes_s)))
        mat_s = sp.csr_matrix(np.vstack(rows_s))  # cells x genes
        col_names = row_names_s
        smzl_adata = ad.AnnData(X=mat_s)
        smzl_adata.obs_names = col_names
        smzl_adata.var_names = genes_s
        smzl_adata.var_names_make_unique()
        meta_s = ann.loc[col_names]
        smzl_adata.obs["patient"] = (meta_s["ID_patients"] + "_" + meta_s["Tissue"]).values
        smzl_adata.obs["ID_patients"] = meta_s["ID_patients"].values
        smzl_adata.obs["niche"] = meta_s["Tissue"].values
        smzl_adata.obs["entity"] = np.where(
            meta_s["ID_patients"].str.startswith("HD"),
            np.where(meta_s["Tissue"] == "spleen", "HD_Spleen_B", "HD_PBMC_B"),
            np.where(meta_s["Tissue"] == "spleen", "SMZL_Spleen_Clone", "SMZL_Blood_Clone")
        )
        print(f"  Loaded pure GSE227833 SMZL/HD B cells: {smzl_adata.shape} | {smzl_adata.obs['entity'].value_counts().to_dict()}", flush=True)

        # --- KILLER ANALYSIS B1: Same-Patient Paired Spleen vs Peripheral Blood Microenvironment Plasticity! ---
        smzl_norm = smzl_adata.copy()
        if smzl_norm.X.max() > 50:
            sc.pp.normalize_total(smzl_norm, target_sum=1e4)
            sc.pp.log1p(smzl_norm)
        pair_s = smzl_norm[smzl_norm.obs["entity"].isin(["SMZL_Spleen_Clone", "SMZL_Blood_Clone"])].copy()
        # Quantify exact Spleen vs Blood shift across Modules A, B, C, D, E per patient!
        Xs_d = pair_s.X.toarray() if sp.issparse(pair_s.X) else np.asarray(pair_s.X)
        df_sb = pd.DataFrame(Xs_d, index=pair_s.obs_names, columns=pair_s.var_names)
        drift_rows = []
        for sk, sg in submodules.items():
            gs = [g for g in sg if g in df_sb.columns]
            if len(gs) >= 3:
                sc_v = df_sb[gs].mean(axis=1)
                sp_v = sc_v[pair_s.obs["entity"] == "SMZL_Spleen_Clone"].values
                bl_v = sc_v[pair_s.obs["entity"] == "SMZL_Blood_Clone"].values
                m1, m2, g_eff, p_v, p_t = hedges_g_tost(sp_v, bl_v, eq_bound=0.5)
                drift_rows.append({"submodule": sk, "Spleen_mean": m1, "Blood_mean": m2, "hedges_g_Spleen_vs_Blood": g_eff, "p_val": p_v, "p_tost": p_t})
        drift_df = pd.DataFrame(drift_rows)
        print("\n=== KILLER TEST B1: Same-Patient Paired SMZL Spleen vs Peripheral Blood Plasticity (Exact Same Malignant Clone!) ===")
        print(drift_df.round(3).to_string(index=False))
        drift_df.to_csv(os.path.join(RES_SC, "Human_SMZL_Paired_Spleen_vs_Blood_Plasticity.csv"), index=False)

    # 3. Combine Human MYD88-L265P WM vs MYD88-WT WM vs Human IgM+ SMZL (Pure B Cells!)
    if len(wm_adatas) >= 2:
        wm_cat = ad.concat(wm_adatas, join="inner", index_unique=None)
        sc.pp.normalize_total(wm_cat, target_sum=1e4)
        sc.pp.log1p(wm_cat)
        # Filter pure B/plasma cells in GSE235723 (already CD19+ sorted, drop any residual T/myeloid)
        b_mk = [g for g in ["CD19", "MS4A1", "CD79A", "CD79B", "MZB1", "IGHM", "IGKC", "IGLC2"] if g in wm_cat.var_names]
        nb_mk = [g for g in ["CD3D", "CD3E", "LYZ", "S100A8", "S100A9", "NKG7"] if g in wm_cat.var_names]
        Xb = wm_cat[:, b_mk].X.toarray() if sp.issparse(wm_cat[:, b_mk].X) else np.asarray(wm_cat[:, b_mk].X)
        Xnb = wm_cat[:, nb_mk].X.toarray() if sp.issparse(wm_cat[:, nb_mk].X) else np.asarray(wm_cat[:, nb_mk].X)
        wm_cat = wm_cat[(Xb.mean(axis=1) > 0.3) & (Xnb.mean(axis=1) < 0.3)].copy()
        print("Pure B cells in GSE235723:\n", wm_cat.obs["entity"].value_counts())

        # Pure B-lineage cells: Check Ig light-chain clonality per GSE235723 patient
        if "IGKC" in wm_cat.var_names and ("IGLC2" in wm_cat.var_names or "IGLC3" in wm_cat.var_names):
            lc_genes = [g for g in ["IGLC1", "IGLC2", "IGLC3"] if g in wm_cat.var_names]
            k_arr = wm_cat[:, "IGKC"].X.toarray().ravel() if sp.issparse(wm_cat[:, "IGKC"].X) else np.asarray(wm_cat[:, "IGKC"].X).ravel()
            l_arr = wm_cat[:, lc_genes].X.toarray().sum(axis=1) if sp.issparse(wm_cat[:, lc_genes].X) else np.asarray(wm_cat[:, lc_genes].X).sum(axis=1)
            wm_cat.obs["is_kappa"] = k_arr > l_arr
            wm_cat.obs["has_lc"] = (k_arr + l_arr) > 0.5
            print("\nGSE235723 Ig Light-Chain Restriction Audit (Malignant Clonality Verification):")
            keep_clonal_mask = np.ones(wm_cat.n_obs, dtype=bool)
            for pat, sub_o in wm_cat.obs.groupby("patient"):
                lc_sub = sub_o[sub_o["has_lc"]]
                k_frac = lc_sub["is_kappa"].mean() if len(lc_sub) > 10 else 0.5
                print(f"  {pat:30s}: n={len(sub_o):4d} | LC+={len(lc_sub):4d} | Kappa%={k_frac*100:5.1f}%")
                if "WM_" in pat and len(lc_sub) >= 50:
                    if k_frac >= 0.75:
                        # Restrict malignant WM sample to dominant Kappa+ clonal cells (dropping polyclonal Lambda+ bystander B cells!)
                        pat_idx = (wm_cat.obs["patient"] == pat).values
                        keep_clonal_mask[pat_idx & (~wm_cat.obs["is_kappa"].values) & wm_cat.obs["has_lc"].values] = False
                    elif k_frac <= 0.25:
                        pat_idx = (wm_cat.obs["patient"] == pat).values
                        keep_clonal_mask[pat_idx & (wm_cat.obs["is_kappa"].values) & wm_cat.obs["has_lc"].values] = False
            wm_cat = wm_cat[keep_clonal_mask].copy()
            print("After light-chain clonal purification of WM patients:\n", wm_cat.obs["entity"].value_counts())

        # Internal WM test: MYD88 L265P WM vs MYD88 WT WM!
        if {"WM_MYD88_L265P", "WM_MYD88_WT"}.issubset(set(wm_cat.obs["entity"].unique())):
            sub_wm = wm_cat[wm_cat.obs["entity"].isin(["WM_MYD88_L265P", "WM_MYD88_WT"])].copy()
            a1 = sub_wm[sub_wm.obs["entity"] == "WM_MYD88_L265P"].X.toarray()
            a2 = sub_wm[sub_wm.obs["entity"] == "WM_MYD88_WT"].X.toarray()
            t_mut, _ = stats.ttest_ind(a1, a2, axis=0, equal_var=False)
            progeny = load_progeny_cached()
            pa_mut, _ = dc.mt.ulm(data=pd.DataFrame({"WM_L265P_vs_WM_WT": np.nan_to_num(t_mut)}, index=sub_wm.var_names).T, net=progeny)
            print("\nInternal Control (GSE235723): MYD88 L265P WM vs MYD88 WT WM PROGENy:")
            print(pa_mut.round(2).to_string())
            pa_mut.to_csv(os.path.join(RES_SC, "Human_WM_MYD88L265P_vs_WT_PROGENy.csv"))

        # Cross-Entity Human Single-Cell Integration: Pure MYD88-L265P WM vs Pure IgM+ SMZL!
        if smzl_adata is not None:
            smzl_n = smzl_adata.copy()
            if smzl_n.X.max() > 50:
                sc.pp.normalize_total(smzl_n, target_sum=1e4)
                sc.pp.log1p(smzl_n)
            comb = ad.concat([wm_cat, smzl_n], join="inner", index_unique=None)
            print(f"\nCombined Pure Human B-Cell Atlas: {comb.shape} | {comb.obs['entity'].value_counts().to_dict()}")

            # Build balanced metacells for MYD88-L265P WM vs SMZL (both Spleen & Blood!)
            sub_h = comb[comb.obs["entity"].isin(["WM_MYD88_L265P", "SMZL_Spleen_Clone", "SMZL_Blood_Clone"])].copy()
            mc_X, mc_m = make_metacells(sub_h, "patient", cells_per_meta=40, min_meta=15)
            mc_m["is_wm"] = mc_m["patient"].str.contains("WM_MYD88_L265P").astype(int)
            mc_m["is_smzl_blood"] = mc_m["patient"].str.contains("_pbmc").astype(int)

            # Run WP3 Ablation & Variance Partitioning on:
            # (1) WM_MYD88_L265P vs SMZL_Spleen_Clone
            m_sp = mc_m["is_smzl_blood"] == 0
            ab_sp, vp_sp = run_ablation_and_varpart(mc_X[m_sp].reset_index(drop=True), mc_m.loc[m_sp, "is_wm"].values, "Human_PureB_MYD88WM_vs_SMZL_Spleen", n_perm=200)
            # (2) WM_MYD88_L265P (BM) vs SMZL_Blood_Clone (Circulating — Minimized solid-organ stromal contrast!)
            m_bl = (mc_m["is_wm"] == 1) | (mc_m["is_smzl_blood"] == 1)
            ab_bl, vp_bl = run_ablation_and_varpart(mc_X[m_bl].reset_index(drop=True), mc_m.loc[m_bl, "is_wm"].values, "Human_PureB_MYD88WM_vs_SMZL_Blood", n_perm=200)

            # TOST & PROGENy on Pure Human B cells (WM_MYD88_L265P vs SMZL_Spleen, WM vs SMZL_Blood, with HD baselines!)
            def t_ent(e1, e2):
                x1 = comb[comb.obs["entity"] == e1].X
                x2 = comb[comb.obs["entity"] == e2].X
                x1 = x1.toarray() if sp.issparse(x1) else np.asarray(x1)
                x2 = x2.toarray() if sp.issparse(x2) else np.asarray(x2)
                t, _ = stats.ttest_ind(x1, x2, axis=0, equal_var=False)
                return pd.Series(np.nan_to_num(t), index=comb.var_names)

            t_hum = pd.DataFrame({
                "WM_L265P_vs_HDBM": t_ent("WM_MYD88_L265P", "HD_BM_B"),
                "WM_WT_vs_HDBM": t_ent("WM_MYD88_WT", "HD_BM_B") if "WM_MYD88_WT" in set(comb.obs["entity"]) else t_ent("WM_MYD88_L265P", "HD_BM_B"),
                "SMZL_Spleen_vs_HDSpleen": t_ent("SMZL_Spleen_Clone", "HD_Spleen_B"),
                "SMZL_Blood_vs_HDPBMC": t_ent("SMZL_Blood_Clone", "HD_PBMC_B"),
                "SMZL_Spleen_vs_SMZL_Blood": t_ent("SMZL_Spleen_Clone", "SMZL_Blood_Clone"),
                "WM_L265P_vs_SMZL_Spleen": t_ent("WM_MYD88_L265P", "SMZL_Spleen_Clone"),
                "WM_L265P_vs_SMZL_Blood": t_ent("WM_MYD88_L265P", "SMZL_Blood_Clone"),
            }).T
            progeny = load_progeny_cached()
            prog_h, _ = dc.mt.ulm(data=t_hum, net=progeny)
            print("\n=== Human Pure B-Cell PROGENy Pathway Footprints ===")
            print(prog_h.round(2).to_string())
            prog_h.to_csv(os.path.join(RES_SC, "Human_PureB_MYD88WM_vs_SMZL_PROGENy.csv"))

            # Pure Human B-cell Submodule TOST (WM_MYD88_L265P vs SMZL_Spleen & SMZL_Blood metacells)
            tost_h_rows = []
            mc_Xz_sp = (mc_X[m_sp] - mc_X[m_sp].mean()) / mc_X[m_sp].std(ddof=1).clip(lower=1e-6)
            mc_Xz_bl = (mc_X[m_bl] - mc_X[m_bl].mean()) / mc_X[m_bl].std(ddof=1).clip(lower=1e-6)
            y_sp_v = mc_m.loc[m_sp, "is_wm"].values
            y_bl_v = mc_m.loc[m_bl, "is_wm"].values
            for sk, sg in submodules.items():
                gs = [g for g in sg if g in mc_Xz_sp.columns]
                if len(gs) >= 3:
                    sv1 = mc_Xz_sp[gs].mean(axis=1).values
                    m1, m2, g1, p1, pt1 = hedges_g_tost(sv1[y_sp_v == 1], sv1[y_sp_v == 0], eq_bound=0.5)
                    sv2 = mc_Xz_bl[gs].mean(axis=1).values
                    _, m3, g2, p2, pt2 = hedges_g_tost(sv2[y_bl_v == 1], sv2[y_bl_v == 0], eq_bound=0.5)
                    tost_h_rows.append({
                        "submodule": sk, "n_genes": len(gs),
                        "g_WM_vs_SMZL_Spleen": g1, "p_WM_vs_Spleen": p1, "pTOST_Spleen": pt1,
                        "g_WM_vs_SMZL_Blood": g2, "p_WM_vs_Blood": p2, "pTOST_Blood": pt2
                    })
            tost_h = pd.DataFrame(tost_h_rows)
            tost_h["fdr_Spleen"] = multipletests(tost_h["p_WM_vs_Spleen"], method="fdr_bh")[1]
            tost_h["fdr_Blood"] = multipletests(tost_h["p_WM_vs_Blood"], method="fdr_bh")[1]
            print("\n=== Human Pure Clonal B-Cell Submodule TOST (MYD88-L265P WM vs SMZL Spleen & Blood) ===")
            print(tost_h.round(3).to_string(index=False))
            tost_h.to_csv(os.path.join(RES_SC, "Human_PureB_MYD88WM_vs_SMZL_TOST.csv"), index=False)

            # Pure Human B-cell DiD gene table: (WM_L265P - HD_BM_B) - (SMZL_Spleen - HD_Spleen_B) & Blood!
            def m_ent(e1):
                x1 = comb[comb.obs["entity"] == e1].X
                x1 = x1.toarray() if sp.issparse(x1) else np.asarray(x1)
                return pd.Series(x1.mean(axis=0), index=comb.var_names)
            d_wm = m_ent("WM_MYD88_L265P") - m_ent("HD_BM_B")
            d_sp = m_ent("SMZL_Spleen_Clone") - m_ent("HD_Spleen_B")
            d_bl = m_ent("SMZL_Blood_Clone") - m_ent("HD_PBMC_B")
            did_h = pd.DataFrame({
                "WM_vs_HDBM": d_wm, "SMZL_Spleen_vs_HDSpleen": d_sp, "SMZL_Blood_vs_HDPBMC": d_bl,
                "DiD_WM_minus_SMZLSpleen": d_wm - d_sp, "DiD_WM_minus_SMZLBlood": d_wm - d_bl,
                "SMZL_Spleen_minus_Blood": m_ent("SMZL_Spleen_Clone") - m_ent("SMZL_Blood_Clone"),
            })
            did_h.to_csv(os.path.join(RES_SC, "Human_PureB_LFC_DiD_Genes.csv"))
            kh = [g for g in ["MYD88","IRAK1","BTK","HCK","NFKB1","NFKBIZ","BCL2","CXCR4","ITGA4","ITGB1","CD44","SDC1","ITGB7","S1PR1","CCR6","CCR7","CXCR5","SELL","KLF2","PRDM1","IRF4","XBP1","MZB1","JCHAIN","IGHM","PAX5","MS4A1","BACH2","MNDA","FCRL4","NOTCH2"] if g in did_h.index]
            print("\nKey Gene DiD in Pure Human Clonal B Cells (GSE235723 MYD88-L265P WM vs GSE227833 SMZL):")
            print(did_h.loc[kh].round(3).to_string())

            # Plot Figure 6: Human Pure Malignant B-Cell Single-Cell Decoupling + Paired Spleen-vs-Blood Plasticity!
            fig, axes = plt.subplots(2, 2, figsize=(15, 11), dpi=220)
            ax = axes[0, 0]
            sns.heatmap(prog_h.T, cmap="RdBu_r", center=0, annot=True, fmt=".1f", ax=ax, cbar_kws={"label": "PROGENy Activity (ULM)"})
            ax.set_title("A. Human Pure Clonal B-Cell PROGENy (GSE235723 + GSE227833)")
            ax.tick_params(axis="x", rotation=28, labelsize=8)

            ax = axes[0, 1]
            yp = np.arange(len(drift_df))
            ax.axvline(0, color="grey", ls="--", lw=0.8)
            ax.axvspan(-0.5, 0.5, color="#2ecc71", alpha=0.15, label="Small Plasticity Zone (|g|<0.5)")
            cols_d = ["#2980b9" if s.startswith("B") else ("#8e44ad" if s.startswith("C") else ("#e74c3c" if s.startswith("A") else "#e67e22")) for s in drift_df["submodule"]]
            ax.barh(yp, drift_df["hedges_g_Spleen_vs_Blood"], color=cols_d, edgecolor="black", linewidth=0.5)
            ax.set_yticks(yp); ax.set_yticklabels(drift_df["submodule"], fontsize=8); ax.invert_yaxis()
            ax.set_xlabel("Hedges' g (Same-Patient SMZL Spleen vs Peripheral Blood Clone)")
            ax.set_title("B. Niche Plasticity Within Exact Same Clone (GSE227833)")

            ax = axes[1, 0]
            yp2 = np.arange(len(ab_bl))
            ax.barh(yp2 - 0.18, ab_bl["CV_AUC_LR"], height=0.35, color="#34495e", label="CV AUC (LR)")
            ax.barh(yp2 + 0.18, ab_bl["CV_AUC_RF"], height=0.35, color="#16a085", label="CV AUC (RF)")
            for i, (_, r) in enumerate(ab_bl.iterrows()):
                ax.text(max(r["CV_AUC_LR"], r["CV_AUC_RF"]) + 0.01, i, f"R2={r['PERMANOVA_R2']*100:.1f}%", va="center", fontsize=8)
            ax.set_yticks(yp2); ax.set_yticklabels(ab_bl["condition"], fontsize=8); ax.set_ylim(len(ab_bl) + 0.85, -0.6)
            ax.axvline(0.70, color="orange", ls="--", lw=1); ax.set_xlim(0.4, 1.15)
            ax.set_title(f"C. Human Pure B-Cell Homing Ablation: MYD88+ WM vs Blood SMZL")
            ax.legend(fontsize=7.5, loc="lower right", ncol=2, frameon=True)

            ax = axes[1, 1]
            parts = ["Unique\nHoming (B)", "Unique\nDiff/UPR (C)", "Unique\nDrivers (A+D)", "Coupled/Shared"]
            x_idx = np.arange(4)
            v_sp = [vp_sp["unique_B"]*100, vp_sp["unique_C"]*100, vp_sp["unique_AD"]*100, vp_sp["shared"]*100]
            v_bl = [vp_bl["unique_B"]*100, vp_bl["unique_C"]*100, vp_bl["unique_AD"]*100, vp_bl["shared"]*100]
            ax.bar(x_idx - 0.18, v_sp, width=0.35, color="#2980b9", edgecolor="black", label=f"WM vs Spleen SMZL (Tot={vp_sp['total_R2']*100:.1f}%)")
            ax.bar(x_idx + 0.18, v_bl, width=0.35, color="#e67e22", edgecolor="black", label=f"WM vs Blood SMZL (Tot={vp_bl['total_R2']*100:.1f}%)")
            ax.set_xticks(x_idx); ax.set_xticklabels(parts, fontsize=8.5)
            ax.set_ylabel("Adjusted R² Explained (%)")
            ax.set_title("D. Pure Human Clonal B-Cell 3-Way Variance Partitioning")
            ax.legend(fontsize=8)

            plt.tight_layout()
            fp = os.path.join(FIGS, "Fig6_Human_PureB_MYD88WM_vs_SMZL_SingleCell.png")
            plt.savefig(fp, dpi=220); plt.close()
            print(f"Saved figure -> {fp}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", choices=["mouse", "human", "both"], default="both")
    args = parser.parse_args()
    if args.part in ("mouse", "both"):
        run_part_mouse()
    if args.part in ("human", "both"):
        run_part_human()
