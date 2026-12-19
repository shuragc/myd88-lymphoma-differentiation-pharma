"""
Same-Organ Negative Control Analysis (Control #4 in Research Plan):
  GSE171059_20210323_rawcount.xlsx:
    - Ocular Adnexal MALT lymphoma (OAML, n=21)
    - Ocular Adnexal DLBCL (n=7) [SAME anatomical organ/homing niche, DIFFERENT lymphoma entity!]
    - Ocular Adnexal MCL (n=2) & SLL (n=1)

Purpose:
  Test our exact homing-ablation & 3-way variance partitioning framework when anatomical niche is
  100% HELD CONSTANT (Ocular Adnexa) while tumor lineage/driver identity differs (OAML vs Ocular DLBCL).
  Also contrast OAML vs Ocular DLBCL homing/driver/differentiation separation against:
    - WM vs MZL (different entity + different niche)
    - Within-MALT Ocular vs Gastric (same entity, different niche)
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

warnings.filterwarnings("ignore")

PROJ = str(Path(__file__).resolve().parent.parent)
RAW = os.path.join(PROJ, "data", "raw", "GSE171059_20210323_rawcount.xlsx")
META = os.path.join(PROJ, "data", "metadata")
RES_W3 = os.path.join(PROJ, "results", "wp3_homing")

with open(os.path.join(META, "five_module_genes.json"), "r", encoding="utf-8") as f:
    mod_json = json.load(f)["modules"]
modules = {mk: sorted(set(g for sg in mv["submodules"].values() for g in sg)) for mk, mv in mod_json.items()}
submodules = {sk: sorted(set(sg)) for mv in mod_json.values() for sk, sg in mv["submodules"].items()}
homing_strict = sorted(set(mod_json["Module_B_Homing_Adhesion"]["strict_receptors_only"]))
homing_ext = sorted(set(modules["Module_B_Homing_Adhesion"]))

import openpyxl
wb = openpyxl.load_workbook(RAW, read_only=True, data_only=True)
ws = wb.active
rows_iter = ws.iter_rows(values_only=True)
header = list(next(rows_iter))
sym_idx = header.index("Symbol")
s_idxs = [i for i, c in enumerate(header) if isinstance(c, str) and c.startswith("L_")]
sample_cols = [header[i] for i in s_idxs]
data_dict = {}
for row in rows_iter:
    sym = row[sym_idx]
    if sym is None: continue
    sym = str(sym).strip()
    if sym in ("", "-", "nan", "None"): continue
    vals = np.array([float(row[i]) if row[i] is not None else 0.0 for i in s_idxs], dtype=np.float64)
    if sym in data_dict:
        data_dict[sym] += vals
    else:
        data_dict[sym] = vals
wb.close()
cnt = pd.DataFrame.from_dict(data_dict, orient="index", columns=sample_cols)
# Filter low-expression genes
cnt = cnt[(cnt >= 10).sum(axis=1) >= 4]
# log2(CPM + 1)
lib = cnt.sum(axis=0)
logcpm = np.log2(cnt.div(lib, axis=1) * 1e6 + 1.0)

oaml_cols = [c for c in sample_cols if c.startswith("L_M_")]
dlbcl_cols = [c for c in sample_cols if c.startswith("L_DB_")]
print(f"GSE171059 Same-Organ Ocular Control: OAML n={len(oaml_cols)}, Ocular DLBCL n={len(dlbcl_cols)}, genes={logcpm.shape[0]}")

X_sub = logcpm[oaml_cols + dlbcl_cols]
y = np.array([1]*len(oaml_cols) + [0]*len(dlbcl_cols))  # 1=OAML, 0=Ocular DLBCL

# PROGENy pathway comparison
progeny = dc.op.progeny(organism="human", top=500)
acts_p, pvals_p = dc.mt.ulm(data=X_sub.T, net=progeny, tmin=5)
prog_rows = []
for pw in acts_p.columns:
    v1 = acts_p.loc[oaml_cols, pw].values
    v0 = acts_p.loc[dlbcl_cols, pw].values
    t_stat, p_val = stats.ttest_ind(v1, v0, equal_var=False)
    diff = v1.mean() - v0.mean()
    sp = np.sqrt(((len(v1)-1)*v1.var(ddof=1) + (len(v0)-1)*v0.var(ddof=1)) / (len(v1)+len(v0)-2))
    g = (diff / max(sp, 1e-8)) * (1 - 3/(4*(len(v1)+len(v0))-9))
    prog_rows.append({"pathway": pw, "OAML_mean": v1.mean(), "Ocular_DLBCL_mean": v0.mean(), "diff": diff, "hedges_g": g, "p_val": p_val})
prog_df = pd.DataFrame(prog_rows)
prog_df["FDR"] = multipletests(prog_df["p_val"], method="fdr_bh")[1]
print("\n--- PROGENy: Same-Organ OAML vs Ocular DLBCL ---")
print(prog_df.sort_values("p_val").to_string(index=False))

# Submodule comparison
Xz = X_sub.sub(X_sub.mean(axis=1), axis=0).div(X_sub.std(axis=1, ddof=1).clip(lower=1e-6), axis=0)
sub_rows = []
for sk, gset in submodules.items():
    gs = [g for g in gset if g in Xz.index]
    if len(gs) < 3: continue
    sc = Xz.loc[gs].mean(axis=0)
    v1, v0 = sc.loc[oaml_cols].values, sc.loc[dlbcl_cols].values
    t_stat, p_val = stats.ttest_ind(v1, v0, equal_var=False)
    diff = v1.mean() - v0.mean()
    sp = np.sqrt(((len(v1)-1)*v1.var(ddof=1) + (len(v0)-1)*v0.var(ddof=1)) / (len(v1)+len(v0)-2))
    g = (diff / max(sp, 1e-8)) * (1 - 3/(4*(len(v1)+len(v0))-9))
    sub_rows.append({"submodule": sk, "n_genes": len(gs), "OAML_z": v1.mean(), "DLBCL_z": v0.mean(), "diff": diff, "hedges_g": g, "p_val": p_val})
sub_df = pd.DataFrame(sub_rows)
sub_df["FDR"] = multipletests(sub_df["p_val"], method="fdr_bh")[1]
print("\n--- 5-Module Submodules: Same-Organ OAML vs Ocular DLBCL ---")
print(sub_df.sort_values("p_val").to_string(index=False))

# PERMANOVA R2 & Homing Ablation + Leak-free CV on top 2000 HVGs
hvg = X_sub.var(axis=1).nlargest(2000).index.tolist()
def permanova_r2(mat_gxS, y_vec):
    X = StandardScaler().fit_transform(mat_gxS.T)
    tot_ss = ((X - X.mean(axis=0))**2).sum()
    res_ss = 0.0
    for c in np.unique(y_vec):
        Xc = X[y_vec == c]
        res_ss += ((Xc - Xc.mean(axis=0))**2).sum()
    return 1.0 - res_ss / tot_ss

def cv_auc(X_sxg, y_vec, clf_type="lr"):
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    probs = np.zeros(len(y_vec))
    for tr, te in skf.split(X_sxg, y_vec):
        if clf_type == "lr":
            clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=1000))
        else:
            clf = RandomForestClassifier(n_estimators=200, random_state=42)
        clf.fit(X_sxg[tr], y_vec[tr])
        probs[te] = clf.predict_proba(X_sxg[te])[:, 1]
    return roc_auc_score(y_vec, probs)

def cv_auc_resid(X_target, X_hom, y_vec, n_pc=5, clf_type="lr"):
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    probs = np.zeros(len(y_vec))
    for tr, te in skf.split(X_target, y_vec):
        sc_h = StandardScaler().fit(X_hom[tr])
        k = min(n_pc, X_hom.shape[1], len(tr)-2)
        pca = PCA(n_components=k, random_state=42).fit(sc_h.transform(X_hom[tr]))
        H_tr = pca.transform(sc_h.transform(X_hom[tr]))
        H_te = pca.transform(sc_h.transform(X_hom[te]))
        sc_x = StandardScaler().fit(X_target[tr])
        Xt_tr, Xt_te = sc_x.transform(X_target[tr]), sc_x.transform(X_target[te])
        reg = Ridge(alpha=10.0).fit(H_tr, Xt_tr)
        R_tr = Xt_tr - reg.predict(H_tr)
        R_te = Xt_te - reg.predict(H_te)
        if clf_type == "lr":
            clf = LogisticRegression(C=0.5, max_iter=1000).fit(R_tr, y_vec[tr])
        else:
            clf = RandomForestClassifier(n_estimators=200, random_state=42).fit(R_tr, y_vec[tr])
        probs[te] = clf.predict_proba(R_te)[:, 1]
    return roc_auc_score(y_vec, probs)

h_strict = [g for g in homing_strict if g in X_sub.index]
h_ext = [g for g in homing_ext if g in X_sub.index]
hvg_no_strict = [g for g in hvg if g not in set(h_strict)]
hvg_no_ext = [g for g in hvg if g not in set(h_ext)]

r2_all = permanova_r2(X_sub.loc[hvg], y)
r2_nostr = permanova_r2(X_sub.loc[hvg_no_strict], y)
r2_noext = permanova_r2(X_sub.loc[hvg_no_ext], y)
r2_hom_only = permanova_r2(X_sub.loc[h_ext], y)

auc_all_lr = cv_auc(X_sub.loc[hvg].T.values, y, "lr")
auc_noext_lr = cv_auc(X_sub.loc[hvg_no_ext].T.values, y, "lr")
auc_resid_lr = cv_auc_resid(X_sub.loc[hvg_no_ext].T.values, X_sub.loc[h_ext].T.values, y, 5, "lr")
auc_resid_rf = cv_auc_resid(X_sub.loc[hvg_no_ext].T.values, X_sub.loc[h_ext].T.values, y, 5, "rf")
auc_hom_only_lr = cv_auc(X_sub.loc[h_ext].T.values, y, "lr")

# 3-way variance partitioning of entity label (OAML vs Ocular DLBCL)
def adj_r2(X_mat, y_vec):
    if X_mat.shape[1] == 0: return 0.0
    k = min(3, X_mat.shape[1], len(y_vec) - 5)
    Z = PCA(n_components=k, random_state=42).fit_transform(StandardScaler().fit_transform(X_mat))
    reg = Ridge(alpha=1.0).fit(Z, y_vec)
    r2 = r2_score(y_vec, reg.predict(Z))
    n = len(y_vec)
    return 1.0 - (1.0 - r2) * (n - 1) / max(n - k - 1, 1)

g_hom = [g for g in modules["Module_B_Homing_Adhesion"] if g in X_sub.index]
g_dif = [g for g in modules["Module_C_Diff_Identity_UPR"] if g in X_sub.index]
g_drv = [g for g in modules["Module_A_Core_MYD88_Driver"] + modules["Module_D_Bypass_Signaling_Metabolism"] if g in X_sub.index]

Xh = X_sub.loc[g_hom].T.values
Xd = X_sub.loc[g_dif].T.values
Xa = X_sub.loc[g_drv].T.values
Xhd = np.hstack([Xh, Xd])
Xha = np.hstack([Xh, Xa])
Xda = np.hstack([Xd, Xa])
Xhda = np.hstack([Xh, Xd, Xa])

r2_full = adj_r2(Xhda, y)
u_h = max(0.0, r2_full - adj_r2(Xda, y))
u_d = max(0.0, r2_full - adj_r2(Xha, y))
u_a = max(0.0, r2_full - adj_r2(Xhd, y))

summary = pd.DataFrame([
    {"comparison": "GSE171059_SameOrgan_OAML_vs_OcularDLBCL", "n1": len(oaml_cols), "n0": len(dlbcl_cols),
     "PERMANOVA_R2_HVG2000": r2_all, "PERMANOVA_R2_NoHomingStrict": r2_nostr, "PERMANOVA_R2_NoHomingExt": r2_noext,
     "PERMANOVA_R2_HomingOnly": r2_hom_only,
     "CV_AUC_All_LR": auc_all_lr, "CV_AUC_NoHomingExt_LR": auc_noext_lr,
     "CV_AUC_ResidHomingExt_LR": auc_resid_lr, "CV_AUC_ResidHomingExt_RF": auc_resid_rf,
     "CV_AUC_HomingOnly_LR": auc_hom_only_lr,
     "VP_Total_AdjR2": r2_full, "VP_Unique_Homing": u_h, "VP_Unique_Diff": u_d, "VP_Unique_DriverProlif": u_a}
])
out_path = os.path.join(RES_W3, "GSE171059_SameOrgan_OAML_vs_OcularDLBCL_Control.csv")
summary.to_csv(out_path, index=False)
prog_df.to_csv(os.path.join(RES_W3, "GSE171059_SameOrgan_PROGENy.csv"), index=False)
sub_df.to_csv(os.path.join(RES_W3, "GSE171059_SameOrgan_Submodules.csv"), index=False)
print("\n--- Summary Saved:", out_path)
print(summary.T.to_string())
