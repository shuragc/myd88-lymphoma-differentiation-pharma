"""
Human Within-Patient Differentiation-Homing Coupling Proof (GSE171739, GPL570):
  Compares PAIRED CD19+ vs CD138+ fractions from the EXACT SAME WM patients & bone marrow niche
  (+ IgM-MGUS CD19+/CD138+ precursor states and Healthy BM CD19+/CD138+), and projects
  the within-patient differentiation vector (WM_CD138 - WM_CD19) directly onto the cross-entity
  (WM - MZL) vector across Homing (Module B), Differentiation/UPR (Module C), and Drivers (Module A)!

Why this matters:
  Inside the SAME WM patient and SAME Bone Marrow niche, neither MYD88 genotype nor anatomical niche changes —
  ONLY the B-cell -> Plasma-cell differentiation state changes. Measuring how strongly this pure
  differentiation axis drives Homing Receptor (Module B) remodeling and correlates with WM-vs-MZL
  homing divergence provides direct human causal evidence for Master Regulator Coupling (Scenario C).
"""
from pathlib import Path
import os
import re
import json
import warnings
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings("ignore")

PROJ = str(Path(__file__).resolve().parent.parent)
PROC = os.path.join(PROJ, "data", "processed")
META = os.path.join(PROJ, "data", "metadata")
RES_W3 = os.path.join(PROJ, "results", "wp3_homing")
FIGS = os.path.join(PROJ, "figures")

with open(os.path.join(META, "five_module_genes.json"), "r", encoding="utf-8") as f:
    mod_json = json.load(f)["modules"]
modules = {mk: sorted(set(g for sg in mv["submodules"].values() for g in sg)) for mk, mv in mod_json.items()}
submodules = {sk: sorted(set(sg)) for mv in mod_json.values() for sk, sg in mv["submodules"].items()}
homing_strict = sorted(set(mod_json["Module_B_Homing_Adhesion"]["strict_receptors_only"]))

expr_qn = pd.read_pickle(os.path.join(PROC, "GPL570_meta_qn_genes.pkl"))
meta = pd.read_csv(os.path.join(PROC, "GPL570_meta_samples.csv"), index_col=0)

g17 = meta[meta["gse"] == "GSE171739"].copy()
# Extract patient ID from title (e.g., WM_CD19_12 -> WM_12)
def get_pid(title):
    t = str(title).upper()
    m = re.search(r'(WM|MGUS|CTRL)_(?:CD19|CD138)_(\d+)', t)
    return f"{m.group(1)}_{m.group(2)}" if m else t
g17["pid"] = g17["title"].apply(get_pid)
print("GSE171739 labels:", g17["label"].value_counts().to_dict())

# Find paired WM patients having BOTH CD19 and CD138!
wm19 = g17[g17["label"] == "WM_CD19"].set_index("pid")
wm138 = g17[g17["label"] == "WM_CD138"].set_index("pid")
shared_wm_pids = sorted(set(wm19.index) & set(wm138.index))
print(f"Matched SAME-PATIENT WM pairs (both CD19+ and CD138+ from same BM): n = {len(shared_wm_pids)} pairs!")

# Compute paired delta (CD138 - CD19) within same WM patients
X19_p = expr_qn[wm19.loc[shared_wm_pids, "title"].index.map(lambda pid: g17[(g17["pid"]==pid)&(g17["label"]=="WM_CD19")].index[0])] if False else None
gsm19 = [g17[(g17["pid"] == pid) & (g17["label"] == "WM_CD19")].index[0] for pid in shared_wm_pids]
gsm138 = [g17[(g17["pid"] == pid) & (g17["label"] == "WM_CD138")].index[0] for pid in shared_wm_pids]

X19 = expr_qn[gsm19].values
X138 = expr_qn[gsm138].values
diff_paired = X138 - X19  # genes x n_pairs
mean_diff_paired = pd.Series(diff_paired.mean(axis=1), index=expr_qn.index)
t_paired, p_paired = stats.ttest_rel(X138, X19, axis=1)
t_paired = pd.Series(np.nan_to_num(t_paired), index=expr_qn.index)
fdr_paired = pd.Series(multipletests(np.nan_to_num(p_paired, nan=1.0), method="fdr_bh")[1], index=expr_qn.index)

# Cross-entity vector in GPL570: WM_CD19 (all 36) vs MZL (SMZL + MALT, all 101) AND WM_CD138 vs MZL!
mzl_ids = meta.index[meta["label"].isin(["SMZL", "MALT_MultiSite", "MALT_Lung", "MALT_Gastric_Small"])]
wm19_all = meta.index[meta["label"] == "WM_CD19"]
wm138_all = meta.index[meta["label"] == "WM_CD138"]
mgus19_all = meta.index[meta["label"] == "IgM_MGUS_CD19"]
normb_all = meta.index[meta["label"].isin(["Normal_B_BM", "Normal_B_Tonsil_PB"])]
normpc_all = meta.index[meta["label"] == "Normal_PC_BM"]

lfc_wm19_mzl = expr_qn[wm19_all].mean(axis=1) - expr_qn[mzl_ids].mean(axis=1)
lfc_wm138_mzl = expr_qn[wm138_all].mean(axis=1) - expr_qn[mzl_ids].mean(axis=1)
lfc_wm19_mgus19 = expr_qn[wm19_all].mean(axis=1) - expr_qn[mgus19_all].mean(axis=1)
lfc_mgus19_normb = expr_qn[mgus19_all].mean(axis=1) - expr_qn[normb_all].mean(axis=1)

# 1. Quantify how many Strict Homing Receptors (Module B) are significantly shifted PURELY by CD19->CD138 differentiation inside the same WM BM!
hs_in = [g for g in homing_strict if g in expr_qn.index]
he_in = [g for g in modules["Module_B_Homing_Adhesion"] if g in expr_qn.index]
hc_in = [g for g in modules["Module_C_Diff_Identity_UPR"] if g in expr_qn.index]
ha_in = [g for g in modules["Module_A_Core_MYD88_Driver"] if g in expr_qn.index]

n_sig_hs = int((fdr_paired.loc[hs_in] < 0.05).sum())
n_sig_he = int((fdr_paired.loc[he_in] < 0.05).sum())
n_sig_hc = int((fdr_paired.loc[hc_in] < 0.05).sum())

r_hs_19, p_hs_19 = stats.spearmanr(mean_diff_paired.loc[hs_in], lfc_wm19_mzl.loc[hs_in])
r_hs_138, p_hs_138 = stats.spearmanr(mean_diff_paired.loc[hs_in], lfc_wm138_mzl.loc[hs_in])
r_he_138, p_he_138 = stats.spearmanr(mean_diff_paired.loc[he_in], lfc_wm138_mzl.loc[he_in])
r_all_138, p_all_138 = stats.spearmanr(mean_diff_paired, lfc_wm138_mzl)
r_all_19, p_all_19 = stats.spearmanr(mean_diff_paired, lfc_wm19_mzl)

print(f"\n=== SAME-PATIENT WM (CD138+ vs CD19+, n={len(shared_wm_pids)} BM pairs) PURE DIFFERENTIATION EFFECT ON HOMING ===")
print(f"  Strict Homing Receptors (Module B strict) significantly shifted by pure differentiation (FDR<0.05): {n_sig_hs}/{len(hs_in)} ({100*n_sig_hs/len(hs_in):.1f}%)")
print(f"  Extended Homing/Trafficking (Module B ext) significantly shifted by pure differentiation (FDR<0.05): {n_sig_he}/{len(he_in)} ({100*n_sig_he/len(he_in):.1f}%)")
print(f"  Diff/UPR (Module C) significantly shifted (FDR<0.05): {n_sig_hc}/{len(hc_in)} ({100*n_sig_hc/len(hc_in):.1f}%)")
print(f"  Spearman correlation [Same-Patient Diff (CD138-CD19)] vs [WM_CD138 - MZL]:")
print(f"    Strict Homing (n={len(hs_in)}): rho = {r_hs_138:.3f} (p = {p_hs_138:.2e})")
print(f"    Extended Homing (n={len(he_in)}): rho = {r_he_138:.3f} (p = {p_he_138:.2e})")
print(f"    Whole Transcriptome (20,801 genes): rho = {r_all_138:.3f} (p = {p_all_138:.2e})")
print(f"  Spearman correlation [Same-Patient Diff (CD138-CD19)] vs [WM_CD19 - MZL]:")
print(f"    Strict Homing (n={len(hs_in)}): rho = {r_hs_19:.3f} (p = {p_hs_19:.2e})")
print(f"    Whole Transcriptome (20,801 genes): rho = {r_all_19:.3f} (p = {p_all_19:.2e})")

hom_tbl = pd.DataFrame({
    "gene": hs_in,
    "SamePatient_WM_CD138_minus_CD19": mean_diff_paired.loc[hs_in].values,
    "t_paired": t_paired.loc[hs_in].values,
    "FDR_paired": fdr_paired.loc[hs_in].values,
    "LFC_WM19_vs_MZL": lfc_wm19_mzl.loc[hs_in].values,
    "LFC_WM138_vs_MZL": lfc_wm138_mzl.loc[hs_in].values,
}).sort_values("SamePatient_WM_CD138_minus_CD19")
print("\nTop Homing Receptors Remodeled Purely by Differentiation Inside the SAME WM Patient Bone Marrow:")
print(pd.concat([hom_tbl.head(10), hom_tbl.tail(10)]).round(3).to_string(index=False))
hom_tbl.to_csv(os.path.join(RES_W3, "GSE171739_SamePatient_WM_Diff_Remodels_Homing.csv"), index=False)

# 2. Trajectory Progression Table: Normal_B -> IgM_MGUS_CD19 -> WM_CD19 -> WM_CD138 vs SMZL vs MALT
groups_traj = [
    ("Normal_B_BM", meta.index[meta["label"] == "Normal_B_BM"]),
    ("Normal_B_Tonsil_PB", meta.index[meta["label"] == "Normal_B_Tonsil_PB"]),
    ("SMZL", meta.index[meta["label"] == "SMZL"]),
    ("MALT_All", meta.index[meta["label"].isin(["MALT_MultiSite", "MALT_Lung", "MALT_Gastric_Small"])]),
    ("IgM_MGUS_CD19", mgus19_all),
    ("WM_CD19", wm19_all),
    ("IgM_MGUS_CD138", meta.index[meta["label"] == "IgM_MGUS_CD138"]),
    ("WM_CD138", wm138_all),
    ("Normal_PC_BM", normpc_all),
]
Xz = expr_qn.sub(expr_qn.mean(axis=1), axis=0).div(expr_qn.std(axis=1, ddof=1).clip(lower=1e-6), axis=0)
traj_rows = []
for gname, gids in groups_traj:
    row = {"Group": gname, "n": len(gids)}
    for sk in ["A1_Myddosome_TLR_BTK", "A2a_Canonical_NFkB", "B1_BM_Homing_WM_Axis", "B2_MZ_Mucosal_Homing_MZL_Axis", "C1_MarginalZone_MBC_Identity", "C2_PlasmaCell_UPR_Secretory"]:
        gs = [g for g in submodules[sk] if g in Xz.index]
        row[sk] = Xz.loc[gs, gids].values.mean()
    traj_rows.append(row)
traj_df = pd.DataFrame(traj_rows).set_index("Group")
print("\n=== Complete B-Cell -> IgM-MGUS -> WM vs MZL Differentiation & Homing Trajectory (GPL570 Z-scores) ===")
print(traj_df.round(3).to_string())
traj_df.to_csv(os.path.join(RES_W3, "GPL570_NormalB_MGUS_WM_MZL_Trajectory.csv"))
