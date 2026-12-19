"""Generate Fig4c: Direct Human Same-Patient / Same-Niche Causal Evidence of
Differentiation-Homing Coupling (GSE171739 32 paired BM WM CD19+/CD138+ &
GSE235723 12,058 single-cell clonal MYD88-L265P WM B cells + MYD88 L265P vs WT PROGENy).
"""
from pathlib import Path
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

PROJ = str(Path(__file__).resolve().parent.parent)
RES_W3 = os.path.join(PROJ, "results", "wp3_homing")
RES_SC = os.path.join(PROJ, "results", "wp4_singlecell")
FIGS = os.path.join(PROJ, "figures")

hom17 = pd.read_csv(os.path.join(RES_W3, "GSE171739_SamePatient_WM_Diff_Remodels_Homing.csv"))
traj = pd.read_csv(os.path.join(RES_W3, "GPL570_NormalB_MGUS_WM_MZL_Trajectory.csv"), index_col=0)
intra = pd.read_csv(os.path.join(RES_SC, "GSE235723_IntraClone_MYD88L265P_Diff_Homing_Coupling.csv"))
prog235 = pd.read_csv(os.path.join(RES_SC, "GSE235723_WM_L265P_vs_WT_vs_HD_PROGENy.csv"), index_col=0)

fig, axes = plt.subplots(2, 2, figsize=(15, 11), dpi=220)

# Panel A: GSE171739 Same-Patient BM WM (CD138+ minus CD19+, n=32 pairs) Homing Remodeling
ax = axes[0, 0]
top_h17 = pd.concat([hom17.head(10), hom17.tail(10)]).drop_duplicates("gene")
cols_a = ["#e74c3c" if v > 0 else "#2980b9" for v in top_h17["SamePatient_WM_CD138_minus_CD19"]]
yp = np.arange(len(top_h17))
ax.barh(yp, top_h17["SamePatient_WM_CD138_minus_CD19"], color=cols_a, edgecolor="black", linewidth=0.5)
for i, (_, r) in enumerate(top_h17.iterrows()):
    if r["FDR_paired"] < 0.05:
        off = 0.06 if r["SamePatient_WM_CD138_minus_CD19"] > 0 else -0.14
        ax.text(r["SamePatient_WM_CD138_minus_CD19"] + off, i, "*", va="center", fontsize=11, fontweight="bold")
ax.set_yticks(yp); ax.set_yticklabels(top_h17["gene"], fontsize=8.5)
ax.axvline(0, color="black", lw=0.8)
ax.set_xlabel("Paired Log2 Shift: WM CD138+ minus WM CD19+ (Same BM Niche)")
ax.set_title("A. Same-Patient WM Differentiation Remodels Homing\n(GSE171739, n=32 pairs; *FDR<0.05; Genome-wide vs WM-MZL ρ=0.346)")

# Panel B: Complete Normal B -> MZL -> IgM-MGUS -> WM Differentiation Trajectory (GPL570)
ax = axes[0, 1]
order_g = ["Normal_B_Tonsil_PB", "SMZL", "MALT_All", "WM_CD19", "IgM_MGUS_CD19", "IgM_MGUS_CD138", "WM_CD138", "Normal_PC_BM"]
t_sub = traj.loc[[g for g in order_g if g in traj.index], ["B1_BM_Homing_WM_Axis", "B2_MZ_Mucosal_Homing_MZL_Axis", "C1_MarginalZone_MBC_Identity", "C2_PlasmaCell_UPR_Secretory"]]
x_pos = np.arange(len(t_sub))
ax.plot(x_pos, t_sub["C2_PlasmaCell_UPR_Secretory"], "o-", color="#8e44ad", lw=2.3, ms=7, label="C2: Plasma/UPR/Secretory")
ax.plot(x_pos, t_sub["C1_MarginalZone_MBC_Identity"], "s-", color="#27ae60", lw=2.3, ms=6.5, label="C1: Marginal Zone / MBC")
ax.plot(x_pos, t_sub["B2_MZ_Mucosal_Homing_MZL_Axis"], "^--", color="#2980b9", lw=1.8, ms=6.5, label="B2: MZ/Mucosal Homing")
ax.plot(x_pos, t_sub["B1_BM_Homing_WM_Axis"], "d--", color="#e74c3c", lw=1.8, ms=6.5, label="B1: BM/WM Homing")
ax.axhline(0, color="grey", ls=":", lw=0.8)
ax.set_xticks(x_pos); ax.set_xticklabels(t_sub.index, rotation=28, ha="right", fontsize=8)
ax.set_ylabel("Mean Z-Score (GPL570 Harmonized)")
ax.set_title("B. B-Cell -> MZL -> IgM-MGUS -> WM Trajectory\n(Homing Axis B2/B1 Co-Tracks Differentiation C1/C2)")
ax.legend(fontsize=8, loc="upper left")

# Panel C: Single-Cell Intra-Clone Coupling Inside MYD88 L265P+ WM (GSE235723, 12,058 cells)
ax = axes[1, 0]
top_sc = pd.concat([intra.head(10), intra.tail(10)]).drop_duplicates("homing_receptor")
cols_c = ["#e74c3c" if v > 0 else "#2980b9" for v in top_sc["within_clone_spearman_rho"]]
ypc = np.arange(len(top_sc))
ax.barh(ypc, top_sc["within_clone_spearman_rho"], color=cols_c, edgecolor="black", linewidth=0.5)
for i, (_, r) in enumerate(top_sc.iterrows()):
    sig_txt = f" ({int(r['n_patients_same_sign'])}/{int(r['n_patients_tested'])})" if r["FDR"] < 0.05 else ""
    if sig_txt:
        x_t = r["within_clone_spearman_rho"] + (0.003 if r["within_clone_spearman_rho"] > 0 else -0.003)
        ha = "left" if r["within_clone_spearman_rho"] > 0 else "right"
        ax.text(x_t, i, sig_txt, va="center", ha=ha, fontsize=7.5)
ax.set_yticks(ypc); ax.set_yticklabels(top_sc["homing_receptor"], fontsize=8.5)
ax.axvline(0, color="black", lw=0.8)
ax.set_xlim(-0.115, 0.115)
ax.set_xlabel("Within-Clone Spearman ρ with Diff Axis (C2 PC/UPR minus C1 MBC/MZ)")
n_sig_01 = int((intra["FDR"] < 0.01).sum())
ax.set_title(f"C. Intra-Clone Single-Cell Homing Coupling in MYD88 L265P+ WM\n(GSE235723, 15,005 Pure Clonal BM Cells, 5 Pts; {n_sig_01}/{len(intra)} FDR<0.01)")

# Panel D: Same-Niche Human Single-Cell Genotype Effect: MYD88 L265P WM vs MYD88 WT WM vs HD BM
ax = axes[1, 1]
sns.heatmap(prog235.T, cmap="RdBu_r", center=0, annot=True, fmt=".1f", ax=ax, cbar_kws={"label": "PROGENy Activity (ULM)"})
ax.set_title("D. Same-Niche Human BM Pure B-Cell Genotype Effect\n(GSE235723: MYD88 L265P vs MYD88 WT WM vs Healthy BM)")
ax.tick_params(axis="x", rotation=18, labelsize=8.5)

plt.tight_layout()
out_fp = os.path.join(FIGS, "Fig4c_Human_WithinPatient_Diff_Homing_Coupling.png")
plt.savefig(out_fp, dpi=220); plt.close()
print("Saved figure ->", out_fp)
