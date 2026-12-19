"""
Generate Publication-Grade Figure 7 (300 DPI PNG + Vector PDF) in figures_pub/:
  Figure7_Pharmacogenomic_Vulnerabilities_and_Causal_Drug_Decoupling.png / .pdf

6 Panels matching the exact Nature/Blood cohesive palette & typography of Figures 1-6:
  A: Real Primary Human Ex Vivo 64-Drug Viability (BloodCancerMultiOmics2017: Primary LPL/WM vs MZL)
  B: Real Project Score2 CRISPR Gene Essentiality (PCM n=20 vs B-NHL n=12: Diff/Kinases vs Zero-Essentiality Homing!)
  C: Lymphoid-Only Ridge Triad Vulnerability Heatmap (GPL570+Chapuy: WM19, WM138, MZL-Hi, C5/MCD, C1/BN2, C3/EZB)
  D: Homing vs Differentiation vs Drivers 3-Way CV R2 Variance Partitioning of Drug Sensitivity
  E: Human Single-Cell Intra-Clone WM (5/5 pts PC-like vs MBC-like) & Paired SMZL Spleen vs Blood (3/3 pts)
  F: Direct Causal Proof in Mouse Myd88-L252P (n=4 LPL_BM vs MALT_SG & Prdm1/Blimp1-KO Reversal on 13/20 Drugs)
"""
from pathlib import Path
import os
import warnings
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings("ignore")

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans", "Helvetica"],
    "font.size": 8.8,
    "axes.titlesize": 10.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.labelsize": 8.2,
    "ytick.labelsize": 8.2,
    "legend.fontsize": 7.6,
    "legend.frameon": True,
    "legend.framealpha": 0.93,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

PROJ = str(Path(__file__).resolve().parent.parent)
RES  = os.path.join(PROJ, "results", "wp7_pharma")
PUB  = os.path.join(PROJ, "figures_pub")
os.makedirs(PUB, exist_ok=True)

COL_WM   = "#6A3D9A"
COL_MZL  = "#1F78B4"
COL_MCD  = "#D95F02"
COL_BN2  = "#E6AB02"
COL_EQ   = "#1B9E77"
COL_RED  = "#C0392B"
COL_GRAY = "#7F8C8D"
COL_DARK = "#2C3E50"

def add_panel_label(ax, letter, x=-0.16, y=1.08):
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=13.5, fontweight="bold", va="top", ha="left", color="#111111")

fig, axes = plt.subplots(2, 3, figsize=(19.2, 11.4))

# ==============================================================================
# PANEL A: Real Primary Human Ex Vivo Drug Sensitivity (BloodCancerMultiOmics2017)
# ==============================================================================
ax = axes[0, 0]
exv = pd.read_csv(os.path.join(RES, "WP7_1A_PACE_PrimaryHuman_ExVivo_LPL_vs_MZL_and_MYD88.csv"))
sel_exv = [
    "thapsigargin", "AZD7762", "dasatinib", "AT13387", "PF 477736",
    "SCH 900776", "arsenic trioxide", "bortezomib", "fludarabine",
    "ibrutinib", "idelalisib", "everolimus", "BML-277"
]
sub_e = exv[exv["drug_name"].isin(sel_exv)].copy()
CLEAN_EXV_LBL = {
    "thapsigargin": "thapsigargin (SERCA / UPR)",
    "AZD7762": "AZD7762 (CHK1/2)",
    "dasatinib": "dasatinib (LYN / SRC)",
    "AT13387": "AT13387 (HSP90)",
    "PF 477736": "PF 477736 (CHK1/2)",
    "SCH 900776": "SCH 900776 (CHK1/CDK2)",
    "arsenic trioxide": "arsenic trioxide (ROS / ER)",
    "bortezomib": "bortezomib (Proteasome)",
    "fludarabine": "fludarabine (Purine)",
    "ibrutinib": "ibrutinib (BTK)",
    "idelalisib": "idelalisib (PI3Kδ)",
    "everolimus": "everolimus (mTOR)",
    "BML-277": "BML-277 (CHK2)",
}
sub_e["label"] = sub_e["drug_name"].map(lambda x: CLEAN_EXV_LBL.get(x, x))
sub_e = sub_e.sort_values("LPL_more_sens_vs_MZL_diff", ascending=True)
ya = np.arange(len(sub_e))
cols_a = [COL_WM if v > 0.10 else (COL_MZL if v < 0 else COL_GRAY) for v in sub_e["LPL_more_sens_vs_MZL_diff"]]
ax.barh(ya, sub_e["LPL_more_sens_vs_MZL_diff"], color=cols_a, edgecolor="black", lw=0.45)
for i, (_, r) in enumerate(sub_e.iterrows()):
    v = r["LPL_more_sens_vs_MZL_diff"]
    pv = r["p_LPL_vs_MZL"]
    star = "**" if pv < 0.01 else ("*" if pv < 0.05 else (f" (p={pv:.2f})" if pv < 0.08 else ""))
    if star:
        off = 0.018 if v >= 0 else -0.018
        ax.text(v + off, i, star, va="center", ha="left" if v >= 0 else "right", fontsize=8.0, fontweight="bold", color="#111111")
ax.axvline(0, color="black", lw=0.85)
ax.set_xlim(-0.18, 0.78)
ax.set_yticks(ya); ax.set_yticklabels(sub_e["label"], fontsize=8.0, fontweight="bold")
ax.set_xlabel("Ex Vivo Sensitivity Shift (MZL minus LPL Mean Viability)")
ax.set_title("Primary Human Ex Vivo 64-Drug Screen (PACE)\nLPL/WM (n=4; 3 MYD88+) vs MZL (n=6) [*p<0.05, **p<0.01]")
add_panel_label(ax, "A", x=-0.42)

# ==============================================================================
# PANEL B: Real Project Score2 CRISPR Gene Essentiality (PCM n=20 vs B-NHL n=12)
# ==============================================================================
ax = axes[0, 1]
cr = pd.read_csv(os.path.join(RES, "WP7_1B_ProjectScore2_CRISPR_Essentiality_Lymphoid.csv")).set_index("gene")
sel_cr = [
    # Plasma cell / WM switches
    "IRF4", "PRDM1", "XBP1", "CCND2", "NFKB1", "RELA",
    # Shared survival
    "MYC", "MCL1", "BCL2",
    # B-NHL / MZL switches & BCR-PI3K
    "EBF1", "PAX5", "BCL6", "PIK3CD", "SYK", "CD79B",
    # Homing receptors (ZERO essentiality control!)
    "CXCR4", "ITGA4", "S1PR1", "CCR6", "SELL", "CXCR5"
]
sub_cr = cr.loc[[g for g in sel_cr if g in cr.index]]
yb = np.arange(len(sub_cr))
ax.axvline(0, color="grey", ls="--", lw=0.8)
ax.axvspan(-0.35, 0.45, color="#ECF0F1", alpha=0.65, label="Non-Essential Zone (FC > −0.35)")
ax.scatter(sub_cr["CRISPR_FC_PCM"],  yb - 0.15, color=COL_WM,  s=56, marker="s", zorder=4, edgecolor="black", lw=0.4, label="Plasma Cell Myeloma (n=20)")
ax.scatter(sub_cr["CRISPR_FC_BNHL"], yb + 0.15, color=COL_MZL, s=60, marker="o", zorder=4, edgecolor="black", lw=0.4, label="B-Cell NHL (n=12)")
for i, (g, r) in enumerate(sub_cr.iterrows()):
    if r["p_PCM_vs_BNHL"] < 0.005:
        x_lo = min(r["CRISPR_FC_PCM"], r["CRISPR_FC_BNHL"])
        ax.text(x_lo - 0.10, i, "**" if r["p_PCM_vs_BNHL"] < 0.001 else "*", va="center", ha="right", fontsize=8.5, fontweight="bold", color=COL_RED)
# Subtle horizontal separators for gene groups
for sep_y in [5.5, 8.5, 14.5]:
    ax.axhline(sep_y, color="#BDC3C7", ls=":", lw=0.8)
ax.text(-3.75, 17.5, "All Homing\nReceptors:\nZero Intrinsic\nEssentiality", fontsize=7.6, fontweight="bold", color=COL_DARK,
        bbox=dict(boxstyle="round,pad=0.3", fc="#FDFEFE", ec=COL_GRAY))
ax.set_yticks(yb); ax.set_yticklabels(sub_cr.index, fontsize=7.8, fontweight="bold")
ax.invert_yaxis(); ax.set_xlim(-4.0, 0.75)
ax.set_xlabel("CRISPR Knockout Fitness Fold Change (More Negative = Essential)")
ax.set_title("Project Score2 CRISPR Knockout Essentiality\nLineage Switches & PIK3CD Essential; Homing Null")
ax.legend(loc="lower left", fontsize=7.2)
add_panel_label(ax, "B", x=-0.18)

# ==============================================================================
# PANEL C: Lymphoid-Only Ridge Triad Vulnerability Heatmap (GPL570 + Chapuy)
# ==============================================================================
ax = axes[0, 2]
mt = pd.read_csv(os.path.join(RES, "WP7_2B_AffyTriad_GroupMean_Sensitivity.csv"), index_col=0)
cv_b = pd.read_csv(os.path.join(RES, "WP7_2A_LymphoidOnly_Ridge_CV_Benchmark.csv")).set_index("drug")
sel_drg = [
    "Venetoclax", "Fludarabine", "Nutlin-3a", "Palbociclib", "WEE1_Inhibitor",
    "AZD7762", "Dasatinib", "Ibrutinib", "Lenalidomide", "Vorinostat",
    "Idelalisib", "Navitoclax", "Doxorubicin", "Trametinib", "Selumetinib", "AZD5363"
]
hm_df = mt[[d for d in sel_drg if d in mt.columns]].T
hm_df.columns = ["WM\nCD19+", "WM\nCD138+", "MZL\nMYD88-Hi", "MCD\n(C5)", "BN2\n(C1)", "EZB\n(C3)"]
hm_df.index = [f"{d.replace('_Inhibitor','i')} (ρ={cv_b.loc[d,'cv_rho_LymphoidOnly']:.2f})" for d in hm_df.index]
sns.heatmap(hm_df, cmap="RdBu_r", center=0, vmin=-1.3, vmax=1.3, annot=True, fmt=".2f",
            annot_kws={"size": 7.3}, ax=ax, cbar_kws={"label": "Lymphoid-Only Sensitivity Z (+ = More Sensitive)"})
ax.set_title("Lymphoid-Only Ridge Drug Map Across Triad\n(194 Heme Lines; CD19+→CD138+ Drops BTKi)")
ax.tick_params(axis="x", labelsize=8.0, rotation=0)
ax.tick_params(axis="y", labelsize=7.5)
add_panel_label(ax, "C", x=-0.38)

# ==============================================================================
# PANEL D: Homing vs Differentiation vs Drivers Variance Partitioning of Drug IC50
# ==============================================================================
ax = axes[1, 0]
vp = pd.read_csv(os.path.join(RES, "WP7_2C_DrugSensitivity_Homing_vs_Diff_VarPart.csv")).set_index("drug")
sel_vp = ["Fludarabine", "Venetoclax", "WEE1_Inhibitor", "Navitoclax", "Ibrutinib",
          "AZD7762", "Idelalisib", "Dasatinib", "AZD5363", "Dactolisib", "Trametinib"]
vps = vp.loc[[d for d in sel_vp if d in vp.index]]
yd = np.arange(len(vps))
sh  = vps["Shared_Coupled"].values * 100
uC  = vps["Unique_C_DiffUPR"].values * 100
uAD = vps["Unique_AD_Drivers"].values * 100
uB  = vps["Unique_B_Homing"].values * 100
ax.barh(yd, sh,  color=COL_BN2, edgecolor="black", lw=0.4, label="Coupled / Shared (B ∩ C ∩ A/D)")
ax.barh(yd, uC,  left=sh, color=COL_WM, edgecolor="black", lw=0.4, label="Unique Diff./UPR (Mod C)")
ax.barh(yd, uAD, left=sh+uC, color=COL_RED, edgecolor="black", lw=0.4, label="Unique Drivers (Mod A+D)")
ax.barh(yd, uB,  left=sh+uC+uAD, color=COL_MZL, edgecolor="black", lw=0.4, label="Unique Homing (Mod B)")
for i in range(len(yd)):
    tot = sh[i] + uC[i] + uAD[i] + uB[i]
    ax.text(tot + 1.2, i, f"uB={uB[i]:.1f}%", va="center", ha="left", fontsize=7.6, fontweight="bold", color=COL_MZL)
ax.set_yticks(yd); ax.set_yticklabels([d.replace("_Inhibitor", "i") for d in vps.index], fontsize=8.2, fontweight="bold")
ax.invert_yaxis(); ax.set_xlim(0, 128)
ax.set_xlabel("Cross-Validated Variance Explained in Drug Sensitivity (CV R², %)")
ax.set_title("Homing vs Differentiation Control of Drug Sensitivity\nCore Drugs: uB = 2.0–3.6% (MEK Exception: GPCR–MAPK)")
ax.legend(loc="lower right", fontsize=7.0)
add_panel_label(ax, "D", x=-0.28)

# ==============================================================================
# PANEL E: Human Single-Cell Intra-Clone WM (n=5) & Paired SMZL Spleen vs Blood (n=3)
# ==============================================================================
ax = axes[1, 1]
sc_d = pd.read_csv(os.path.join(RES, "WP7_2E_HumanSingleCell_IntraCloneWM_and_PairedSMZL_DrugShift.csv"))
sel_sc = ["Lenalidomide", "Dactolisib", "AZD5363", "Taselisib", "Trametinib",
          "Vorinostat", "Venetoclax", "Navitoclax", "Doxorubicin", "Fludarabine", "Idelalisib", "Ibrutinib"]
scs = sc_d[sc_d["drug"].isin(sel_sc)].copy()
scs = scs.sort_values("WM_PClike_minus_MBClike", ascending=False)
ye = np.arange(len(scs))
ax.axvline(0, color="black", lw=0.85)
ax.barh(ye - 0.18, scs["WM_PClike_minus_MBClike"], height=0.35, color=COL_WM, edgecolor="black", lw=0.4,
        label="WM Intra-Clone: PC-like minus MBC-like (n=5 pts)")
ax.barh(ye + 0.18, scs["SMZL_Spleen_minus_Blood"], height=0.35, color=COL_MCD, edgecolor="black", lw=0.4,
        label="SMZL Paired Clone: Spleen minus Blood (n=3 pts)")
for i, (_, r) in enumerate(scs.iterrows()):
    if r["WM_paired_p"] < 0.05:
        v = r["WM_PClike_minus_MBClike"]
        ax.text(v + (0.06 if v >= 0 else -0.06), i - 0.18, "*", va="center", ha="left" if v >= 0 else "right", fontsize=10, fontweight="bold", color=COL_WM)
    if r["SMZL_paired_p"] < 0.05:
        v = r["SMZL_Spleen_minus_Blood"]
        ax.text(v + (0.06 if v >= 0 else -0.06), i + 0.18, "*", va="center", ha="left" if v >= 0 else "right", fontsize=10, fontweight="bold", color=COL_MCD)
ax.set_yticks(ye); ax.set_yticklabels(scs["drug"], fontsize=8.2, fontweight="bold")
ax.invert_yaxis(); ax.set_xlim(-1.52, 2.08)
ax.set_xlabel("Paired Patient-Level Drug Sensitivity Shift (Δ Z; *paired p<0.05)")
ax.set_title("Human Single-Cell Intra-Clone & Niche Drug Shifts\nWM PC-Subclone Escapes BTKi (5/5) → IMiD; Spleen Sensitizes SMZL")
ax.legend(loc="lower right", fontsize=7.0)
add_panel_label(ax, "E", x=-0.26)

# ==============================================================================
# PANEL F: Direct Causal Proof in Mouse Myd88-L252P (n=4 LPL_BM & Blimp1-KO Reversal!)
# ==============================================================================
ax = axes[1, 2]
md = pd.read_csv(os.path.join(RES, "WP7_2F_Mouse_Myd88L252P_Causal_DrugShift_Summary.csv"))
rev = md[md["Blimp1KO_reverses_LPL_direction"]].copy()
rev = rev.sort_values("LPL_minus_MALT", ascending=False)
yf = np.arange(len(rev))
ax.axvline(0, color="black", lw=0.85)
ax.barh(yf - 0.18, rev["LPL_minus_MALT"], height=0.35, color=COL_WM, edgecolor="black", lw=0.4,
        label="Myd88-L252P LPL_BM (n=4 mice) minus MALT_SG")
ax.barh(yf + 0.18, rev["Blimp1KO_minus_MALT"], height=0.35, color=COL_EQ, edgecolor="black", lw=0.4,
        label="Blimp1-KO (Same Myd88-L252P & SG) minus MALT_SG")
for i, (_, r) in enumerate(rev.iterrows()):
    if r["p_4mice"] < 0.05:
        v = r["LPL_minus_MALT"]
        ax.text(v + (0.06 if v >= 0 else -0.06), i - 0.18, f"{r['LPL_4mice_conc']}*", va="center",
                ha="left" if v >= 0 else "right", fontsize=7.1, fontweight="bold", color=COL_WM)
ax.set_yticks(yf); ax.set_yticklabels([d.replace("_Inhibitor", "i") for d in rev["drug"]], fontsize=8.2, fontweight="bold")
ax.set_ylim(len(rev) + 1.05, -0.65); ax.set_xlim(-2.45, 2.38)
ax.set_xlabel("Predicted Drug Sensitivity Shift (Δ Z; *4-Mouse p<0.05)")
ax.set_title("Genetic Prdm1/Blimp1-KO Causally Reverses Drug Axis\n13/20 Core Drugs Flipped on Identical Myd88-L252P & Organ")
ax.legend(loc="lower right", fontsize=6.9)
add_panel_label(ax, "F", x=-0.26)

plt.tight_layout(w_pad=3.2, h_pad=2.8)
out_png = os.path.join(PUB, "Figure7_Pharmacogenomic_Vulnerabilities_and_Causal_Drug_Decoupling.png")
out_pdf = os.path.join(PUB, "Figure7_Pharmacogenomic_Vulnerabilities_and_Causal_Drug_Decoupling.pdf")
fig.savefig(out_png, dpi=300, bbox_inches="tight")
fig.savefig(out_pdf, bbox_inches="tight")
plt.close(fig)
print(f"Saved Figure 7 -> {out_png} & .pdf", flush=True)
