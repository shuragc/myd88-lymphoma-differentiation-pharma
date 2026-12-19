"""
Generate Two Publication-Grade WP8 Figures (300 DPI PNG + Vector PDF) in figures_pub/:
  - Figure8_WP8_Factorial_MYD88_MALT_Subarms_and_CLL_Anchor.png / .pdf
  - Figure9_WP8_ZeroHoming_3Class_Classifier_and_CrossEntity_ExVivo_Pharma.png / .pdf

Cohesive Nature / Blood palette & typography matching Figures 1-7.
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
    "font.size": 8.6,
    "axes.titlesize": 10.0,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "legend.fontsize": 7.5,
    "legend.frameon": True,
    "legend.framealpha": 0.94,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

PROJ = str(Path(__file__).resolve().parent.parent)
RES  = os.path.join(PROJ, "results", "wp8_factorial_cll")
PUB  = os.path.join(PROJ, "figures_pub")
os.makedirs(PUB, exist_ok=True)

COL_WM    = "#6A3D9A"
COL_WMWT  = "#C0392B"
COL_MZL   = "#1F78B4"
COL_CLL   = "#1B9E77"
COL_MCD   = "#D95F02"
COL_GOLD  = "#E6AB02"
COL_GRAY  = "#7F8C8D"
COL_DARK  = "#2C3E50"

def add_panel_label(ax, letter, x=-0.16, y=1.09):
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=13.5, fontweight="bold", va="top", ha="left", color="#111111")

# ==============================================================================
# FIGURE 8: 2x2 Factorial MYD88 Decoupling, MALT 4a/4b & CLL Orthogonal Anchor
# ==============================================================================
print("=== Generating Figure 8 ===", flush=True)
fig8, axes8 = plt.subplots(2, 3, figsize=(19.6, 11.8))

# --- Panel A: Type-III Marginal Variance Decomposition (Lineage/COO vs MYD88 vs Interaction) ---
ax = axes8[0, 0]
p2x2 = pd.read_csv(os.path.join(RES, "WP8_Model8_2_Type3_PERMANOVA_2x2.csv")).set_index("Design")
meth_coo = pd.read_csv(os.path.join(RES, "WP8_Model8_4b_PACE_450K_Methylation_COO_vs_MYD88.csv")).set_index("Factor")

cats_a = [
    "DNA 2x2 WM vs M-CLL\n(All 16 Submod, n=71)",
    "DNA 2x2 WM vs M-CLL\n(Zero-Homing 13, n=71)",
    "DNA 2x2 CLL vs DLBCL\n(All 16 Submod, n=497)",
    "DNA 2x2 CLL vs DLBCL\n(Zero-Homing 13, n=497)",
    "PACE 450K CLL Methylome\n(5,000 CpGs, n=178)",
]
v_ent = [
    100 * p2x2.loc["DNA_2x2_BM_WM_vs_MCLL_All16", "Marginal_R2_Entity"],
    100 * p2x2.loc["DNA_2x2_BM_WM_vs_MCLL_NoHoming13", "Marginal_R2_Entity"],
    100 * p2x2.loc["DNA_2x2_CLL_vs_DLBCL_All16", "Marginal_R2_Entity"],
    100 * p2x2.loc["DNA_2x2_CLL_vs_DLBCL_NoHoming13", "Marginal_R2_Entity"],
    100 * meth_coo.loc["IGHV_CellOfOrigin (M vs U)", "Marginal_R2"],
]
v_m88 = [
    100 * p2x2.loc["DNA_2x2_BM_WM_vs_MCLL_All16", "Marginal_R2_MYD88"],
    100 * p2x2.loc["DNA_2x2_BM_WM_vs_MCLL_NoHoming13", "Marginal_R2_MYD88"],
    100 * p2x2.loc["DNA_2x2_CLL_vs_DLBCL_All16", "Marginal_R2_MYD88"],
    100 * p2x2.loc["DNA_2x2_CLL_vs_DLBCL_NoHoming13", "Marginal_R2_MYD88"],
    100 * meth_coo.loc["MYD88_Genotype (Pos n=4 vs WT)", "Marginal_R2"],
]
v_int = [
    100 * p2x2.loc["DNA_2x2_BM_WM_vs_MCLL_All16", "Marginal_R2_Interaction"],
    100 * p2x2.loc["DNA_2x2_BM_WM_vs_MCLL_NoHoming13", "Marginal_R2_Interaction"],
    100 * p2x2.loc["DNA_2x2_CLL_vs_DLBCL_All16", "Marginal_R2_Interaction"],
    100 * p2x2.loc["DNA_2x2_CLL_vs_DLBCL_NoHoming13", "Marginal_R2_Interaction"],
    100 * meth_coo.loc["TP53_Genotype", "Marginal_R2"],
]
ya = np.arange(len(cats_a))
h = 0.26
ax.barh(ya + h, v_ent, height=h, color=COL_WM, edgecolor="black", lw=0.45, label="Entity / Cell-of-Origin (All p=0.001)")
ax.barh(ya,     v_m88, height=h, color=COL_MCD, edgecolor="black", lw=0.45, label="MYD88 Genotype Main Effect (n.s.)")
ax.barh(ya - h, v_int, height=h, color=COL_GOLD, edgecolor="black", lw=0.45, label="Entity×MYD88 Interaction (or TP53 in 450K)")
for i in range(len(cats_a)):
    ax.text(v_ent[i] + 0.25, ya[i] + h, f"{v_ent[i]:.1f}%***", va="center", ha="left", fontsize=7.6, fontweight="bold", color=COL_WM)
    ax.text(v_m88[i] + 0.25, ya[i],     f"{v_m88[i]:.2f}%", va="center", ha="left", fontsize=7.2, color=COL_MCD)
    tag_i = f"{v_int[i]:.2f}%*" if i == 1 else f"{v_int[i]:.2f}%"
    ax.text(v_int[i] + 0.25, ya[i] - h, tag_i, va="center", ha="left", fontsize=7.2, color="#8A6500")
ax.set_yticks(ya); ax.set_yticklabels(cats_a, fontsize=8.0, fontweight="bold")
ax.invert_yaxis()
ax.set_xlim(0, 19.8)
ax.set_xlabel("Type-III Marginal Variance Explained (Partial R², %)")
ax.set_title("2×2 Factorial Entity vs MYD88 & 450K Methylome\nLineage / COO Dominates 6–24× Over MYD88 Genotype")
ax.legend(loc="center right", bbox_to_anchor=(0.99, 0.44), fontsize=7.0)
add_panel_label(ax, "A", x=-0.34)

# --- Panel B: Cross-Entity MYD88 L265P & MALT Genetic Driver PROGENy + Master TF Heatmap ---
ax = axes8[0, 1]
prog_v = pd.read_csv(os.path.join(RES, "WP8_Model8_3_CrossEntity_MYD88_and_MALT_PROGENy.csv"), index_col=0)
tf_v   = pd.read_csv(os.path.join(RES, "WP8_Model8_3_CrossEntity_MYD88_and_MALT_MasterTF.csv"), index_col=0)
row_order = [
    ("WM_MYD88_L265P_vs_WT",         "WM: L265P vs WT\n(GSE235723 BM)"),
    ("CLL_MYD88_MUT_vs_MCLL_WT",     "CLL: MYD88+ vs M-CLL\n(PACE CD19+)"),
    ("DLBCL_MYD88_L265P_vs_WT",      "DLBCL: L265P vs WT\n(Schmitz WES)"),
    ("MALT_Zenodo_BIRC3MALT1_vs_DN", "MALT 4a: BIRC3::MALT1\n(Zenodo 8-Organ)"),
    ("MALT_GSE13314_MALT1Tx_vs_Neg", "MALT 4a: MALT1-Tx+\n(GSE13314 Lung)"),
    ("MALT_Zenodo_TNFAIP3_vs_DN",    "MALT 4a: TNFAIP3-MUT\n(Zenodo)"),
]
p_cols = ["NFkB", "JAK-STAT", "PI3K", "MAPK", "p53"]
t_cols = ["PAX5", "LEF1", "PRDM1", "IRF4", "XBP1", "NFKB1", "MYC"]
hm_df = pd.concat([prog_v.loc[[r[0] for r in row_order], p_cols],
                   tf_v.loc[[r[0] for r in row_order], t_cols]], axis=1)
hm_df.index = [r[1] for r in row_order]
sns.heatmap(hm_df, ax=ax, cmap="RdBu_r", center=0, vmin=-8, vmax=8, annot=True, fmt=".1f",
            annot_kws={"size": 7.0, "weight": "bold"}, linewidths=0.5, linecolor="white",
            cbar_kws={"label": "ULM Activity Score (t-stat)", "shrink": 0.78})
ax.axvline(len(p_cols), color="#111111", lw=1.8)
ax.text(len(p_cols)/2, -0.18, "PROGENy Pathways", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=COL_DARK)
ax.text(len(p_cols) + len(t_cols)/2, -0.18, "CollecTRI Master TFs", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=COL_WM)
ax.set_xticklabels(ax.get_xticklabels(), rotation=40, ha="right", fontsize=7.6, fontweight="bold")
ax.set_yticklabels(ax.get_yticklabels(), rotation=0, fontsize=7.5, fontweight="bold")
ax.set_title("Context-Dependent MYD88 L265P & MALT 4a Signaling\nUniversal JAK-STAT vs WM-Exclusive PRDM1+ / PAX5-", pad=26)
add_panel_label(ax, "B", x=-0.30, y=1.13)

# --- Panel C: MYD88-WT MALT Genetic 二分层 (Sub-arm 4a vs 4b vs WM) & PFS ---
ax = axes8[0, 2]
nest = pd.read_csv(os.path.join(RES, "WP8_Model8_1_Nested_MALT_Subarm4a_vs_4b_vs_WM.csv")).set_index("Submodule")
pfs_m = pd.read_csv(os.path.join(RES, "WP8_Zenodo_MALT_Subarm4a_vs_4b_PFS.csv")).set_index("Comparison")
sel_sm = [
    ("A2a_Canonical_NFkB", "A2a Canonical NF-κB"),
    ("A2b_NonCanonical_NFkB", "A2b Non-Can. NF-κB"),
    ("A1_Myddosome_TLR_BTK", "A1 Myddosome/BTK"),
    ("C1_MarginalZone_MBC_Identity", "C1 MZ/MBC Identity"),
    ("C2_PlasmaCell_UPR_Secretory", "C2 Plasma/UPR"),
    ("D1_BCR_PI3K_AKT_mTOR", "D1 BCR/PI3K/mTOR"),
    ("D3_NOTCH_Signaling", "D3 NOTCH Signaling"),
]
yc = np.arange(len(sel_sm))
hc = 0.27
g_tx_vs_neg = [nest.loc[k, "GPL570_MALT1TxPos_vs_TxNeg_g"] for k, _ in sel_sm]
g_wm_vs_txp = [nest.loc[k, "GPL570_WM19_vs_MALT1TxPos_g"] for k, _ in sel_sm]
g_wm_vs_txn = [nest.loc[k, "GPL570_WM19_vs_MALT1TxNeg_g"] for k, _ in sel_sm]
ax.barh(yc + hc, g_tx_vs_neg, height=hc, color=COL_MCD, edgecolor="black", lw=0.45, label="MALT 4a (MALT1-Tx+) vs 4b (Tx-)")
ax.barh(yc,      g_wm_vs_txp, height=hc, color=COL_WM, edgecolor="black", lw=0.45, label="WM_CD19+ vs MALT 4a (MALT1-Tx+)")
ax.barh(yc - hc, g_wm_vs_txn, height=hc, color=COL_MZL, edgecolor="black", lw=0.45, label="WM_CD19+ vs MALT 4b (MALT1-Tx-)")
ax.axvline(0, color="black", lw=0.8)
ax.axvspan(-0.5, 0.5, color=COL_CLL, alpha=0.12, zorder=0)
# Annotate A2a TOST equivalence & C2 divergence
ax.annotate("TOST Equiv!\ng=-0.005, p=0.020", xy=(0.0, 0.0), xytext=(1.35, -0.18),
            fontsize=7.1, fontweight="bold", color=COL_CLL,
            arrowprops=dict(arrowstyle="->", color=COL_CLL, lw=1.0),
            bbox=dict(boxstyle="round,pad=0.20", fc="#E8F8F5", ec=COL_CLL, lw=0.7))
ax.annotate("MALT1-Tx+ suppresses C2\n(g=-1.14, p=0.002)", xy=(-1.14, 4.27), xytext=(-2.95, 4.95),
            fontsize=7.0, fontweight="bold", color=COL_MCD,
            arrowprops=dict(arrowstyle="->", color=COL_MCD, lw=0.9))
# PFS badge from Zenodo 8-organ MALT
p_birc3 = pfs_m.loc["BIRC3_MALT1_Pos_vs_Neg", "LogRank_p"]
p_4a    = pfs_m.loc["Subarm4a_GeneticNFkB_vs_4b_DN", "LogRank_p"]
ax.text(0.02, 0.03,
        f"Zenodo MALT PFS (n=88):\nBIRC3::MALT1+ vs -: p={p_birc3:.4f}\nSub-arm 4a vs 4b: p={p_4a:.4f}\n(vs Homing B1/B2: p=0.613)",
        transform=ax.transAxes, ha="left", va="bottom", fontsize=6.9, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.28", fc="#FEF9E7", ec=COL_GOLD, lw=0.9))
ax.set_yticks(yc); ax.set_yticklabels([lbl for _, lbl in sel_sm], fontsize=8.0, fontweight="bold")
ax.invert_yaxis()
ax.set_xlim(-3.1, 3.25)
ax.set_xlabel("Standardized Effect Size (Hedges' g; green band = TOST |g|<0.5)")
ax.set_title("MYD88-WT MALT Sub-arm 4a vs 4b Stratification\nMALT1-Tx+ Phenocopies WM NF-κB Yet Blocks PC/UPR")
ax.legend(loc="upper left", fontsize=6.6)
add_panel_label(ax, "C", x=-0.28)

# --- Panel D: CLL Orthogonal Triangulation (Homing Ablation & 3-Way VarPart across 3 Platforms) ---
ax = axes8[1, 0]
d84 = pd.read_csv(os.path.join(RES, "WP8_Model8_4a_CLL_Triangulation_HomingAblation_VarPart.csv"))
sc2_p = os.path.join(RES, "WP8_SC2_Human4Entity_SingleCell_HomingAblation_VarPart.csv")
sc2 = pd.read_csv(sc2_p) if os.path.exists(sc2_p) else pd.DataFrame()

rows_d = []
map_d84 = [
    ("NanoString_LPL_vs_CLL", "NanoString: LPL vs CLL\n(Zero-Batch, n=43)"),
    ("GPL570_WM_CD19_vs_CLL_PB_All", "GPL570: WM_CD19 vs CLL\n(Same BM/PB, n=224)"),
    ("GPL570_DiD_NormalCD19Anchored_WM_vs_CLL", "GPL570 DiD: WM vs CLL\n(Normal-CD19 Anchored)"),
    ("GPL570_MZL_MYD88Hi_vs_CLL_PB", "GPL570: MZL-Hi vs CLL\n(n=229)"),
]
for k, lbl in map_d84:
    r = d84[d84["Comparison"] == k].iloc[0]
    rows_d.append((lbl, 100*r["R2_Full"], 100*r["R2_HardAblate_Homing"], 100*r["VP_Unique_B"], r["CV_AUC_ResidHoming_RF"], r["Perm_p_Homing"]))
if len(sc2) > 0:
    for k, lbl in [
        ("scRNA_Same10x3p_WM_L265P_vs_CLL_Day0", "scRNA 10x3': WM L265P vs CLL\n(Pure Clonal, Same Chem.)"),
        ("scRNA_Same10x3p_WM_WT_vs_CLL_Day0",    "scRNA 10x3': WM WT vs CLL\n(Pure Clonal, Same Chem.)"),
    ]:
        sub_s = sc2[sc2["Comparison"] == k]
        if len(sub_s):
            r = sub_s.iloc[0]
            rows_d.append((lbl, 100*r["R2_Full"], 100*r["R2_HardAblate_Homing"], 100*r["VP_Unique_B"], r["CV_AUC_ResidHoming_RF"], r["Perm_p_Homing"]))

yd = np.arange(len(rows_d))
hd = 0.28
ax.barh(yd + hd, [x[1] for x in rows_d], height=hd, color=COL_DARK, edgecolor="black", lw=0.45, label="Full Transcriptome PERMANOVA R²")
ax.barh(yd,      [x[2] for x in rows_d], height=hd, color=COL_CLL, edgecolor="black", lw=0.45, label="Hard-Delete ALL Homing Genes R²")
ax.barh(yd - hd, [x[3] for x in rows_d], height=hd, color=COL_WMWT, edgecolor="black", lw=0.45, label="Unique Homing Variance (VarPart uB)")
for i, x in enumerate(rows_d):
    xmax = max(x[1], x[2])
    ax.text(xmax + 0.8, yd[i] + 0.08, f"Resid RF AUC={x[4]:.3f} | uB={x[3]:.1f}% (p={x[5]:.2f})",
            va="center", ha="left", fontsize=6.9, fontweight="bold", color="#222222")
ax.set_yticks(yd); ax.set_yticklabels([x[0] for x in rows_d], fontsize=7.6, fontweight="bold")
ax.invert_yaxis()
ax.set_xlim(0, 68)
ax.set_xlabel("Variance Explained (%)")
ax.set_title("CLL Same-Compartment Orthogonal Triangulation\nDeleting Homing Never Reduces WM↔CLL Separation")
ax.legend(loc="lower right", fontsize=6.9)
add_panel_label(ax, "D", x=-0.34)

# --- Panel E: Dual-Layer DNA Methylation (PACE 450K CLL PCA + GSE237299 MCF1/MCF2 Inset) ---
ax = axes8[1, 1]
pca_m = pd.read_csv(os.path.join(RES, "WP8_Model8_4b_PACE_450K_PCA_Coords.csv"), index_col=0)
m_wt = pca_m[(pca_m["IGHV"] == "M") & (pca_m["MYD88"] == 0)]
u_wt = pca_m[(pca_m["IGHV"] == "U") & (pca_m["MYD88"] == 0)]
m88  = pca_m[pca_m["MYD88"] == 1]
ax.scatter(m_wt["PC1"], m_wt["PC2"], c=COL_CLL, s=26, alpha=0.68, edgecolors="white", lw=0.35, label=f"M-CLL MYD88-WT (n={len(m_wt)})")
ax.scatter(u_wt["PC1"], u_wt["PC2"], c=COL_MZL, s=26, alpha=0.68, edgecolors="white", lw=0.35, label=f"U-CLL MYD88-WT (n={len(u_wt)})")
ax.scatter(m88["PC1"],  m88["PC2"],  c=COL_WM,  s=115, marker="*", edgecolors="black", lw=0.7, zorder=6, label=f"MYD88+ CLL (n={len(m88)})")
# Plot centroids
for df_c, col_c, nm_c in [(m_wt, COL_CLL, "M-CLL\ncentroid"), (u_wt, COL_MZL, "U-CLL\ncentroid")]:
    cx, cy = df_c["PC1"].mean(), df_c["PC2"].mean()
    ax.scatter([cx], [cy], c=col_c, s=90, marker="D", edgecolors="black", lw=1.0, zorder=5)
ax.text(0.02, 0.98,
        "PACE 450K Type-III PERMANOVA:\n"
        "- IGHV (M vs U): R²=12.14% (p=0.001)\n"
        "- MYD88 (Pos vs WT): R²=0.51% (p=0.57)\n"
        "- Dist(MYD88+ to M-CLL)=21.5 vs U-CLL=38.5",
        transform=ax.transAxes, ha="left", va="top", fontsize=6.9, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.28", fc="#F4F6F7", ec=COL_DARK, lw=0.8))
ax.text(0.98, 0.02,
        "GSE237299 (Blood Adv 2026) Superfamily:\n"
        "CLL (57/57) & LPL (14/14) -> MCF1\n"
        "NMZL (13/14) -> MCF2 (p=4.2e-15)\n"
        "Shared MCF1 base, divergent PC program",
        transform=ax.transAxes, ha="right", va="bottom", fontsize=6.9, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.28", fc="#F5EEF8", ec=COL_WM, lw=0.8))
ax.set_ylim(-28, 36)
ax.set_xlabel("450K Methylome PC1 (IGHV Cell-of-Origin Axis)")
ax.set_ylabel("450K Methylome PC2")
ax.set_title("Epigenetic Methylome: Cell-of-Origin vs MYD88\nMYD88+ CLL Sits Inside M-CLL Envelope (No Rewriting)")
ax.legend(loc="upper right", fontsize=6.9)
add_panel_label(ax, "E", x=-0.16)

# --- Panel F: Human 4-Entity Pure Clonal Single-Cell Harmony Atlas (1st-99th pct zoomed, no outlier squash!) ---
ax = axes8[1, 2]
harm_p = os.path.join(RES, "WP8_SC2_Harmony_4Entity_Coords.csv")
if os.path.exists(harm_p):
    hdf = pd.read_csv(harm_p, index_col=0)
    # Clip extreme single-cell outliers for clean visual view (compute 1st-99th percentile bounds)
    xlo, xhi = np.percentile(hdf["HarmPC1"], [1.0, 99.0])
    ylo, yhi = np.percentile(hdf["HarmPC2"], [1.0, 99.0])
    ent_cfg = [
        ("WM_MYD88_L265P",   COL_WM,   "MYD88 L265P WM (n=5)", 11, 0.48),
        ("WM_MYD88_WT",      COL_WMWT, "MYD88-WT WM (n=2)",    14, 0.62),
        ("SMZL_Blood_Clone", COL_MZL,  "SMZL Blood Clone (n=3)", 12, 0.55),
        ("CLL_PB_Day0",      COL_CLL,  "CLL Day 0 PB Clone (n=4)", 11, 0.50),
        ("HD_BM_B",          COL_GRAY, "Healthy BM B (n=2)",    8, 0.30),
    ]
    for ek, col, lbl, sz, alp in ent_cfg:
        sub = hdf[hdf["entity"] == ek]
        if len(sub) > 900:
            sub = sub.sample(900, random_state=42)
        ax.scatter(sub["HarmPC1"], sub["HarmPC2"], c=col, s=sz, alpha=alp, edgecolors="none", label=lbl)
        if ek != "HD_BM_B":
            cx, cy = np.median(sub["HarmPC1"]), np.median(sub["HarmPC2"])
            ax.scatter([cx], [cy], c=col, s=115, marker="D", edgecolors="black", lw=1.1, zorder=6)
    ax.set_xlim(xlo - 1.5, xhi + 1.5)
    ax.set_ylim(ylo - 2.0, yhi + 2.5)
    ax.text(0.03, 0.03, "4-Entity Harmony Space:\nFull R²=19.6% -> No-Homing R²=19.3%\n(98.4% retained; zoomed 1-99%ile)",
            transform=ax.transAxes, ha="left", va="bottom", fontsize=6.9, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.28", fc="#F4F6F7", ec=COL_DARK, lw=0.8))
    ax.set_xlabel("Harmony PC1 (Cross-Study Batch-Corrected)")
    ax.set_ylabel("Harmony PC2")
    ax.set_title("Human 4-Entity Pure Clonal scRNA-seq Atlas\nWM (L265P/WT) vs SMZL Blood vs CLL Day-0 (Zero Stroma)")
    ax.legend(loc="upper left", fontsize=6.9, markerscale=1.3)
add_panel_label(ax, "F", x=-0.16)

fig8.suptitle("Figure 8. Factorial Entity × MYD88 Decoupling, MYD88-WT MALT Stratification, and CLL Orthogonal Anchoring",
              fontsize=12.6, fontweight="bold", y=0.992)
fig8.tight_layout(rect=[0.0, 0.0, 1.0, 0.965], w_pad=2.6, h_pad=2.6)
fig8.savefig(os.path.join(PUB, "Figure8_WP8_Factorial_MYD88_MALT_Subarms_and_CLL_Anchor.png"), dpi=300, bbox_inches="tight")
fig8.savefig(os.path.join(PUB, "Figure8_WP8_Factorial_MYD88_MALT_Subarms_and_CLL_Anchor.pdf"), bbox_inches="tight")
plt.close(fig8)
print("  Saved Figure 8 PNG + PDF", flush=True)

# ==============================================================================
# FIGURE 9: Zero-Homing 3-Class Classifier & Cross-Entity Primary Ex Vivo Pharma
# ==============================================================================
print("=== Generating Figure 9 ===", flush=True)
fig9, axes9 = plt.subplots(2, 3, figsize=(19.6, 11.8))

# --- Panel A: 15-Gene Zero-Homing 3-Class Classifier Weights ---
ax = axes9[0, 0]
sig3 = pd.read_csv(os.path.join(RES, "WP8_Model8_5_3Class_ZeroHoming_Signature.csv"), index_col=0)
sig3_p = sig3[["Coef_WM", "Coef_MZL", "Coef_CLL"]].copy()
sig3_p.columns = ["WM Weight", "MZL/MALT Weight", "CLL Weight"]
sns.heatmap(sig3_p, ax=ax, cmap="RdBu_r", center=0, vmin=-1.0, vmax=1.0, annot=True, fmt=".2f",
            annot_kws={"size": 7.5, "weight": "bold"}, linewidths=0.5, linecolor="white",
            cbar_kws={"label": "Multinomial LASSO Coefficient", "shrink": 0.80})
ax.set_yticklabels(ax.get_yticklabels(), rotation=0, fontsize=8.0, fontweight="bold")
ax.set_xticklabels(ax.get_xticklabels(), rotation=0, fontsize=8.2, fontweight="bold")
ax.set_title(f"Parsimonious {len(sig3_p)}-Gene Zero-Homing 3-Class Model\n(ZERO Homing Genes; Discovered on GPL570 RMA Only)")
add_panel_label(ax, "A", x=-0.26)

# --- Panel B: Multi-Platform External Validation Performance Summary ---
ax = axes9[0, 1]
val3 = pd.read_csv(os.path.join(RES, "WP8_Model8_5_3Class_Validation_Summary.csv"))
sc3_p = os.path.join(RES, "WP8_SC3_ZeroHoming_3Class_SingleCell_Pseudobulk_Validation.csv")
# Reorder logically: NanoString CV, HeldOut GPL570 (n=598), CrossPlatform Bulk RNA-seq (n=273), Single-Cell Pseudobulk (n=17)
order_v = [
    ("NanoString_GSE183030_ZeroBatch_5FoldCV", "NanoString\nZero-Batch CV\n(n=129)"),
    ("HeldOut_GPL570_6Studies",               "Held-Out GPL570\n7 Unseen Studies\n(n=598)"),
    ("CrossPlatform_BulkRNAseq_3Cohorts",     "Cross-Platform\nBulk RNA-seq\n(n=273)"),
]
b_labels, m_aucs, wm_aucs, mzl_aucs, cll_aucs = [], [], [], [], []
for key, lbl in order_v:
    r = val3[val3["Validation_Set"] == key].iloc[0]
    b_labels.append(lbl); m_aucs.append(r["Macro_AUC"])
    wm_aucs.append(r["OvR_AUC_WM"]); mzl_aucs.append(r["OvR_AUC_MZL"]); cll_aucs.append(r["OvR_AUC_CLL"])
if os.path.exists(sc3_p):
    from sklearn.metrics import roc_auc_score
    sc3_df = pd.read_csv(sc3_p)
    y_sc = sc3_df["True_Class"].map({"WM": 0, "MZL": 1, "CLL": 2}).values
    P_sc = sc3_df[["P_WM", "P_MZL", "P_CLL"]].values
    b_labels.append(f"Cross-Platform\nPure scRNA PB\n(n={len(sc3_df)})")
    m_aucs.append(roc_auc_score(y_sc, P_sc, multi_class="ovr", average="macro"))
    wm_aucs.append(roc_auc_score((y_sc==0).astype(int), P_sc[:,0]))
    mzl_aucs.append(roc_auc_score((y_sc==1).astype(int), P_sc[:,1]))
    cll_aucs.append(roc_auc_score((y_sc==2).astype(int), P_sc[:,2]))

xb = np.arange(len(b_labels))
w = 0.19
ax.bar(xb - 1.5*w, m_aucs,   width=w, color=COL_DARK, edgecolor="black", lw=0.45, label="Macro-AUC")
ax.bar(xb - 0.5*w, wm_aucs,  width=w, color=COL_WM,   edgecolor="black", lw=0.45, label="OvR AUC: WM")
ax.bar(xb + 0.5*w, mzl_aucs, width=w, color=COL_MZL,  edgecolor="black", lw=0.45, label="OvR AUC: MZL/MALT")
ax.bar(xb + 1.5*w, cll_aucs, width=w, color=COL_CLL,  edgecolor="black", lw=0.45, label="OvR AUC: CLL")
for i in range(len(b_labels)):
    ax.text(xb[i] - 1.5*w, m_aucs[i] + 0.012, f"{m_aucs[i]:.3f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold", rotation=90)
    ax.text(xb[i] + 1.5*w, cll_aucs[i] + 0.012, f"{cll_aucs[i]:.3f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=COL_CLL, rotation=90)
ax.axhline(0.92, color=COL_WMWT, ls="--", lw=1.0, label="H4 Threshold (0.92)")
ax.set_ylim(0.55, 1.24)
ax.set_xticks(xb); ax.set_xticklabels(b_labels, fontsize=7.6, fontweight="bold")
ax.set_ylabel("ROC AUC")
ax.set_title("Strict Out-of-Study & Cross-Platform 3-Class AUC\n(Zero-Homing 15-Gene Model Across 4 Platforms)")
ax.legend(loc="upper center", fontsize=6.7, ncol=3)
add_panel_label(ax, "B", x=-0.16)

# --- Panel C: Genetic-Subgroup 3-Class Probability Calibration (Cross-Platform Bulk + GPL570 MALT1/NMZL) ---
ax = axes9[0, 2]
sub_b = pd.read_csv(os.path.join(RES, "WP8_Model8_5_3Class_CrossPlatform_Subgroup_Breakdown.csv"))
sub_a = pd.read_csv(os.path.join(RES, "WP8_Model8_5_3Class_HeldOutGPL570_Subgroup_Breakdown.csv"))
disp_rows = [
    ("WM_CD19 (GSE232994 RNA-seq)",          sub_b[sub_b["Genetic_Subgroup"]=="WM_CD19 (GSE232994)"].iloc[0]),
    ("WM_CD138 (GSE9656 GPL570)",            sub_a[sub_a["Subgroup"]=="GSE9656_WM_CD138"].iloc[0]),
    ("MALT 4a: BIRC3::MALT1+ (Zenodo)",      sub_b[sub_b["Genetic_Subgroup"]=="MALT_4a_BIRC3_MALT1"].iloc[0]),
    ("MALT 4a: TNFAIP3-MUT (Zenodo)",        sub_b[sub_b["Genetic_Subgroup"]=="MALT_4a_TNFAIP3_MUT"].iloc[0]),
    ("MALT 4b: Double-Neg (Zenodo)",         sub_b[sub_b["Genetic_Subgroup"]=="MALT_4b_DoubleNeg"].iloc[0]),
    ("Lung MALT 4a: MALT1-Tx+ (GSE13314)",   sub_a[sub_a["Subgroup"]=="GSE13314_LungMALT_4a_MALT1TxPos"].iloc[0]),
    ("Nodal MZL / NMZL (GSE146814)",         sub_a[sub_a["Subgroup"]=="GSE146814_NMZL"].iloc[0]),
    ("CLL MYD88-MUT (PACE RNA-seq)",         sub_b[sub_b["Genetic_Subgroup"]=="CLL_MYD88_MUT (PACE)"].iloc[0]),
    ("M-CLL MYD88-WT (PACE RNA-seq)",        sub_b[sub_b["Genetic_Subgroup"]=="M_CLL_MYD88_WT (PACE)"].iloc[0]),
    ("U-CLL MYD88-WT (PACE RNA-seq)",        sub_b[sub_b["Genetic_Subgroup"]=="U_CLL_MYD88_WT (PACE)"].iloc[0]),
    ("CLL Held-Out (GSE39671 GPL570)",       sub_a[sub_a["Subgroup"]=="GSE39671_CLL_PB_GSE39671"].iloc[0]),
]
yc3 = np.arange(len(disp_rows))
p_wm  = np.array([r["Mean_P_WM"]  for _, r in disp_rows])
p_mzl = np.array([r["Mean_P_MZL"] for _, r in disp_rows])
p_cll = np.array([r["Mean_P_CLL"] for _, r in disp_rows])
ax.barh(yc3, p_wm,  color=COL_WM,  edgecolor="white", lw=0.4, label="Mean P(WM)")
ax.barh(yc3, p_mzl, left=p_wm, color=COL_MZL, edgecolor="white", lw=0.4, label="Mean P(MZL/MALT)")
ax.barh(yc3, p_cll, left=p_wm+p_mzl, color=COL_CLL, edgecolor="white", lw=0.4, label="Mean P(CLL)")
for i, (lbl, r) in enumerate(disp_rows):
    ax.text(1.02, i, f"Acc={100*r['Accuracy']:.0f}% (n={int(r['n'])})", va="center", ha="left", fontsize=7.0, fontweight="bold")
ax.set_yticks(yc3); ax.set_yticklabels([x[0] for x in disp_rows], fontsize=7.3, fontweight="bold")
ax.invert_yaxis()
ax.set_xlim(0, 1.44)
ax.set_xlabel("Mean Posterior Class Probability")
ax.set_title("Genotype-Invariant 3-Class Calibration Across Subgroups\nMYD88+ CLL (4/4) & MALT 4a (35/35) 100% Correctly Called")
ax.legend(loc="lower right", fontsize=6.9, ncol=3, bbox_to_anchor=(1.0, -0.17))
add_panel_label(ax, "C", x=-0.38)

# --- Panel D: Real Primary Human 64-Drug Ex Vivo Sensitivity Across 6 Entity x MYD88 Subgroups (PACE) ---
ax = axes9[1, 0]
exv = pd.read_csv(os.path.join(RES, "WP8_Model8_6_PACE_64Drug_7Group_ExVivo_Decoupling.csv"))
sel_d = [
    ("venetoclax", "Venetoclax (BCL2)"),
    ("navitoclax", "Navitoclax (BCL2/XL)"),
    ("ibrutinib",  "Ibrutinib (BTK)"),
    ("idelalisib", "Idelalisib (PI3Kδ)"),
    ("duvelisib",  "Duvelisib (PI3Kγ/δ)"),
    ("dasatinib",  "Dasatinib (LYN/SRC)"),
    ("AZD7762",    "AZD7762 (CHK1/2)"),
    ("AT13387",    "AT13387 (HSP90)"),
    ("ruxolitinib","Ruxolitinib (JAK1/2)"),
    ("fludarabine","Fludarabine (Purine)"),
    ("nutlin-3",   "Nutlin-3 (MDM2/p53)"),
    ("bortezomib", "Bortezomib (Proteas.)"),
    ("thapsigargin","Thapsigargin (SERCA/UPR)"),
    ("selumetinib","Selumetinib (MEK1/2)"),
]
sub_exv = exv.set_index("drug_name").reindex([k for k, _ in sel_d])
cols_exv = ["sens_LPL_MYD88_Pos", "sens_LPL_MYD88_WT", "sens_MZL_All", "sens_CLL_MYD88_Pos", "sens_M_CLL_WT", "sens_U_CLL_WT"]
hm_exv = sub_exv[cols_exv].copy()
hm_exv.index = [lbl for _, lbl in sel_d]
hm_exv.columns = ["LPL\nMYD88+\n(n=3)", "LPL\nWT\n(n=1)", "MZL\n(n=6)", "CLL\nMYD88+\n(n=5)", "M-CLL\nWT\n(n=92)", "U-CLL\nWT\n(n=70)"]
sns.heatmap(hm_exv, ax=ax, cmap="YlGnBu", vmin=0.0, vmax=0.82, annot=True, fmt=".2f",
            annot_kws={"size": 6.8, "weight": "bold"}, linewidths=0.45, linecolor="white",
            cbar_kws={"label": "Ex Vivo Sensitivity (1 − Viability)", "shrink": 0.80})
ax.set_yticklabels(ax.get_yticklabels(), rotation=0, fontsize=7.4, fontweight="bold")
ax.set_xticklabels(ax.get_xticklabels(), rotation=0, fontsize=7.3, fontweight="bold")
ax.set_title("Primary Human Ex Vivo Drug Sensitivity (PACE, n=249)\nMYD88+ CLL Gains CHK1/LYN/JAK Yet Keeps BCL2 & Lacks UPR")
add_panel_label(ax, "D", x=-0.34)

# --- Panel E: Multivariate Attribution of Real Primary Ex Vivo Drug Sensitivity (n=108 Matched CLL) ---
ax = axes9[1, 1]
reg_d = pd.read_csv(os.path.join(RES, "WP8_Model8_6_PrimaryCLL_ExVivo_Multivariate_Attribution.csv"))
top_drugs = ["PF 477736", "AT13387", "AZD7762", "dasatinib", "nutlin-3", "SCH 900776", "PRT062607 HCl", "ibrutinib", "MK-2206"]
sub_r = reg_d[reg_d["drug_name"].isin(top_drugs)].copy()
sub_r["ord"] = sub_r["drug_name"].map({k: i for i, k in enumerate(top_drugs)})
sub_r = sub_r.sort_values("ord")
# Append All-64-Drug Mean row
mean_row = {
    "drug_name": "ALL 64 DRUGS (Mean)",
    "dR2_IGHV_U": reg_d["dR2_IGHV_U"].mean(),
    "dR2_MYD88":  reg_d["dR2_MYD88"].mean(),
    "dR2_TP53":   reg_d["dR2_TP53"].mean(),
    "dR2_C2_Diff": reg_d["dR2_C2_Diff"].mean(),
    "dR2_B_Homing": reg_d["dR2_B_Homing"].mean(),
}
sub_r = pd.concat([sub_r, pd.DataFrame([mean_row])], ignore_index=True)
ye = np.arange(len(sub_r))
c_ighv = 100 * sub_r["dR2_IGHV_U"].values
c_tp53 = 100 * sub_r["dR2_TP53"].values
c_m88  = 100 * sub_r["dR2_MYD88"].values
c_diff = 100 * sub_r["dR2_C2_Diff"].values
c_hom  = 100 * sub_r["dR2_B_Homing"].values
ax.barh(ye, c_ighv, color=COL_MZL,  edgecolor="white", lw=0.4, label="IGHV Cell-of-Origin (Mean 10.3%)")
ax.barh(ye, c_tp53, left=c_ighv, color=COL_WMWT, edgecolor="white", lw=0.4, label="TP53 Mutation (Mean 1.4%; 31.5% Nutlin-3)")
ax.barh(ye, c_m88,  left=c_ighv+c_tp53, color=COL_WM, edgecolor="white", lw=0.4, label="MYD88 Mutation (Mean 1.5%)")
ax.barh(ye, c_diff, left=c_ighv+c_tp53+c_m88, color=COL_GOLD, edgecolor="white", lw=0.4, label="Diff/UPR C2 (Mean 0.85%)")
ax.barh(ye, c_hom,  left=c_ighv+c_tp53+c_m88+c_diff, color=COL_GRAY, edgecolor="white", lw=0.4, label="Homing Module B (Mean 0.86%)")
for i in range(len(sub_r)):
    tot = c_ighv[i] + c_tp53[i] + c_m88[i] + c_diff[i] + c_hom[i]
    ax.text(tot + 0.6, i, f"Hom={c_hom[i]:.1f}%", va="center", ha="left", fontsize=6.9, color="#444444")
ax.set_yticks(ye); ax.set_yticklabels(sub_r["drug_name"], fontsize=7.8, fontweight="bold")
ax.invert_yaxis()
ax.set_xlim(0, 62)
ax.set_xlabel("Marginal Variance Explained in Real Primary Ex Vivo Sensitivity (ΔR², %)")
ax.set_title("Matched Primary CLL RNA-seq + Ex Vivo Attribution (n=108)\nCell-of-Origin (10.3%) Dwarfs Homing (0.86%) by 12×")
ax.legend(loc="lower right", fontsize=6.6)
add_panel_label(ax, "E", x=-0.28)

# --- Panel F: Real Human In Vivo Longitudinal Ibrutinib Response in Paired CLL Single Cells (GSE111014) ---
ax = axes9[1, 2]
ibr_p = os.path.join(RES, "WP8_SC4_GSE111014_CLL_InVivo_Ibrutinib_PairedShift.csv")
if os.path.exists(ibr_p):
    ibr = pd.read_csv(ibr_p).set_index("Feature")
    sel_ib = [
        ("A1_Myddosome_TLR_BTK", "A1 Myddosome/BTK"),
        ("A2a_Canonical_NFkB", "A2a Canonical NF-κB"),
        ("A2b_NonCanonical_NFkB", "A2b Non-Can. NF-κB (spared)"),
        ("A3_Survival_AntiApoptosis", "A3 Survival/Anti-Apop."),
        ("B1_BM_Homing_WM_Axis", "B1 BM Homing Axis"),
        ("B2_MZ_Mucosal_Homing_MZL_Axis", "B2 MZ/Mucosal Homing"),
        ("B3_Migration_Trafficking_Effectors", "B3 Migration/Trafficking"),
        ("C1_MarginalZone_MBC_Identity", "C1 B/MBC Identity"),
        ("D1_BCR_PI3K_AKT_mTOR", "D1 BCR/PI3K/mTOR"),
        ("gene_CD69", "CD69 (LN Retention)"),
        ("gene_BCL2", "BCL2 (Anti-Apoptosis)"),
        ("gene_CXCR4", "CXCR4 (d30 +0.83 mobil.)"),
    ]
    yf = np.arange(len(sel_ib))
    vals_f = [ibr.loc[k, "Delta_d120_vs_d0"] for k, _ in sel_ib]
    p_f    = [ibr.loc[k, "Paired_t_p_d120"] for k, _ in sel_ib]
    cons_f = [ibr.loc[k, "n_Consistent_d120"] for k, _ in sel_ib]
    cols_f = [COL_MZL if (v < 0 and p < 0.05) else (COL_MCD if v > 0 else COL_GRAY) for v, p in zip(vals_f, p_f)]
    ax.barh(yf, vals_f, color=cols_f, edgecolor="black", lw=0.45)
    ax.axvline(0, color="black", lw=0.85)
    for i, (v, p, cs) in enumerate(zip(vals_f, p_f, cons_f)):
        star = "**" if p < 0.01 else ("*" if p < 0.05 else "")
        txt = f"{cs} {star} (p={p:.3f})" if p < 0.1 else f"{cs} (n.s.)"
        if v < 0:
            ax.text(v - 0.008, i, txt, va="center", ha="right", fontsize=6.8, fontweight="bold" if p<0.05 else "normal")
        else:
            ax.text(v + 0.008, i, txt, va="center", ha="left", fontsize=6.8, color=COL_MCD, fontweight="bold")
    ax.set_yticks(yf); ax.set_yticklabels([lbl for _, lbl in sel_ib], fontsize=7.6, fontweight="bold")
    ax.invert_yaxis()
    ax.set_xlim(-0.42, 0.36)
    ax.set_xlabel("Paired Within-Patient Shift (Day 120/150 minus Day 0, log1p)")
    ax.set_title("Human In Vivo Ibrutinib in Paired CLL scRNA-seq (n=4)\n4/4 Suppress A1/A2a/A3/B2/B3/D1; A2b Spared")
add_panel_label(ax, "F", x=-0.34)

fig9.suptitle("Figure 9. Zero-Homing 3-Class Diagnostic Classifier (WM vs MZL vs CLL) and Cross-Entity Pharmacogenomics",
              fontsize=12.6, fontweight="bold", y=0.992)
fig9.tight_layout(rect=[0.0, 0.03, 1.0, 0.965], w_pad=2.8, h_pad=2.8)
fig9.savefig(os.path.join(PUB, "Figure9_WP8_ZeroHoming_3Class_Classifier_and_CrossEntity_ExVivo_Pharma.png"), dpi=300, bbox_inches="tight")
fig9.savefig(os.path.join(PUB, "Figure9_WP8_ZeroHoming_3Class_Classifier_and_CrossEntity_ExVivo_Pharma.pdf"), bbox_inches="tight")
plt.close(fig9)
print("  Saved Figure 9 PNG + PDF", flush=True)
print("[DONE 15g]", flush=True)
