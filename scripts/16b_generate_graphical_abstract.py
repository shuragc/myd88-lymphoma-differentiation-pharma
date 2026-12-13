"""
Generate publication-grade Graphical Abstract for HemaSphere (Wiley).
Outputs:
  - manuscript_hemasphere/figures/Graphical_Abstract.pdf (vector)
  - manuscript_hemasphere/figures/Graphical_Abstract.png (300 DPI)
  - figures_pub/Graphical_Abstract.pdf & .png (mirror copy)
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, FancyArrowPatch

PROJ = r"c:\Users\guoch\OneDrive\01-研究\2026-30 WM vs MZL MYD88"
OUT_DIRS = [
    os.path.join(PROJ, "manuscript_hemasphere", "figures"),
    os.path.join(PROJ, "figures_pub"),
]

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

fig = plt.figure(figsize=(14.5, 8.2), dpi=300, facecolor="#FFFFFF")
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, 100)
ax.set_ylim(0, 100)
ax.axis("off")

# Palette (cohesive with Figures 1-7)
NAVY      = "#1B2631"
SLATE     = "#34495E"
TEAL      = "#148F77"
TEAL_BG   = "#E8F8F5"
PURPLE    = "#6C3483"
PURPLE_BG = "#F5EEF8"
BLUE      = "#1F618D"
BLUE_BG   = "#EBF5FB"
CRIMSON   = "#A93226"
CRIM_BG   = "#FDEDEC"
GOLD      = "#B7950B"
GOLD_BG   = "#FEF9E7"
GRAY_BG   = "#F8F9F9"
GRAY_LN   = "#D5D8DC"
MUTED     = "#566573"

def rbox(x, y, w, h, fc, ec, lw=1.6, r=1.4, zorder=2, ls="-"):
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.2,rounding_size={r}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=zorder
    )
    ax.add_patch(p)
    return p

def arrow(x1, y1, x2, y2, color=SLATE, lw=2.0, rad=0.0, style="-|>", ms=13, zorder=5, ls="-"):
    arr = FancyArrowPatch(
        (x1, y1), (x2, y2),
        connectionstyle=f"arc3,rad={rad}",
        arrowstyle=style, mutation_scale=ms,
        color=color, linewidth=lw, linestyle=ls, zorder=zorder
    )
    ax.add_patch(arr)

# ---------------------------------------------------------------------------
# 1. TOP TITLE BANNER
# ---------------------------------------------------------------------------
rbox(1.5, 88.8, 97.0, 9.6, fc=NAVY, ec=NAVY, lw=0, r=1.2, zorder=2)
ax.text(
    50, 95.0,
    "Master Differentiation Switches — Not Homing Receptors — Decouple Pathways & Drug Vulnerabilities",
    ha="center", va="center", color="#FFFFFF", fontsize=14.5, fontweight="bold", zorder=3
)
ax.text(
    50, 91.2,
    "Nine-Layer Cross-Species Integration in MYD88-Driven WM, MZL & MCD-DLBCL  |  1,600+ Bulk/Methylation • 42,623 Pure B Cells • 64-Drug Ex Vivo & CRISPR",
    ha="center", va="center", color="#D6EAF8", fontsize=9.8, zorder=3
)

# Column section headers
col_headers = [
    (12.2, "1. SHARED MYD88 TRUNK & NULL HOMING", NAVY),
    (45.5, "2. MASTER DIFFERENTIATION–TRANSFORMATION SWITCHES", SLATE),
    (82.8, "3. LINEAGE-COUPLED DRUG VULNERABILITIES", TEAL),
]
for cx, label, col in col_headers:
    ax.text(cx, 85.8, label, ha="center", va="center", color=col, fontsize=9.6, fontweight="bold")
ax.plot([2.0, 22.8], [84.2, 84.2], color=NAVY, lw=1.4)
ax.plot([25.2, 65.8], [84.2, 84.2], color=SLATE, lw=1.4)
ax.plot([68.2, 98.0], [84.2, 84.2], color=TEAL, lw=1.4)

# ---------------------------------------------------------------------------
# 2. COLUMN 1: SHARED ONCOGENIC TRUNK + FALSIFIED HOMING HYPOTHESIS
# ---------------------------------------------------------------------------
# Shared Driver Box
rbox(2.0, 56.5, 20.6, 25.8, fc="#FDFEFE", ec=NAVY, lw=1.8, r=1.4)
# MYD88 L265P Pill
rbox(3.4, 75.0, 17.8, 5.8, fc="#922B21", ec="#7B241C", lw=1.2, r=1.2, zorder=3)
ax.text(12.3, 78.7, "MYD88 L265P", ha="center", va="center", color="#FFFFFF", fontsize=12.5, fontweight="bold", style="italic", zorder=4)
ax.text(12.3, 76.2, "Myddosome • BTK • HCK", ha="center", va="center", color="#FADBD8", fontsize=8.4, zorder=4)

arrow(12.3, 74.6, 12.3, 71.5, color="#922B21", lw=2.0, ms=11)

# Conserved TOST Core inner box
rbox(3.2, 58.0, 18.2, 13.0, fc=TEAL_BG, ec=TEAL, lw=1.4, r=1.0, zorder=3)
ax.text(12.3, 68.7, "CONSERVED CORE (TOST Equiv.)", ha="center", va="center", color=TEAL, fontsize=8.4, fontweight="bold", zorder=4)
ax.text(12.3, 65.5, "• Canonical NF-κB (A2a)", ha="center", va="center", color=NAVY, fontsize=8.6, fontweight="bold", zorder=4)
ax.text(12.3, 63.3, "WM vs MZL-Hi: p_TOST = 0.048", ha="center", va="center", color=MUTED, fontsize=7.8, zorder=4)
ax.text(12.3, 60.8, "• Survival (BCL2 / PIM1, A3)", ha="center", va="center", color=NAVY, fontsize=8.6, fontweight="bold", zorder=4)
ax.text(12.3, 58.9, "MCD vs WM: p_TOST = 0.022", ha="center", va="center", color=MUTED, fontsize=7.8, zorder=4)

# Falsified Homing Box (Bottom Left)
rbox(2.0, 12.2, 20.6, 40.5, fc="#FDEDEC", ec=CRIMSON, lw=1.8, r=1.4, ls="--")
rbox(3.4, 46.8, 17.8, 4.4, fc=CRIMSON, ec=CRIMSON, lw=0, r=0.9, zorder=3)
ax.text(12.3, 49.0, "X  HOMING DOMINANCE FALSIFIED", ha="center", va="center", color="#FFFFFF", fontsize=8.3, fontweight="bold", zorder=4)

falsified_items = [
    ("Unique Homing Variance", "< 1.5% across 6 cohorts", "(0.14%–1.4%; Shared = 92–99%)"),
    ("Homing Ablation & Residualization", "RF CV AUC = 0.968–1.000", "Harmony 3'/5' AUC = 0.999"),
    ("Expression-Matched Permutations", "0 / 7 contrasts beat null", "(all p = 0.14–1.00)"),
    ("Project Score2 CRISPR (32 lines)", "0 / 11 homing receptors essential", "(all p > 0.09; zero survival role)"),
    ("Homing-Free 9-Gene Classifier", "External AUC = 0.957 (GPL570)", "Cross-platform RNA-seq AUC = 0.799"),
]
yy = 43.4
for title_i, main_i, sub_i in falsified_items:
    ax.text(3.3, yy, f"• {title_i}", ha="left", va="center", color=CRIMSON, fontsize=8.1, fontweight="bold", zorder=4)
    ax.text(4.1, yy - 2.1, main_i, ha="left", va="center", color=NAVY, fontsize=8.1, fontweight="bold", zorder=4)
    ax.text(4.1, yy - 3.9, sub_i, ha="left", va="center", color=MUTED, fontsize=7.4, zorder=4)
    yy -= 6.4

# ---------------------------------------------------------------------------
# 3. COLUMN 2: THREE DIFFERENTIATION-TRANSFORMATION BRANCHES
# ---------------------------------------------------------------------------
# Branch 1 (Top): WM / LPL
rbox(26.5, 62.2, 38.5, 20.4, fc=PURPLE_BG, ec=PURPLE, lw=1.9, r=1.4)
rbox(27.5, 78.1, 17.2, 3.6, fc=PURPLE, ec=PURPLE, lw=0, r=0.8, zorder=3)
ax.text(36.1, 79.9, "WM / LPL (Bone Marrow)", ha="center", va="center", color="#FFFFFF", fontsize=9.2, fontweight="bold", zorder=4)
ax.text(45.7, 79.9, "Epigenetic MCF1 Lock: 14/14 (100%)", ha="left", va="center", color=PURPLE, fontsize=8.0, fontweight="bold", zorder=4)

ax.text(27.9, 75.2, "Master Switch:", ha="left", va="center", color=NAVY, fontsize=8.3, fontweight="bold")
ax.text(37.4, 75.2, "PRDM1 • IRF4 • XBP1 • ATF4/6 ON  (ER-UPR Secretory)", ha="left", va="center", color=PURPLE, fontsize=8.3, fontweight="bold")
ax.text(27.9, 72.1, "Signaling Wiring:", ha="left", va="center", color=NAVY, fontsize=8.3, fontweight="bold")
ax.text(38.9, 72.1, "p53 ↑ (+9.1)  •  JAK-STAT ↑ (+10.3)  •  PI3K/MAPK ↓", ha="left", va="center", color=SLATE, fontsize=8.2)
ax.text(27.9, 69.0, "Downstream Homing:", ha="left", va="center", color=NAVY, fontsize=8.3, fontweight="bold")
ax.text(41.1, 69.0, "CXCR4 • SDC1 • ITGA4  (cis-coupled to C2−C1, 5/5 pts)", ha="left", va="center", color=MUTED, fontsize=8.0, style="italic")
rbox(27.4, 63.4, 36.7, 3.6, fc="#FFFFFF", ec=PURPLE, lw=1.0, r=0.7, zorder=3)
ax.text(45.75, 65.2, "Intra-Clone Maturation (15,005 L265P+ cells):  MBC-like → PC-like remodels homing & drug response", ha="center", va="center", color=PURPLE, fontsize=7.4, fontweight="bold", zorder=4)

# Causal Genetic Switch Pill Cleanly Bridging WM <-> MZL
rbox(27.2, 57.6, 37.1, 3.3, fc=TEAL, ec="#0E6251", lw=1.2, r=0.9, zorder=7)
ax.text(45.75, 59.25, "CAUSAL PROOF:  Prdm1/Blimp1 KO (Myd88 L252P) Flips Homing & Reverses 13/20 Drugs", ha="center", va="center", color="#FFFFFF", fontsize=7.45, fontweight="bold", zorder=8)

# Branch 2 (Middle): MYD88+ MZL
rbox(26.5, 35.8, 38.5, 20.5, fc=BLUE_BG, ec=BLUE, lw=1.9, r=1.4)
rbox(27.5, 51.8, 17.8, 3.6, fc=BLUE, ec=BLUE, lw=0, r=0.8, zorder=3)
ax.text(36.4, 53.6, "MYD88+ MZL (MALT / SMZL)", ha="center", va="center", color="#FFFFFF", fontsize=9.1, fontweight="bold", zorder=4)
ax.text(46.2, 53.6, "Epigenetic MCF2: 13/14 NMZL", ha="left", va="center", color=BLUE, fontsize=8.0, fontweight="bold", zorder=4)

ax.text(27.9, 48.9, "Master Switch:", ha="left", va="center", color=NAVY, fontsize=8.3, fontweight="bold")
ax.text(37.4, 48.9, "PAX5 • EBF1 • BACH2 • BCL6 • KLF2 ON  (MBC / MZ)", ha="left", va="center", color=BLUE, fontsize=8.3, fontweight="bold")
ax.text(27.9, 45.8, "Signaling Wiring:", ha="left", va="center", color=NAVY, fontsize=8.3, fontweight="bold")
ax.text(38.9, 45.8, "BCR–PI3Kδ / MAPK ↑  •  PIK3CD CRISPR Essential (p=1.7e-4)", ha="left", va="center", color=SLATE, fontsize=8.1)
ax.text(27.9, 42.7, "Downstream Homing:", ha="left", va="center", color=NAVY, fontsize=8.3, fontweight="bold")
ax.text(41.1, 42.7, "CXCR5 • CCR6 • S1PR1 • ITGB7 • SELL  (direct TF targets)", ha="left", va="center", color=MUTED, fontsize=8.0, style="italic")
rbox(27.4, 37.0, 36.7, 3.6, fc="#FFFFFF", ec=BLUE, lw=1.0, r=0.7, zorder=3)
ax.text(45.75, 38.8, "Paired SMZL Spleen vs Blood (n=3):  Lineage & Homing Invariant; Spleen Amplifies BCR-PI3K (p=0.044)", ha="center", va="center", color=BLUE, fontsize=7.35, fontweight="bold", zorder=4)

# Branch 3 (Bottom): Aggressive MCD-DLBCL
rbox(26.5, 12.2, 38.5, 20.6, fc=GOLD_BG, ec="#B9770E", lw=1.9, r=1.4)
rbox(27.5, 28.3, 19.6, 3.6, fc="#B9770E", ec="#B9770E", lw=0, r=0.8, zorder=3)
ax.text(37.3, 30.1, "MCD / C5-DLBCL (Aggressive)", ha="center", va="center", color="#FFFFFF", fontsize=9.1, fontweight="bold", zorder=4)
ax.text(47.9, 30.1, "Symmetry: WM↔MCD vs MZL↔BN2", ha="left", va="center", color="#935116", fontsize=7.9, fontweight="bold", zorder=4)

ax.text(27.9, 25.4, "Secondary Hits:", ha="left", va="center", color=NAVY, fontsize=8.3, fontweight="bold")
ax.text(38.0, 25.4, "Somatic PRDM1 Arrest (XBP1 ↓, p=0.0026) + CD79B Co-Mut", ha="left", va="center", color="#935116", fontsize=8.1, fontweight="bold")
ax.text(27.9, 22.3, "Aggressive Switch:", ha="left", va="center", color=NAVY, fontsize=8.3, fontweight="bold")
ax.text(39.7, 22.3, "MYC / E2F Surge (g=+3.58)  •  p53 Collapse  •  MAPK ↑", ha="left", va="center", color=SLATE, fontsize=8.2)
ax.text(27.9, 19.2, "Immune Evasion:", ha="left", va="center", color=NAVY, fontsize=8.3, fontweight="bold")
ax.text(38.9, 19.2, "MHC Antigen Presentation Collapse (E1 nadir −0.45)", ha="left", va="center", color=MUTED, fontsize=8.1)
rbox(27.4, 13.4, 36.7, 3.6, fc="#FFFFFF", ec="#B9770E", lw=1.0, r=0.7, zorder=3)
ax.text(45.75, 15.2, r"Schmitz WES+RNA-seq (n=409):  MCD vs BN2 Projection $p = 2.56\times 10^{-5}$; Homing PFS Null ($p > 0.91$)", ha="center", va="center", color="#935116", fontsize=7.35, fontweight="bold", zorder=4)

# Clean Orthogonal Gutter Bus Connecting Trunk (Col 1) -> 3 Branches (Col 2) with zero overlap
ax.plot([22.8, 24.4], [72.4, 72.4], color=NAVY, lw=2.2, zorder=5)
ax.plot([24.4, 24.4], [22.5, 72.4], color=SLATE, lw=2.0, zorder=5)
arrow(24.3, 72.4, 26.2, 72.4, color=PURPLE,   lw=2.3, ms=12)
arrow(24.3, 46.0, 26.2, 46.0, color=BLUE,     lw=2.3, ms=12)
arrow(24.3, 22.5, 26.2, 22.5, color="#B9770E", lw=2.3, ms=12)

# ---------------------------------------------------------------------------
# 4. COLUMN 3: ACTIONABLE LINEAGE-COUPLED DRUG VULNERABILITIES (WP7)
# ---------------------------------------------------------------------------
# Therapy Card 1: WM / LPL
rbox(68.5, 62.2, 29.8, 20.4, fc="#FFFFFF", ec=PURPLE, lw=1.9, r=1.4)
rbox(69.4, 78.1, 28.0, 3.6, fc=PURPLE, ec=PURPLE, lw=0, r=0.8, zorder=3)
ax.text(83.4, 79.9, "WM: Target Both Clonal Poles", ha="center", va="center", color="#FFFFFF", fontsize=9.2, fontweight="bold", zorder=4)

ax.text(69.8, 75.4, "Primary Human Ex Vivo (PACE, p≤0.019):", ha="left", va="center", color=PURPLE, fontsize=8.1, fontweight="bold")
ax.text(70.4, 73.0, "• ER-UPR (Thapsigargin) • HSP90 • Proteasome", ha="left", va="center", color=NAVY, fontsize=8.0)
ax.text(70.4, 70.8, "• BTK (Ibrutinib) • LYN/SRC • MDM2 (Nutlin-3)", ha="left", va="center", color=NAVY, fontsize=8.0)
ax.text(69.8, 68.0, "Intra-Clone BTKi Escape (5/5 L265P+ WM):", ha="left", va="center", color=CRIMSON, fontsize=8.1, fontweight="bold")
ax.text(70.4, 65.7, "• PC-like loses Ibrutinib & Venetoclax (p=0.030)", ha="left", va="center", color=SLATE, fontsize=7.9)
ax.text(70.4, 63.6, "• Gains Lenalidomide (p=0.033) & mTORi", ha="left", va="center", color=TEAL, fontsize=8.0, fontweight="bold")

# Therapy Card 2: MYD88+ MZL
rbox(68.5, 35.8, 29.8, 20.5, fc="#FFFFFF", ec=BLUE, lw=1.9, r=1.4)
rbox(69.4, 51.8, 28.0, 3.6, fc=BLUE, ec=BLUE, lw=0, r=0.8, zorder=3)
ax.text(83.4, 53.6, "MYD88+ MZL: PI3Kδ & BTK + BCL2", ha="center", va="center", color="#FFFFFF", fontsize=9.2, fontweight="bold", zorder=4)

ax.text(69.8, 49.1, "Lineage & Niche Vulnerabilities:", ha="left", va="center", color=BLUE, fontsize=8.1, fontweight="bold")
ax.text(70.4, 46.7, "• PI3Kδ (Idelalisib, g=−1.36) & MEK inhibition", ha="left", va="center", color=NAVY, fontsize=8.0)
ax.text(70.4, 44.5, "• Spleen sensitizes vs blood tolerance (3/3 pts)", ha="left", va="center", color=NAVY, fontsize=8.0)
ax.text(69.8, 41.7, "BTKi / BTK PROTAC Escape (Karpas-1718):", ha="left", va="center", color=CRIMSON, fontsize=8.1, fontweight="bold")
ax.text(70.4, 39.4, "• Zanubrutinib & BGB-16673 induce A3 (BCL2)", ha="left", va="center", color=SLATE, fontsize=7.9)
ax.text(70.4, 37.3, "  & A2b NF-κB → Rational BTK + BCL2 Combo", ha="left", va="center", color=TEAL, fontsize=8.0, fontweight="bold")

# Therapy Card 3: MCD-DLBCL
rbox(68.5, 12.2, 29.8, 20.6, fc="#FFFFFF", ec="#B9770E", lw=1.9, r=1.4)
rbox(69.4, 28.3, 28.0, 3.6, fc="#B9770E", ec="#B9770E", lw=0, r=0.8, zorder=3)
ax.text(83.4, 30.1, "MCD-DLBCL: Multi-Agent Combinations", ha="center", va="center", color="#FFFFFF", fontsize=9.2, fontweight="bold", zorder=4)

ax.text(69.8, 25.6, "Lymphoid Transfer (194 Heme Lines):", ha="left", va="center", color="#935116", fontsize=8.1, fontweight="bold")
ax.text(70.4, 23.2, "• WEE1 / CHK1 (FDR=0.009) • Navitoclax", ha="left", va="center", color=NAVY, fontsize=8.0)
ax.text(70.4, 21.0, "• Lenalidomide (+0.65 vs EZB); p53i lost", ha="left", va="center", color=NAVY, fontsize=8.0)
ax.text(69.8, 18.2, "Somatic PRDM1-MUT Impact (n=19 vs 66):", ha="left", va="center", color=CRIMSON, fontsize=8.1, fontweight="bold")
ax.text(70.4, 15.9, "• Blunts PI3Kδ (p=0.019) & AKT (p=0.036)", ha="left", va="center", color=SLATE, fontsize=7.9)
ax.text(70.4, 13.8, "• Mechanistic Rationale for ViPOR Regimens", ha="left", va="center", color=TEAL, fontsize=8.0, fontweight="bold")

# Connecting Arrows: 3 Branches (Col 2) -> 3 Therapy Cards (Col 3)
arrow(65.3, 72.4, 68.2, 72.4, color=PURPLE,   lw=2.3, ms=13)
arrow(65.3, 46.0, 68.2, 46.0, color=BLUE,     lw=2.3, ms=13)
arrow(65.3, 22.5, 68.2, 22.5, color="#B9770E", lw=2.3, ms=13)

# ---------------------------------------------------------------------------
# 5. BOTTOM SUMMARY STRIP
# ---------------------------------------------------------------------------
rbox(1.5, 2.2, 97.0, 7.6, fc=GRAY_BG, ec=GRAY_LN, lw=1.2, r=1.0, zorder=2)
ax.text(
    3.0, 6.9,
    "CORE CONCLUSION:", ha="left", va="center", color=NAVY, fontsize=9.2, fontweight="bold", zorder=3
)
ax.text(
    15.8, 6.9,
    "MYD88 L265P provides a conserved canonical NF-κB/BCL2 survival trunk, while PAX5/BACH2 vs PRDM1/XBP1 differentiation switches",
    ha="left", va="center", color=NAVY, fontsize=9.0, zorder=3
)
ax.text(
    15.8, 4.1,
    "govern global lineage identity, downstream homing profiles (unique homing uB = 2.0–3.6% for core drugs), and rational combination vulnerabilities.",
    ha="left", va="center", color=SLATE, fontsize=8.8, zorder=3
)
ax.text(
    97.2, 3.6,
    "Guo et al. | HemaSphere", ha="right", va="center", color=MUTED, fontsize=8.0, style="italic", zorder=3
)

for d in OUT_DIRS:
    os.makedirs(d, exist_ok=True)
    pdf_p = os.path.join(d, "Graphical_Abstract.pdf")
    png_p = os.path.join(d, "Graphical_Abstract.png")
    fig.savefig(pdf_p, dpi=300, facecolor="#FFFFFF")
    fig.savefig(png_p, dpi=300, facecolor="#FFFFFF")
    print(f"Saved -> {pdf_p} ({os.path.getsize(pdf_p)/1e3:.1f} KB) & {png_p} ({os.path.getsize(png_p)/1e3:.1f} KB)")
plt.close(fig)
