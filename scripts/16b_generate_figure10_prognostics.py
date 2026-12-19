#!/usr/bin/env python3
"""
16b_generate_figure10_prognostics.py
================================================================================
Generate Publication-Grade Figure 10 (300 DPI PNG + Vector PDF) in figures_pub/:
  - Figure10_WP8_15Gene_Prognostic_Value_PanLymphoma.png / .pdf

Cohesive Nature / Blood palette & typography matching Figures 1-9.
Visually audited for zero text overlap, dynamic contrast stars, balanced KM splits.
================================================================================
"""

from pathlib import Path
import os
import warnings
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D
import seaborn as sns

warnings.filterwarnings("ignore")

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans", "Helvetica"],
    "font.size": 8.4,
    "axes.titlesize": 9.4,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.6,
    "legend.fontsize": 7.0,
    "legend.frameon": True,
    "legend.framealpha": 0.94,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

PROJ = str(Path(__file__).resolve().parent.parent)
RES  = os.path.join(PROJ, "results", "wp8_prognosis")
SIG_P = os.path.join(PROJ, "results", "wp8_factorial_cll", "WP8_Model8_5_3Class_ZeroHoming_Signature.csv")
PUB  = os.path.join(PROJ, "figures_pub")
os.makedirs(PUB, exist_ok=True)

COL_WM    = "#6A3D9A"
COL_RISK  = "#C0392B"
COL_LOW   = "#1F78B4"
COL_CLL   = "#1B9E77"
COL_MCD   = "#D95F02"
COL_GRAY  = "#7F8C8D"

def add_panel_label(ax, letter, x=-0.12, y=1.10):
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=13.5, fontweight="bold",
            va="top", ha="left", color="#111111")

def km_curve(time, event):
    t = np.asarray(time, float); e = np.asarray(event, int)
    valid = np.isfinite(t) & np.isfinite(e) & (t > 0)
    t, e = t[valid], e[valid]
    uniq_t = np.sort(np.unique(t))
    times, surv, ci_lo, ci_hi = [0.0], [1.0], [1.0], [1.0]
    s, var_sum = 1.0, 0.0
    for ut in uniq_t:
        nr = int(np.sum(t >= ut))
        nd = int(np.sum((t == ut) & (e == 1)))
        if nd > 0 and nr > 0:
            s *= (1.0 - nd / nr)
            if nr > nd:
                var_sum += nd / (nr * (nr - nd))
            se = s * np.sqrt(var_sum)
            times.append(float(ut)); surv.append(float(s))
            ci_lo.append(float(max(0.0, s - 1.96 * se)))
            ci_hi.append(float(min(1.0, s + 1.96 * se)))
    if len(t) > 0 and times[-1] < float(t.max()):
        times.append(float(t.max())); surv.append(surv[-1])
        ci_lo.append(ci_lo[-1]); ci_hi.append(ci_hi[-1])
    return np.array(times), np.array(surv), np.array(ci_lo), np.array(ci_hi)

def logrank_2group(time, event, group):
    t = np.asarray(time, float); e = np.asarray(event, int); g = np.asarray(group, int)
    valid = np.isfinite(t) & np.isfinite(e) & np.isfinite(g) & (t > 0)
    t, e, g = t[valid], e[valid], g[valid]
    O1 = E1 = V = 0.0
    for ut in np.sort(np.unique(t[e == 1])):
        ar = (t >= ut); n = int(ar.sum())
        if n <= 1: continue
        n1 = int((ar & (g == 1)).sum()); n0 = n - n1
        d = int(((t == ut) & (e == 1)).sum())
        d1 = int(((t == ut) & (e == 1) & (g == 1)).sum())
        O1 += d1; E1 += n1 * d / n; V += (n1 * n0 * d * (n - d)) / (n * n * (n - 1))
    chi2 = ((O1 - E1) ** 2) / V if V > 1e-12 else 0.0
    return chi2, float(1.0 - stats.chi2.cdf(chi2, 1))

def plot_km_pair(ax, df, tcol, ecol, gcol, lbl0, lbl1, col0, col1, title, xlabel, ylabel,
                 stats_lines, xmax=None, legend_loc="lower left", stats_pos=(0.03, 0.24)):
    sub = df[[tcol, ecol, gcol]].dropna()
    sub = sub[sub[tcol] > 0]
    for gv, lbl, col in [(0, lbl0, col0), (1, lbl1, col1)]:
        sg = sub[sub[gcol] == gv]
        ts, sv, lo, hi = km_curve(sg[tcol], sg[ecol])
        n_g = len(sg); ev_g = int(sg[ecol].sum())
        ax.step(ts, sv, where="post", color=col, lw=2.0, label=f"{lbl} (n={n_g}, ev={ev_g})")
        ax.fill_between(ts, lo, hi, step="post", color=col, alpha=0.14, lw=0)
        cens = sg[sg[ecol] == 0]
        if len(cens) > 0:
            ct = cens[tcol].values
            idx = np.clip(np.searchsorted(ts, ct, side="right") - 1, 0, len(sv) - 1)
            ax.plot(ct, sv[idx], "|", color=col, ms=4.5, alpha=0.65, mew=0.9)
    ax.set_ylim(-0.02, 1.04)
    if xmax is not None:
        ax.set_xlim(0, xmax)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title, pad=6, fontsize=8.7)
    ax.grid(axis="y", ls=":", alpha=0.35)
    ax.legend(loc=legend_loc, fontsize=6.5, handlelength=1.35, borderpad=0.32, labelspacing=0.22)
    ax.text(stats_pos[0], stats_pos[1], "\n".join(stats_lines), transform=ax.transAxes,
            fontsize=6.6, va="bottom", ha="left",
            bbox=dict(boxstyle="round,pad=0.28", fc="#FAFAFA", ec="#CCCCCC", alpha=0.93))

# ==============================================================================
# BUILD FIGURE 10: 2 x 3 LAYOUT (20.6 x 13.0 in)
# ==============================================================================
print("=== Generating Publication Figure 10 (Polished 2nd Pass) ===", flush=True)
fig = plt.figure(figsize=(20.6, 13.0))
outer = gridspec.GridSpec(2, 3, figure=fig, width_ratios=[1.20, 1.10, 1.05], height_ratios=[1.02, 1.05],
                          wspace=0.28, hspace=0.36, left=0.068, right=0.985, top=0.892, bottom=0.065)

# ------------------------------------------------------------------------------
# PANEL A: 15-Gene Univariate Cox log2(HR) Heatmap + CLL & DLBCL Meta-Analysis
# ------------------------------------------------------------------------------
axA = fig.add_subplot(outer[0, 0])
p2 = pd.read_csv(os.path.join(RES, "P2_PerGene_Univariate_Cox_AllCohorts.csv"))
meta = pd.read_csv(os.path.join(RES, "P2_CrossCohort_MetaAnalysis_15Genes.csv"))
sig15 = pd.read_csv(SIG_P, index_col=0)

def gene_badge(g):
    r = sig15.loc[g, ["Coef_WM", "Coef_MZL", "Coef_CLL"]]
    dom = r.abs().idxmax().replace("Coef_", "")
    sgn = "+" if r[f"Coef_{dom}"] > 0 else "-"
    return f"{g} ({dom}{sgn})"

gene_order = [
    "PKM", "TOP2A", "TCL1A", "TNFRSF17", "CR2", "CRY1", "FOSB", "EGR1",
    "ROR1", "IL6", "CD9", "SPRY2", "CXCL8", "HES1", "EBF1"
]
coh_cols = [
    ("Zenodo_MALT_PFS",   "MALT\nPFS"),
    ("GSE39671_CLL_TTFT", "CLL-39671\nTTFT"),
    ("GSE22762_CLL_TTFT", "CLL-22762\nTTFT"),
    ("GSE22762_CLL_OS",   "CLL-22762\nOS"),
    ("PACE_CLL_TTFT",     "PACE CD19+\nTTFT"),
    ("PACE_CLL_OS",       "PACE CD19+\nOS"),
    ("Schmitz_DLBCL_PFS", "Schmitz\nPFS"),
    ("Schmitz_DLBCL_OS",  "Schmitz\nOS"),
    ("GSE10846_DLBCL_OS", "GSE10846\nOS"),
]
piv_hr = p2.pivot(index="Gene", columns="Cohort_EP", values="HR")
piv_p  = p2.pivot(index="Gene", columns="Cohort_EP", values="p_val")
meta_cll = meta[meta["Meta_Group"] == "CLL_TTFT_3Cohorts"].set_index("Gene")
meta_dlb = meta[meta["Meta_Group"] == "DLBCL_OS_All"].set_index("Gene")

mat_log2 = pd.DataFrame(index=gene_order, columns=[lbl for _, lbl in coh_cols] + ["Meta\nCLL", "Meta\nDLBCL"], dtype=float)
mat_star = pd.DataFrame("", index=gene_order, columns=mat_log2.columns)

for g in gene_order:
    for cep, lbl in coh_cols:
        hr = piv_hr.loc[g, cep]; pv = piv_p.loc[g, cep]
        mat_log2.loc[g, lbl] = np.log2(hr) if pd.notna(hr) and hr > 0 else np.nan
        mat_star.loc[g, lbl] = "***" if pv < 0.001 else ("**" if pv < 0.01 else ("*" if pv < 0.05 else ""))
    for m_df, mlbl in [(meta_cll, "Meta\nCLL"), (meta_dlb, "Meta\nDLBCL")]:
        hr = m_df.loc[g, "HR"]; pv = m_df.loc[g, "p_val"]
        mat_log2.loc[g, mlbl] = np.log2(hr) if pd.notna(hr) and hr > 0 else np.nan
        mat_star.loc[g, mlbl] = "***" if pv < 0.001 else ("**" if pv < 0.01 else ("*" if pv < 0.05 else ""))

mat_log2.index = [gene_badge(g) for g in gene_order]
mat_star.index = mat_log2.index

sns.heatmap(
    mat_log2.astype(float), ax=axA, cmap="RdBu_r", center=0.0, vmin=-0.95, vmax=0.95,
    annot=False, linewidths=0.45, linecolor="#E5E7EB",
    cbar_kws={"label": "log2(HR per 1-SD)", "shrink": 0.78, "pad": 0.02}
)
# Dynamic high-contrast star annotations (white on dark red/blue, black on light cells!)
arr_v = mat_log2.values.astype(float)
arr_s = mat_star.values
for r_i in range(arr_v.shape[0]):
    for c_i in range(arr_v.shape[1]):
        st = arr_s[r_i, c_i]
        if st:
            tc = "white" if abs(arr_v[r_i, c_i]) >= 0.62 else "#111111"
            axA.text(c_i + 0.5, r_i + 0.54, st, ha="center", va="center",
                     fontsize=8.5, fontweight="bold", color=tc)

for xdiv, lw, col in [(1.0, 1.3, "#333333"), (6.0, 1.3, "#333333"), (9.0, 2.0, "#111111")]:
    axA.axvline(xdiv, color=col, lw=lw)
axA.set_xticklabels(axA.get_xticklabels(), rotation=38, ha="right", fontsize=6.9)
axA.set_yticklabels(axA.get_yticklabels(), rotation=0, fontsize=7.1)
axA.set_title("15-Gene Univariate Cox HR & Meta-Analysis (7 Cohorts, n=1,167)", pad=8)
add_panel_label(axA, "A", x=-0.24, y=1.08)

# ------------------------------------------------------------------------------
# PANEL B: Zero-Overfitting Locked Diagnostic Axis (LogOdds WM vs MZL) in CLL
# ------------------------------------------------------------------------------
gsB = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[0, 1], wspace=0.30)
axB1 = fig.add_subplot(gsB[0, 0])
axB2 = fig.add_subplot(gsB[0, 1])

df_pace_os = pd.read_csv(os.path.join(RES, "SampleLevel_CLLPRS_PACE_CLL_OS.csv"), index_col=0)
df_pace_os["LO_High"] = (df_pace_os["LogOdds_WM_vs_MZL"] >= df_pace_os["LogOdds_WM_vs_MZL"].median()).astype(int)
_, p_b1 = logrank_2group(df_pace_os["OS_years"], df_pace_os["OS_event"], df_pace_os["LO_High"])
plot_km_pair(
    axB1, df_pace_os, "OS_years", "OS_event", "LO_High",
    lbl0="Low (MZL/BCR-like)", lbl1="High (WM/Quiesc.)",
    col0=COL_RISK, col1=COL_LOW,
    title="PACE CD19+ CLL OS\n(Bulk RNA-seq, n=122)",
    xlabel="Overall Survival (Years)", ylabel="Survival Probability",
    stats_lines=[
        f"Log-Rank p = {p_b1:.3f}",
        "Cox HR = 0.50 (p=0.0017)",
        "Adj HR = 0.50 (p=0.0074)",
        "C = 0.690 (0 survival fit)"
    ],
    xmax=4.1, legend_loc="lower left", stats_pos=(0.03, 0.24)
)
add_panel_label(axB1, "B", x=-0.26, y=1.10)

df_g39 = pd.read_csv(os.path.join(RES, "SampleLevel_PACEPRS_GSE39671_CLL_TTFT.csv"), index_col=0)
df_g39["LO_High"] = (df_g39["LogOdds_WM_vs_MZL"] >= df_g39["LogOdds_WM_vs_MZL"].median()).astype(int)
_, p_b2 = logrank_2group(df_g39["TTFT_years"], df_g39["TTFT_event"], df_g39["LO_High"])
plot_km_pair(
    axB2, df_g39, "TTFT_years", "TTFT_event", "LO_High",
    lbl0="Low (MZL/BCR-like)", lbl1="High (WM/Quiesc.)",
    col0=COL_RISK, col1=COL_LOW,
    title="GSE39671 CLL TTFT\n(Held-Out GPL570, n=130)",
    xlabel="Time to First Treatment (Yr)", ylabel="Treatment-Free Prob.",
    stats_lines=[
        f"Log-Rank p = {p_b2:.4f}",
        "Cox HR = 0.71 (p=0.0042)",
        "Adj HR = 0.76 (p=0.022)",
        "dC = +0.059 over IGHV"
    ],
    xmax=12.5, legend_loc="upper right", stats_pos=(0.03, 0.04)
)

# ------------------------------------------------------------------------------
# PANEL C: Bidirectional Cross-Platform 15G-PRS Blind External Validation
# ------------------------------------------------------------------------------
gsC = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[0, 2], wspace=0.30)
axC1 = fig.add_subplot(gsC[0, 0])
axC2 = fig.add_subplot(gsC[0, 1])

df_c1 = pd.read_csv(os.path.join(RES, "SampleLevel_PACEPRS_GSE22762_CLL_OS.csv"), index_col=0)
_, p_c1 = logrank_2group(df_c1["OS_years"], df_c1["OS_event"], df_c1["High_TrainMed"])
plot_km_pair(
    axC1, df_c1, "OS_years", "OS_event", "High_TrainMed",
    lbl0="Low 15G-PRS", lbl1="High 15G-PRS",
    col0=COL_CLL, col1=COL_RISK,
    title="PACE RNA -> GSE22762\nBlind CLL OS (n=107)",
    xlabel="Overall Survival (Years)", ylabel="Survival Probability",
    stats_lines=[
        f"TrainMed KM p = {p_c1:.3f}",
        "Cox HR = 1.71 (p=0.010)",
        "Adj HR = 1.76 (p=0.0091)",
        "dC = +0.061 (C=0.701)"
    ],
    xmax=9.2, legend_loc="lower left", stats_pos=(0.03, 0.24)
)
add_panel_label(axC1, "C", x=-0.26, y=1.10)

df_c2 = pd.read_csv(os.path.join(RES, "SampleLevel_GSE10846PRS_Schmitz_DLBCL_PFS.csv"), index_col=0)
_, p_c2 = logrank_2group(df_c2["PFS_years"], df_c2["PFS_event"], df_c2["High_CohMed"])
plot_km_pair(
    axC2, df_c2, "PFS_years", "PFS_event", "High_CohMed",
    lbl0="Low 15G-PRS", lbl1="High 15G-PRS",
    col0=COL_LOW, col1=COL_MCD,
    title="GSE10846 -> Schmitz\nBlind DLBCL PFS (n=203)",
    xlabel="Progression-Free Survival (Yr)", ylabel="PFS Probability",
    stats_lines=[
        f"Log-Rank p = {p_c2:.3f}",
        "213-RZ HR = 1.38 (p=0.0046)",
        "15G-Only HR = 1.25 (p=0.027)",
        "Locked P_MZL Adj p=0.020"
    ],
    xmax=12.5, legend_loc="upper right", stats_pos=(0.03, 0.04)
)

# ------------------------------------------------------------------------------
# PANEL D: Indolent MALT PFS (Zenodo, n=88) — KM (PKM) + Incremental C-Index
# ------------------------------------------------------------------------------
gsD = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[1, 0], width_ratios=[1.12, 1.0], wspace=0.40)
axD1 = fig.add_subplot(gsD[0, 0])
axD2 = fig.add_subplot(gsD[0, 1])

df_zm = pd.read_csv(os.path.join(RES, "SampleLevel_Zenodo_MALT_With15G.csv"), index_col=0)
df_zm = df_zm[df_zm["PFS_years"].notna() & df_zm["PFS_event"].notna() & (df_zm["PFS_years"] > 0)].copy()
df_zm["PKM_High"] = (df_zm["PKM"] >= df_zm["PKM"].median()).astype(int)
_, p_d1 = logrank_2group(df_zm["PFS_years"], df_zm["PFS_event"], df_zm["PKM_High"])
plot_km_pair(
    axD1, df_zm, "PFS_years", "PFS_event", "PKM_High",
    lbl0="PKM Low", lbl1="PKM High",
    col0=COL_LOW, col1=COL_RISK,
    title="Zenodo 8-Organ MALT PFS\n(Bulk RNA-seq, n=88, 13 ev)",
    xlabel="Progression-Free Survival (Yr)", ylabel="PFS Probability",
    stats_lines=[
        f"Log-Rank p = {p_d1:.4f}",
        "Uni HR = 2.67 (p=0.013)",
        "Adj HR = 3.61 (p=0.0084)",
        "adj. Stage + BIRC3::MALT1"
    ],
    xmax=7.4, legend_loc="lower left", stats_pos=(0.03, 0.24)
)
add_panel_label(axD1, "D", x=-0.28, y=1.10)

# D2: Incremental C-Index Bar Chart — crisp white inside-bar C-index + right-aligned LRT p inside axes!
m_labels = [
    "Clinical Base\n(Stage+Fusion)",
    "+ 15G-MALT\n(5-Fold OOF)",
    "+ PKM\n(15G Marker)",
    "+ Blind 15G-PRS\n(GSE10846)",
    "+ TOP2A\n(15G Marker)",
]
m_cvals = [0.717, 0.844, 0.844, 0.861, 0.875]
m_lrt   = ["Ref", "p=0.0014", "p=0.0013", "p=0.0008", "p=5.3e-5"]
m_cols  = [COL_GRAY, COL_WM, COL_MCD, COL_CLL, COL_RISK]
y_pos = np.arange(len(m_labels))
axD2.barh(y_pos, m_cvals, color=m_cols, height=0.58, edgecolor="#222222", lw=0.7, alpha=0.92)
axD2.axvline(0.717, color="#333333", ls="--", lw=1.0, alpha=0.8)
axD2.set_yticks(y_pos)
axD2.set_yticklabels(m_labels, fontsize=6.7)
axD2.invert_yaxis()
axD2.set_xlim(0.50, 1.24)
axD2.set_xticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
axD2.set_xlabel("Harrell's C-Index (MALT PFS)")
axD2.set_title("MALT PFS Incremental C-Index\n(+0.127 to +0.158 Gain)", pad=6, fontsize=8.6)
axD2.grid(axis="x", ls=":", alpha=0.35)
for i, (cv, lrt) in enumerate(zip(m_cvals, m_lrt)):
    # Place C-index and LRT p cleanly in dark ink to the right of each bar (zero white text!)
    lbl_txt = f"{cv:.3f} (Ref)" if i == 0 else f"{cv:.3f} ({lrt})"
    axD2.text(cv + 0.012, i, lbl_txt, va="center", ha="left", fontsize=6.4,
              fontweight="bold", color="#111827")

# ------------------------------------------------------------------------------
# PANEL E: Multivariable Clinical Independence Forest Plot (CLL, MALT, DLBCL)
# ------------------------------------------------------------------------------
axE = fig.add_subplot(outer[1, 1])
p1b = pd.read_csv(os.path.join(RES, "P1b_Locked_Diagnostic_Axis_Multivariable_Summary.csv")).set_index("Model_Tag")
p4b = pd.read_csv(os.path.join(RES, "P4b_Bidirectional_PRS_Multivariable_Summary.csv")).set_index("Model_Tag")
p4c = pd.read_csv(os.path.join(RES, "P4c_SingleGene_Anchors_Multivariable_Summary.csv")).set_index("Model_Tag")

forest_specs = [
    ("PACE OS: Locked WM/MZL\n(adj. IGHV+TP53+Age+Tx)",        p1b.loc["PACE_CLL_OS_LogOddsWMvsMZL_FullClin"],     COL_CLL),
    ("PACE TTFT: Locked WM/MZL\n(adj. IGHV+TP53+MYD88+Age+Tx)", p1b.loc["PACE_CLL_TTFT_LogOddsWMvsMZL_FullClin"],   COL_CLL),
    ("GSE39671 TTFT: Locked WM/MZL\n(adj. IGHV-surr)",          p1b.loc["GSE39671_CLL_TTFT_LogOddsWMvsMZL_IGHV"],   COL_CLL),
    ("GSE22762 OS: Blind PACE-PRS\n(adj. IGHV-surr)",           p4b.loc["PACEPRS_on_GSE22762_OS_IGHVsurr"],         COL_CLL),
    ("GSE22762 OS: PKM (15G)\n(adj. IGHV-surr)",                p4c.loc["GSE22762_CLL_OS_PKM_IGHVsurr"],            COL_CLL),
    ("MALT PFS: Blind 15G-PRS\n(adj. Stage+BIRC3::MALT1)",      p4b.loc["GSE10846PRS_on_ZenodoMALT_PFS_Stg_Fus"],   COL_LOW),
    ("MALT PFS: TOP2A (15G)\n(adj. Stage+BIRC3::MALT1)",        p4c.loc["Zenodo_MALT_PFS_TOP2A_Stg_Fus"],           COL_LOW),
    ("MALT PFS: PKM (15G)\n(adj. Stage+BIRC3::MALT1)",          p4c.loc["Zenodo_MALT_PFS_PKM_Stg_Fus"],             COL_LOW),
    ("Schmitz PFS: Locked P_MZL\n(adj. IPI+COO+MCD)",           p1b.loc["Schmitz_DLBCL_PFS_P_MZL_IPI_COO_MCD"],     COL_MCD),
    ("Schmitz OS: Locked P_MZL\n(adj. IPI+COO+MCD)",            p1b.loc["Schmitz_DLBCL_OS_P_MZL_IPI_COO_MCD"],      COL_MCD),
    ("Schmitz OS: EBF1 (15G)\n(adj. IPI+COO+MCD)",              p4c.loc["Schmitz_DLBCL_OS_EBF1_IPI_COO_MCD"],       COL_MCD),
    ("GSE10846 OS: EBF1 (15G)\n(adj. IPI+COO+R-CHOP)",          p4c.loc["GSE10846_DLBCL_OS_EBF1_IPI_COO_Tx"],       COL_MCD),
]

y_f = np.arange(len(forest_specs))
axE.axvline(1.0, color="#222222", ls="--", lw=1.0, alpha=0.8)
for i, (lbl, rec, col) in enumerate(forest_specs):
    hr, lo, hi, pv = float(rec["Adj_HR"]), float(rec["Adj_HR_lo95"]), float(rec["Adj_HR_hi95"]), float(rec["Adj_p"])
    axE.plot([lo, hi], [i, i], color=col, lw=1.8, alpha=0.9)
    mk = "o" if pv < 0.05 else "s"
    fc = col if pv < 0.05 else "white"
    axE.scatter([hr], [i], color=fc, edgecolor=col, s=40, marker=mk, zorder=5, lw=1.4)
    p_str = f"p={pv:.4f}" if pv < 0.001 else f"p={pv:.3f}"
    axE.text(17.5, i, f"{hr:.2f} ({lo:.2f}-{hi:.2f}) {p_str}", va="center", ha="left",
             fontsize=6.2, fontweight="bold" if pv < 0.05 else "normal", color="#111111", clip_on=False)

axE.axhline(4.5, color="#CCCCCC", ls=":", lw=0.9)
axE.axhline(7.5, color="#CCCCCC", ls=":", lw=0.9)
axE.set_xscale("log")
axE.set_xlim(0.22, 16.0)
axE.set_xticks([0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 15.0])
axE.set_xticklabels(["0.25", "0.5", "1", "2", "4", "8", "15"], fontsize=7.2)
axE.set_yticks(y_f)
axE.set_yticklabels([x[0] for x in forest_specs], fontsize=6.3)
axE.invert_yaxis()
axE.set_xlabel("Multivariable Adjusted HR per 1-SD (95% CI)")
axE.set_title("Multivariable Clinical Independence Across B-NHL", pad=8, loc="left")
leg_e = [
    Line2D([0], [0], marker="o", color=COL_CLL, label="CLL", ms=5.2, lw=1.5),
    Line2D([0], [0], marker="o", color=COL_LOW, label="MALT", ms=5.2, lw=1.5),
    Line2D([0], [0], marker="o", color=COL_MCD, label="DLBCL", ms=5.2, lw=1.5),
    Line2D([0], [0], marker="s", color=COL_GRAY, mfc="white", label="p=0.05-0.07", ms=4.8, lw=0),
]
axE.legend(handles=leg_e, loc="lower left", fontsize=6.1, ncol=2, borderpad=0.28, handletextpad=0.28)
add_panel_label(axE, "E", x=-0.42, y=1.08)

# ------------------------------------------------------------------------------
# PANEL F: WM Progression Continuum (GSE171739 & GSE232994) + PBMC Purity Trap
# ------------------------------------------------------------------------------
gsF = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[1, 2], width_ratios=[1.12, 0.96], wspace=0.45)
axF1 = fig.add_subplot(gsF[0, 0])
axF2 = fig.add_subplot(gsF[0, 1])

s17 = pd.read_csv(os.path.join(RES, "P5_GSE171739_SampleLevel_15Genes.csv"), index_col=0)
stages = ["Normal_B_BM", "IgM_MGUS_CD19", "WM_CD19", "WM_CD138"]
st_lbls = ["Normal\nBM B\n(n=7)", "IgM\nMGUS\n(n=13)", "WM\nCD19+\n(n=36)", "WM\nCD138+\n(n=32)"]
xs = np.arange(len(stages))

prog_genes = [
    ("TCL1A", COL_RISK,  "o", "TCL1A (p=0.0028; MGUS->WM p=0.0006)"),
    ("HES1",  COL_WM,    "s", "HES1 (p=0.014; RNAseq p=0.0037)"),
    ("PKM",   COL_MCD,   "^", "PKM (p=0.046; MGUS->WM p=0.015)"),
    ("CRY1",  COL_LOW,   "D", "CRY1 (p=0.023; RNAseq p=0.022)"),
]
for g, col, mk, lbl in prog_genes:
    means = [s17.loc[s17["label"] == st, g].mean() for st in stages]
    sems  = [s17.loc[s17["label"] == st, g].sem()  for st in stages]
    axF1.errorbar(xs, means, yerr=sems, color=col, marker=mk, ms=5.2, lw=1.9, capsize=3, label=lbl)

axF1.axhline(0.0, color="#CCCCCC", ls=":", lw=0.8)
axF1.set_xticks(xs)
axF1.set_xticklabels(st_lbls, fontsize=6.6)
axF1.set_ylabel("Within-Sample Blom Rank-Z (Mean +/- SEM)")
axF1.set_title("WM Progression Axis\n(GSE171739 + GSE232994)", pad=6, fontsize=8.6)
axF1.set_ylim(-2.65, 1.32)
axF1.grid(axis="y", ls=":", alpha=0.35)
axF1.legend(loc="lower left", fontsize=5.8, borderpad=0.28, labelspacing=0.20)
add_panel_label(axF1, "F", x=-0.28, y=1.10)

pur_rows = [
    ("GSE39671\nPBMC TTFT", 0.624, 2.95e-5, 0.706, 0.0066),
    ("GSE22762\nPBMC OS",   0.566, 0.0035,  0.443, 0.00051),
    ("GSE22762\nPBMC TTFT", 0.730, 0.032,   0.448, 3.66e-5),
    ("PACE CD19+\nPure TTFT",1.138, 0.260,  1.259, 0.041),
    ("PACE CD19+\nPure OS", 1.181, 0.392,   1.066, 0.770),
]
yp = np.arange(len(pur_rows))
h_bar = 0.34
my_hrs = [r[1] for r in pur_rows]
tc_hrs = [r[3] for r in pur_rows]
axF2.axvline(0.0, color="#222222", ls="--", lw=1.0)
axF2.barh(yp - h_bar/2, [np.log2(v) for v in my_hrs], height=h_bar, color="#E67E22", edgecolor="#222222", lw=0.6, label="Myeloid (CD14/LYZ)")
axF2.barh(yp + h_bar/2, [np.log2(v) for v in tc_hrs], height=h_bar, color="#3498DB", edgecolor="#222222", lw=0.6, label="T-Cell (CD3D/E)")
for i, (_, mhr, mp, thr, tp) in enumerate(pur_rows):
    ms = "***" if mp < 0.001 else ("**" if mp < 0.01 else ("*" if mp < 0.05 else "ns"))
    ts = "***" if tp < 0.001 else ("**" if tp < 0.01 else ("*" if tp < 0.05 else "ns"))
    mx = np.log2(mhr); tx = np.log2(thr)
    axF2.text(mx + (0.04 if mx >= 0 else -0.04), i - h_bar/2, ms, va="center",
              ha="left" if mx >= 0 else "right", fontsize=6.3, fontweight="bold" if ms != "ns" else "normal")
    axF2.text(tx + (0.04 if tx >= 0 else -0.04), i + h_bar/2, ts, va="center",
              ha="left" if tx >= 0 else "right", fontsize=6.3, fontweight="bold" if ts != "ns" else "normal")
axF2.axhline(2.5, color="#555555", ls=":", lw=1.0)
axF2.set_yticks(yp)
axF2.set_yticklabels([r[0] for r in pur_rows], fontsize=6.4)
axF2.invert_yaxis()
axF2.set_xlim(-1.55, 0.72)
axF2.set_xlabel("log2(HR) of Non-B Dilution")
axF2.set_title("PBMC Dilution Control\n(Why CD19+ Train Transfers)", pad=6, fontsize=8.5)
axF2.grid(axis="x", ls=":", alpha=0.35)
axF2.legend(loc="lower left", fontsize=5.8, borderpad=0.28)

# Fine-tune horizontal placement of bottom row (D, E, F) for crystal-clear breathing room!
posD2 = axD2.get_position()
axD2.set_position([posD2.x0 - 0.006, posD2.y0, posD2.width * 0.96, posD2.height])
posE = axE.get_position()
axE.set_position([posE.x0 + 0.042, posE.y0, posE.width * 0.64, posE.height])
posF1 = axF1.get_position()
posF2 = axF2.get_position()
axF1.set_position([posF1.x0 + 0.025, posF1.y0, posF1.width * 0.94, posF1.height])
axF2.set_position([posF2.x0 + 0.015, posF2.y0, posF2.width * 0.94, posF2.height])

# Super-title with generous headroom above Panels A/B/C
fig.suptitle(
    "Figure 10. Pan-Lymphoma Prognostic Utility of the 15-Gene Zero-Homing Signature Across Indolent (MALT, CLL, WM) and Aggressive (DLBCL) B-NHL (7 Survival + 2 WM Cohorts, n = 1,283)",
    fontsize=11.3, fontweight="bold", y=0.968, color="#111111"
)

out_png = os.path.join(PUB, "Figure10_WP8_15Gene_Prognostic_Value_PanLymphoma.png")
out_pdf = os.path.join(PUB, "Figure10_WP8_15Gene_Prognostic_Value_PanLymphoma.pdf")
fig.savefig(out_png, dpi=300)
fig.savefig(out_pdf)
plt.close(fig)
print(f"[SAVED] {out_png} & .pdf", flush=True)
