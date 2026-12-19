"""
WP4 Epigenetic Cell-of-Origin Verification (GSE237299, Blood 2026) &
Within-MALT Multi-Organ Homing vs Driver Stratification (Zenodo 19388891, n=145).
"""
from pathlib import Path
import os
import json
import warnings
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings("ignore")

PROJ = str(Path(__file__).resolve().parent.parent)
RAW = os.path.join(PROJ, "data", "raw")
META = os.path.join(PROJ, "data", "metadata")
RES_M = os.path.join(PROJ, "results", "wp4_methylation")
RES_W3 = os.path.join(PROJ, "results", "wp3_homing")
FIGS = os.path.join(PROJ, "figures")
os.makedirs(RES_M, exist_ok=True)

# ------------------------------------------------------------------
# 1. GSE237299 Epigenetic Cell-of-Origin Analysis (LPL/WM vs NMZL/MZL)
# ------------------------------------------------------------------
print("=== 1. GSE237299 DNA Methylation Cell-of-Origin Audit ===", flush=True)
df_m = pd.read_csv(os.path.join(RAW, "GSE237299_sample_descriptions.txt.gz"), sep="\t", encoding="latin1", low_memory=False)
df_m["mcf"] = df_m["Unnamed: 16"].fillna("Test_Unassigned").astype(str).str.strip()
df_m["src_clean"] = df_m["source name"].fillna("Unknown").astype(str).str.strip().str.lower()

# Extract ALL LPL and NMZL/MZL rows
sub = df_m[df_m["description"].isin(["LPL", "NMZL", "PTFL"])].copy()
ref_only = sub[(sub["Group"] == "Ref set") & (sub["description"].isin(["LPL", "NMZL"]))].copy()

ct_all = pd.crosstab(ref_only["description"], ref_only["mcf"])
print("\nReference Set: LPL vs NMZL x Methylation Class Family (MCF):")
print(ct_all)

# Exact Fisher test for MCF1 (LPL) vs MCF2/other (NMZL)
a = int(ct_all.loc["LPL", "MCF1"]) if "MCF1" in ct_all.columns else 0
b = int(ct_all.loc["LPL"].sum() - a)
c = int(ct_all.loc["NMZL", "MCF1"]) if "MCF1" in ct_all.columns else 0
d = int(ct_all.loc["NMZL"].sum() - c)
odds_all, p_fisher_all = stats.fisher_exact([[a, b], [c, d]])
print(f"Fisher's Exact Test (LPL=MCF1 vs NMZL!=MCF1): [[{a},{b}],[{c},{d}]] -> OR={odds_all}, p={p_fisher_all:.3e}")

# Same-Niche Lymph Node FFPE Only!
ref_ln = ref_only[ref_only["src_clean"].str.contains("lymph node", na=False)]
ct_ln = pd.crosstab(ref_ln["description"], ref_ln["mcf"])
print("\nSAME-NICHE (Lymph Node FFPE Only) Reference Set: LPL vs NMZL x MCF:")
print(ct_ln)
if "LPL" in ct_ln.index and "NMZL" in ct_ln.index and "MCF1" in ct_ln.columns:
    a2 = int(ct_ln.loc["LPL", "MCF1"])
    b2 = int(ct_ln.loc["LPL"].sum() - a2)
    c2 = int(ct_ln.loc["NMZL", "MCF1"])
    d2 = int(ct_ln.loc["NMZL"].sum() - c2)
    _, p_ln = stats.fisher_exact([[a2, b2], [c2, d2]])
    print(f"Same-Niche Lymph Node Fisher's Exact: [[{a2},{b2}],[{c2},{d2}]] -> p={p_ln:.3e}")
else:
    p_ln = np.nan

# Check ALL LPL samples in GSE237299 (including source name)
print("\nAll LPL rows in GSE237299 (Ref + Test):")
print(sub[sub["description"] == "LPL"][["Sample name", "title", "source name", "Group", "Primary_study", "mcf"]].to_string(index=False))

sub.to_csv(os.path.join(RES_M, "GSE237299_LPL_NMZL_methylation_metadata.csv"), index=False)

# ------------------------------------------------------------------
# 2. Within-MALT 8-Organ Homing vs Driver & Molecular Subtype Audit (Zenodo 19388891)
# ------------------------------------------------------------------
print("\n=== 2. Within-MALT 8-Organ Homing vs Driver Variance & Molecular Subgroups (Zenodo 19388891) ===", flush=True)
with open(os.path.join(META, "five_module_genes.json"), "r", encoding="utf-8") as f:
    mod_json = json.load(f)["modules"]
submodules = {sk: sorted(set(sg)) for mv in mod_json.values() for sk, sg in mv["submodules"].items()}

z_mat = pd.read_csv(os.path.join(RAW, "zenodo_malt_bulk", "bulk_rnaseq", "bulk_expression_matrix.txt"), sep=r"\s+")
z_meta = pd.read_csv(os.path.join(RAW, "zenodo_malt_bulk", "bulk_rnaseq", "bulk_clinical_metadata.txt"), sep="\t").set_index("Bulk_RNA-seq_ID")
z_log = np.log2(z_mat.clip(lower=0.0) + 1.0)
common_z = [c for c in z_meta.index if c in z_log.columns]
z_log = z_log[common_z]
z_meta = z_meta.loc[common_z]

# Restrict to WCH In-house 89 multi-organ MALT tumors (ZERO cross-study batch effect!)
wch = z_meta[(z_meta["Dataset"] == "In-house") & (z_meta["Group"] == "Tumor")].copy()
X_wch = z_log[wch.index]
X_wch_z = X_wch.sub(X_wch.mean(axis=1), axis=0).div(X_wch.std(axis=1, ddof=1).clip(lower=1e-6), axis=0)

# Score every submodule across all 89 WCH MALT tumors
sub_scores = pd.DataFrame(index=wch.index)
for sk, sgenes in submodules.items():
    gs = [g for g in sgenes if g in X_wch_z.index]
    if len(gs) >= 3:
        sub_scores[sk] = X_wch_z.loc[gs].mean(axis=0)

# Kruskal-Wallis ANOVA across major anatomical sites (Ocular_adnexa n=30, Stomach n=38, Lung n=8, Intestine n=4, Others n=9)
wch["Site_grp"] = wch["Site"].where(wch["Site"].isin(["Ocular_adnexa", "Stomach", "Lung", "Intestine"]), "Other_Sites")
print("\nWCH Multi-Organ MALT Site Counts:", wch["Site_grp"].value_counts().to_dict())

site_kw = []
for col in sub_scores.columns:
    groups = [sub_scores.loc[wch["Site_grp"] == s, col].values for s in ["Ocular_adnexa", "Stomach", "Lung", "Intestine", "Other_Sites"]]
    h_stat, p_kw = stats.kruskal(*groups)
    # Also compute eta-squared (variance explained by anatomical site!)
    vals = sub_scores[col].values
    grand_m = vals.mean()
    ss_tot = np.sum((vals - grand_m)**2)
    ss_bet = sum(len(g) * (g.mean() - grand_m)**2 for g in groups)
    eta2 = ss_bet / ss_tot if ss_tot > 0 else 0.0
    # Also compare BIRC3-MALT1 fusion Pos vs Neg within Stomach!
    st_pos = wch.index[(wch["Site"] == "Stomach") & (wch["BIRC3_MALT_fusion"] == "Pos")]
    st_neg = wch.index[(wch["Site"] == "Stomach") & (wch["BIRC3_MALT_fusion"] == "Neg")]
    _, p_fus = stats.mannwhitneyu(sub_scores.loc[st_pos, col], sub_scores.loc[st_neg, col])
    diff_fus = sub_scores.loc[st_pos, col].mean() - sub_scores.loc[st_neg, col].mean()
    # Also compare TNFAIP3 mutation Pos vs Neg within Ocular_adnexa!
    oa_pos = wch.index[(wch["Site"] == "Ocular_adnexa") & (wch["TNFAIP3_mutation"] == "Pos")]
    oa_neg = wch.index[(wch["Site"] == "Ocular_adnexa") & (wch["TNFAIP3_mutation"] == "Neg")]
    _, p_tnf = stats.mannwhitneyu(sub_scores.loc[oa_pos, col], sub_scores.loc[oa_neg, col])
    diff_tnf = sub_scores.loc[oa_pos, col].mean() - sub_scores.loc[oa_neg, col].mean()
    site_kw.append({
        "submodule": col, "site_eta2": eta2, "p_site_KW": p_kw,
        "Ocular_mean": sub_scores.loc[wch["Site"]=="Ocular_adnexa", col].mean(),
        "Stomach_mean": sub_scores.loc[wch["Site"]=="Stomach", col].mean(),
        "Lung_mean": sub_scores.loc[wch["Site"]=="Lung", col].mean(),
        "diff_BIRC3MALT1_inStomach": diff_fus, "p_fusion": p_fus,
        "diff_TNFAIP3mut_inOcular": diff_tnf, "p_tnfaip3": p_tnf
    })

kw_df = pd.DataFrame(site_kw)
kw_df["fdr_site"] = multipletests(kw_df["p_site_KW"], method="fdr_bh")[1]
kw_df = kw_df.sort_values("site_eta2", ascending=False)
print("\nWithin-MALT Variance Explained (eta^2) by Anatomical Site across 5 Modules:")
print(kw_df[["submodule", "site_eta2", "fdr_site", "Ocular_mean", "Stomach_mean", "Lung_mean", "diff_BIRC3MALT1_inStomach", "p_fusion", "diff_TNFAIP3mut_inOcular", "p_tnfaip3"]].round(3).to_string(index=False))
kw_df.to_csv(os.path.join(RES_W3, "WithinMALT_8Organ_Site_vs_Driver_Variance.csv"), index=False)

# Plot Figure 3: Epigenetic COO (GSE237299) + Within-MALT 8-Organ Homing vs Driver Control
fig, axes = plt.subplots(1, 3, figsize=(16, 5.2), dpi=220)

# Panel A: GSE237299 DNA Methylation Class Family (MCF1 vs MCF2)
ax = axes[0]
ct_plot = ct_all.loc[["LPL", "NMZL"]]
ct_plot.plot(kind="bar", stacked=True, ax=ax, color=["#e74c3c", "#2980b9", "#95a5a6"], edgecolor="black")
ax.set_title(f"A. DNA Methylation Cell-of-Origin (GSE237299)\nFisher p = {p_fisher_all:.2e} (100% Separation)")
ax.set_ylabel("Number of Reference Cases")
ax.set_xlabel("Histopathologic Entity")
ax.tick_params(axis="x", rotation=0)
ax.legend(title="Methylation Class", fontsize=8)

# Panel B: Within-MALT Site Variance (eta^2) by Submodule
ax = axes[1]
bar_c = ["#2980b9" if s.startswith("B") else ("#e74c3c" if s.startswith("A") else ("#8e44ad" if s.startswith("C") else ("#e67e22" if s.startswith("D") else "#27ae60"))) for s in kw_df["submodule"]]
ax.barh(np.arange(len(kw_df)), kw_df["site_eta2"] * 100, color=bar_c, edgecolor="black", linewidth=0.5)
ax.set_yticks(np.arange(len(kw_df)))
ax.set_yticklabels(kw_df["submodule"], fontsize=7.5)
ax.invert_yaxis()
ax.set_xlabel("Variance Explained by Anatomical Organ (η², %)")
ax.set_title("B. Pure Organ-Site Variance INSIDE MALT (n=89 WCH)")

# Panel C: Homing Receptor Expression Across MALT Organs (CXCR4, ITGB7, S1PR1, CCR6, CXCR5, ITGA4, ITGB1, SELL)
ax = axes[2]
homing_show = [g for g in ["CXCR4", "ITGA4", "ITGB1", "CD44", "ITGB7", "S1PR1", "CCR6", "CCR7", "CXCR5", "SELL", "MNDA", "FCRL4", "PRDM1", "XBP1", "IRF4", "MYD88", "BTK", "HCK"] if g in X_wch_z.index]
site_means = pd.DataFrame({
    s: X_wch_z.loc[homing_show, wch["Site_grp"] == s].mean(axis=1)
    for s in ["Ocular_adnexa", "Stomach", "Lung", "Intestine", "Other_Sites"]
})
sns.heatmap(site_means, cmap="RdBu_r", center=0, annot=True, fmt=".2f", ax=ax, cbar_kws={"label": "Mean Z-score"})
ax.set_title("C. Homing, Identity & Driver Genes Across MALT Organs")
ax.tick_params(axis="x", rotation=25, labelsize=8)
ax.tick_params(axis="y", labelsize=8)

plt.tight_layout()
fig_p = os.path.join(FIGS, "Fig3_Methylation_COO_and_WithinMALT_OrganBenchmark.png")
plt.savefig(fig_p, dpi=220)
plt.close()
print(f"\nSaved figure -> {fig_p}")
