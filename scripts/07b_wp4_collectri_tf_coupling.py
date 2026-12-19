"""
WP4 Master Regulator & Homing-Differentiation Coupling Analysis using CollecTRI (decoupleR):
  1. Infers TF regulon activity (ULM on CollecTRI human GRN) across WM (Overall, C1, C2) vs MALT (OAML, ConjMALT, OrbMALT-vs-IgG4) and Within-MALT (Ocular vs Gastric).
  2. Directly maps curated TF -> Target regulatory edges from CollecTRI onto Module B (Homing Receptors) vs Module A (Core Drivers) vs Module C (Differentiation/UPR) to test the Master Regulator Coupling Hypothesis!
  3. Stratifies GSE232994 WM patients along the MBC-like vs PC-like differentiation axis and compares distance to OAML/MALT.
"""
from pathlib import Path
import os
import json
import warnings
import numpy as np
import pandas as pd
from scipy import stats
import decoupler as dc
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings("ignore")

PROJ = str(Path(__file__).resolve().parent.parent)
META = os.path.join(PROJ, "data", "metadata")
RES_W2 = os.path.join(PROJ, "results", "wp2_drivers")
RES_W3 = os.path.join(PROJ, "results", "wp3_homing")
FIGS = os.path.join(PROJ, "figures")

with open(os.path.join(META, "five_module_genes.json"), "r", encoding="utf-8") as f:
    mod_json = json.load(f)["modules"]
modules = {mk: sorted(set(g for sg in mv["submodules"].values() for g in sg)) for mk, mv in mod_json.items()}
homing_strict = set(mod_json["Module_B_Homing_Adhesion"]["strict_receptors_only"])
homing_ext = set(modules["Module_B_Homing_Adhesion"])
diff_mod = set(modules["Module_C_Diff_Identity_UPR"])
driver_mod = set(modules["Module_A_Core_MYD88_Driver"])

# 1. Load Bulk Tumor-vs-Normal LFC contrasts from script 06
lfc_df = pd.read_csv(os.path.join(RES_W3, "Bulk_WithinCohort_LFC_and_DiD.csv"), index_col=0)
print(f"Loaded Bulk LFC contrast matrix: {lfc_df.shape}", flush=True)

# 2. Fetch CollecTRI human TF-target regulatory network
print("Loading CollecTRI human GRN via decoupleR...", flush=True)
collectri = dc.op.collectri(organism="human")
print(f"CollecTRI edges={len(collectri):,}, unique TFs={collectri['source'].nunique():,}, unique targets={collectri['target'].nunique():,}")

# 3. Infer TF activities across Bulk contrasts
contrasts = ["WM_vs_HDBM", "WM_C1_vs_HDBM", "WM_C2_vs_HDBM", "OAML_vs_NormOcular",
             "ConjMALT_vs_NormConj", "OrbMALT_vs_IgG4ROD", "WithinMALT_Ocular_vs_Gastric", "DiD_WM_minus_OAML"]
mat_in = lfc_df[contrasts].T.fillna(0.0)
tf_acts, tf_pvals = dc.mt.ulm(data=mat_in, net=collectri)
tf_acts.to_csv(os.path.join(RES_W2, "Bulk_CollecTRI_TF_activities.csv"))
tf_pvals.to_csv(os.path.join(RES_W2, "Bulk_CollecTRI_TF_pvals.csv"))

key_tfs = [t for t in [
    "NFKB1", "RELA", "REL", "RELB", "NFKB2", "STAT3", "MYC",          # Core MYD88/NFkB/Survival TFs
    "PRDM1", "IRF4", "XBP1", "ATF4", "ATF6", "CREB3L2",               # Plasma Cell / UPR TFs
    "PAX5", "EBF1", "SPI1", "SPIB", "TCF3", "POU2F2", "BACH2", "BCL6", "FOXO1", # B-cell / MBC Identity TFs
    "KLF2", "RBPJ", "NOTCH2", "EGR1", "FOS", "JUN", "IRF1", "IRF7", "STAT1", "CIITA" # MZ/Homing/MAPK/IFN TFs
] if t in tf_acts.columns]

print("\n=== Key Master TF Regulon Activities (CollecTRI ULM on LFC) ===")
print(tf_acts[key_tfs].T.round(2).to_string())

# 4. Quantitative Coupling Audit: Which Master TFs directly co-regulate BOTH Homing Receptors (Module B) AND Differentiation/Drivers (Module C / A)?
print("\n=== WP4 Direct Transcriptional Coupling Audit (CollecTRI Edges) ===")
coupling_rows = []
for tf in key_tfs:
    sub_e = collectri[collectri["source"] == tf]
    tgts = set(sub_e["target"])
    h_str = sorted(tgts & homing_strict)
    h_ext = sorted(tgts & homing_ext)
    c_hits = sorted(tgts & diff_mod)
    a_hits = sorted(tgts & driver_mod)
    # Fisher enrichment of homing_ext among TF targets
    total_bg = collectri["target"].nunique()
    k_in = len(h_ext)
    m_tf = len(tgts)
    n_hom = len(homing_ext & set(collectri["target"]))
    _, p_hom = stats.fisher_exact([[k_in, max(0, m_tf - k_in)], [max(0, n_hom - k_in), max(0, total_bg - m_tf - n_hom + k_in)]], alternative="greater")
    k_c = len(c_hits)
    n_c = len(diff_mod & set(collectri["target"]))
    _, p_c = stats.fisher_exact([[k_c, max(0, m_tf - k_c)], [max(0, n_c - k_c), max(0, total_bg - m_tf - n_c + k_c)]], alternative="greater")
    coupling_rows.append({
        "TF": tf, "n_targets": m_tf,
        "n_Homing_Strict": len(h_str), "Homing_Strict_targets": ",".join(h_str),
        "n_Homing_Ext": len(h_ext), "p_enrich_Homing": p_hom,
        "n_Diff_UPR": len(c_hits), "p_enrich_Diff": p_c,
        "n_Core_Driver": len(a_hits),
        "co_regulates_Homing_AND_Diff": (len(h_str) > 0 and len(c_hits) > 0),
        "TF_act_WM": tf_acts.loc["WM_vs_HDBM", tf],
        "TF_act_OAML": tf_acts.loc["OAML_vs_NormOcular", tf],
        "TF_act_DiD": tf_acts.loc["DiD_WM_minus_OAML", tf],
    })
coup_df = pd.DataFrame(coupling_rows).sort_values(["n_Homing_Strict", "n_Diff_UPR"], ascending=False)
print(coup_df[["TF", "n_targets", "n_Homing_Strict", "n_Diff_UPR", "n_Core_Driver", "p_enrich_Homing", "p_enrich_Diff", "Homing_Strict_targets"]].to_string(index=False))
coup_df.to_csv(os.path.join(RES_W3, "WP4_CollecTRI_MasterTF_Homing_Diff_Coupling.csv"), index=False)

# How many strict homing receptors are directly regulated by at least one of these core B-cell differentiation / NF-kB TFs?
all_strict_in_net = homing_strict & set(collectri["target"])
core_diff_driver_tfs = set(["NFKB1", "RELA", "REL", "RELB", "PRDM1", "IRF4", "XBP1", "PAX5", "SPI1", "TCF3", "POU2F2", "BCL6", "FOXO1", "KLF2", "RBPJ", "STAT1", "STAT3", "MYC"])
regulated_strict = set(collectri[(collectri["source"].isin(core_diff_driver_tfs)) & (collectri["target"].isin(all_strict_in_net))]["target"])
print(f"\nStrict Homing Receptors in CollecTRI: {len(all_strict_in_net)}")
print(f"Directly regulated by Core Differentiation/NF-kB Master TFs: {len(regulated_strict)}/{len(all_strict_in_net)} ({100*len(regulated_strict)/max(1,len(all_strict_in_net)):.1f}%)")
print("  Regulated strict homing receptors:", sorted(regulated_strict))

# Plot Figure: CollecTRI Master TF Activity + Coupling Matrix
fig, axes = plt.subplots(1, 2, figsize=(15, 7), dpi=220)
ax = axes[0]
show_c = ["WM_vs_HDBM", "WM_C1_vs_HDBM", "WM_C2_vs_HDBM", "OAML_vs_NormOcular", "ConjMALT_vs_NormConj", "OrbMALT_vs_IgG4ROD", "DiD_WM_minus_OAML"]
sns.heatmap(tf_acts.loc[show_c, key_tfs].T, cmap="RdBu_r", center=0, annot=True, fmt=".1f", ax=ax, cbar_kws={"label": "TF Regulon Activity (CollecTRI ULM)"})
ax.set_title("A. Master Transcription Factor Regulon Activity (WM vs MALT)")
ax.tick_params(axis="x", rotation=28, labelsize=8)
ax.tick_params(axis="y", labelsize=8)

ax = axes[1]
top_c = coup_df.head(18).copy()
y_pos = np.arange(len(top_c))
ax.barh(y_pos - 0.18, top_c["n_Homing_Ext"], height=0.35, color="#2980b9", label="Module B (Homing/Adhesion Targets)")
ax.barh(y_pos + 0.18, top_c["n_Diff_UPR"], height=0.35, color="#8e44ad", label="Module C (Diff/UPR Targets)")
ax.set_yticks(y_pos)
ax.set_yticklabels(top_c["TF"], fontsize=8.5)
ax.invert_yaxis()
ax.set_xlabel("Number of Curated Direct Target Genes in CollecTRI")
ax.set_title(f"B. Master TFs Co-Regulating BOTH Homing & Differentiation\n({len(regulated_strict)}/{len(all_strict_in_net)} = {100*len(regulated_strict)/max(1,len(all_strict_in_net)):.0f}% Strict Homing Receptors Directly Controlled)")
ax.legend(fontsize=8, loc="lower right")

plt.tight_layout()
fp = os.path.join(FIGS, "Fig4b_WP4_CollecTRI_MasterTF_Homing_Coupling.png")
plt.savefig(fp, dpi=220)
plt.close()
print(f"Saved figure -> {fp}")
