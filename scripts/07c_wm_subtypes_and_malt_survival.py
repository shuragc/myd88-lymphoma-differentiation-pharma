"""
Stratify WM (GSE232994, n=14 WM + 9 IgM-MGUS + 5 HD) along the Gagler/Roos-Weil MBC-like vs PC-like axis,
and test whether MALT (MYD88-High Fusion-Neg & Overall) is transcriptionally closer to MBC-like WM than PC-like WM!
Also evaluate clinical PFS association of the 5 modules in the Zenodo 19388891 MALT cohort (n=80+ with PFS).
"""
from pathlib import Path
import os
import json
import warnings
import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial.distance import cosine
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings("ignore")

PROJ = str(Path(__file__).resolve().parent.parent)
RAW = os.path.join(PROJ, "data", "raw")
META = os.path.join(PROJ, "data", "metadata")
RES_W3 = os.path.join(PROJ, "results", "wp3_homing")
FIGS = os.path.join(PROJ, "figures")

with open(os.path.join(META, "five_module_genes.json"), "r", encoding="utf-8") as f:
    mod_json = json.load(f)["modules"]
submodules = {sk: sorted(set(sg)) for mv in mod_json.values() for sk, sg in mv["submodules"].items()}

# 1. Load GSE232994 (WM / MGUS / HD)
g232_raw = pd.read_csv(os.path.join(RAW, "GSE232994_Processed-Counts.txt.gz"), sep="\t", index_col=0)
g232_raw.index = [idx.split("@")[2] if "@" in str(idx) and len(str(idx).split("@")) >= 3 else str(idx) for idx in g232_raw.index]
g232_raw = g232_raw.groupby(g232_raw.index).sum()
g232_log = np.log2(g232_raw.div(g232_raw.sum(axis=0), axis=1) * 1e6 + 1.0)

geo_meta = pd.read_csv(os.path.join(META, "geo_samples_parsed.tsv"), sep="\t")
g232_meta = geo_meta[geo_meta["gse"] == "GSE232994"].copy()
g232_meta["sample_id"] = g232_meta["title"].str.replace("RNA-Seq ", "", regex=False).str.strip()
def parse_char(s, key):
    for p in str(s).split("|"):
        if p.strip().lower().startswith(key.lower() + ":"):
            return p.split(":", 1)[1].strip()
    return "NA"
g232_meta["group"] = g232_meta["characteristics"].apply(lambda x: parse_char(x, "genotype"))
g232_meta["cluster"] = g232_meta["characteristics"].apply(lambda x: parse_char(x, "treatment"))
g232_meta = g232_meta.set_index("sample_id").loc[g232_log.columns]

# Score MBC-like vs PC-like axis inside WM + IgM-MGUS
mbc_genes = [g for g in ["MS4A1", "CD19", "CD79A", "PAX5", "SPIB", "SPI1", "TCF3", "POU2F2", "BANK1", "CD22", "CD37", "CXCR4", "PIK3CD", "ARID1A"] if g in g232_log.index]
pc_genes = [g for g in ["PRDM1", "IRF4", "XBP1", "MZB1", "JCHAIN", "CD38", "CD9", "DUSP22", "SDC1", "HSPA5", "SSR4", "FKBP11", "DERL3", "TNFRSF17", "SLAMF7"] if g in g232_log.index]

wm_ids = g232_meta.index[g232_meta["group"] == "WM"]
hd_ids = g232_meta.index[~g232_meta["group"].isin(["WM", "MGUS"])]

X_wm_z = g232_log[wm_ids].sub(g232_log[wm_ids].mean(axis=1), axis=0).div(g232_log[wm_ids].std(axis=1, ddof=1).clip(lower=1e-6), axis=0)
mbc_sc = X_wm_z.loc[mbc_genes].mean(axis=0)
pc_sc = X_wm_z.loc[pc_genes].mean(axis=0)
pc_minus_mbc = pc_sc - mbc_sc
wm_subtype = pd.Series(np.where(pc_minus_mbc >= pc_minus_mbc.median(), "WM_PC_like", "WM_MBC_like"), index=wm_ids)
print("=== GSE232994 WM Stratification along MBC-like vs PC-like Axis ===")
df_wmsub = pd.DataFrame({
    "Mayo_Cluster": g232_meta.loc[wm_ids, "cluster"],
    "MBC_score": mbc_sc, "PC_score": pc_sc, "PC_minus_MBC": pc_minus_mbc, "WM_subtype": wm_subtype
}).sort_values("PC_minus_MBC")
print(df_wmsub.round(3).to_string())
df_wmsub.to_csv(os.path.join(RES_W3, "GSE232994_WM_MBC_vs_PC_like_stratification.csv"))

# Compare DiD Tumor-vs-Normal vectors of WM_MBC_like vs WM_PC_like against OAML (GSE171059) & ConjMALT (GSE218618) & OrbMALT (GSE276421)!
z_mat = pd.read_csv(os.path.join(RAW, "zenodo_malt_bulk", "bulk_rnaseq", "bulk_expression_matrix.txt"), sep=r"\s+")
z_meta = pd.read_csv(os.path.join(RAW, "zenodo_malt_bulk", "bulk_rnaseq", "bulk_clinical_metadata.txt"), sep="\t").set_index("Bulk_RNA-seq_ID")
z_log = np.log2(z_mat.clip(lower=0.0) + 1.0)
common_z = [c for c in z_meta.index if c in z_log.columns]
z_log, z_meta = z_log[common_z], z_meta.loc[common_z]

common_g = sorted(set(g232_log.index) & set(z_log.index))
all_5mod_g = sorted(set(g for gl in submodules.values() for g in gl if g in common_g))
non_homing_g = sorted(set(g for k, gl in submodules.items() if not k.startswith("B") for g in gl if g in common_g))

mbc_ids = wm_subtype.index[wm_subtype == "WM_MBC_like"]
pcl_ids = wm_subtype.index[wm_subtype == "WM_PC_like"]
shi_oaml = z_meta.index[(z_meta["Dataset"] == "GSE171059") & (z_meta["Group"] == "Tumor")]
shi_norm = z_meta.index[(z_meta["Dataset"] == "GSE199517") & (z_meta["Group"] == "Normal")]
wolf_conj = z_meta.index[(z_meta["Dataset"] == "GSE218618") & (z_meta["Group"] == "Tumor")]
wolf_norm = z_meta.index[(z_meta["Dataset"] == "GSE218618") & (z_meta["Group"] == "Normal")]

lfc_mbc = g232_log.loc[common_g, mbc_ids].mean(axis=1) - g232_log.loc[common_g, hd_ids].mean(axis=1)
lfc_pcl = g232_log.loc[common_g, pcl_ids].mean(axis=1) - g232_log.loc[common_g, hd_ids].mean(axis=1)
lfc_oaml = z_log.loc[common_g, shi_oaml].mean(axis=1) - z_log.loc[common_g, shi_norm].mean(axis=1)
lfc_conj = z_log.loc[common_g, wolf_conj].mean(axis=1) - z_log.loc[common_g, wolf_norm].mean(axis=1)

print("\n=== Hypothesis Check: Is MALT/MZL Transcriptionally Closer to MBC-like WM than PC-like WM? ===")
for space_name, gset in [("All_5Modules (n=320)", all_5mod_g), ("NonHoming_Drivers+Diff (n=230)", non_homing_g), ("All_Shared_Genes", common_g)]:
    r_mbc_o, p_mbc_o = stats.spearmanr(lfc_mbc.loc[gset], lfc_oaml.loc[gset])
    r_pcl_o, p_pcl_o = stats.spearmanr(lfc_pcl.loc[gset], lfc_oaml.loc[gset])
    r_mbc_c, _ = stats.spearmanr(lfc_mbc.loc[gset], lfc_conj.loc[gset])
    r_pcl_c, _ = stats.spearmanr(lfc_pcl.loc[gset], lfc_conj.loc[gset])
    print(f"  {space_name:32s} | vs OAML: MBC-like rho={r_mbc_o:+.3f} vs PC-like rho={r_pcl_o:+.3f} (Delta={r_mbc_o-r_pcl_o:+.3f}) | vs ConjMALT: MBC={r_mbc_c:+.3f} vs PC={r_pcl_c:+.3f}")

# 2. Clinical PFS Association of the 5 Modules in Zenodo MALT Cohort (n=80+ with PFS)
pfs_df = z_meta[(z_meta["Group"] == "Tumor") & z_meta["PFS_time"].notna() & z_meta["Progression_status"].notna()].copy()
pfs_df["PFS_time"] = pd.to_numeric(pfs_df["PFS_time"], errors="coerce")
pfs_df["Progression_status"] = pd.to_numeric(pfs_df["Progression_status"], errors="coerce")
pfs_df = pfs_df.dropna(subset=["PFS_time", "Progression_status"])
print(f"\n=== Clinical PFS Association in MALT (n={len(pfs_df)}, events={int(pfs_df['Progression_status'].sum())}) ===")
X_pfs = z_log[pfs_df.index]
X_pfs_z = X_pfs.sub(X_pfs.mean(axis=1), axis=0).div(X_pfs.std(axis=1, ddof=1).clip(lower=1e-6), axis=0)
pfs_rows = []
for sk, sg in submodules.items():
    gs = [g for g in sg if g in X_pfs_z.index]
    sc_v = X_pfs_z.loc[gs].mean(axis=0)
    ev1 = sc_v[pfs_df["Progression_status"] == 1]
    ev0 = sc_v[pfs_df["Progression_status"] == 0]
    u_stat, p_u = stats.mannwhitneyu(ev1, ev0)
    r_t, p_t = stats.spearmanr(sc_v, pfs_df["PFS_time"])
    pfs_rows.append({"submodule": sk, "mean_Prog": ev1.mean(), "mean_NoProg": ev0.mean(), "diff_Prog_vs_NoProg": ev1.mean() - ev0.mean(), "p_MWU": p_u, "rho_PFS_time": r_t})
pfs_res = pd.DataFrame(pfs_rows).sort_values("p_MWU")
print(pfs_res.round(3).to_string(index=False))
pfs_res.to_csv(os.path.join(RES_W3, "Zenodo_MALT_5Module_PFS_association.csv"), index=False)
