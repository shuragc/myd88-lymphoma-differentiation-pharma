"""
WP7 Part 1 (14a): Real Experimental Hematologic Pharmacogenomics Ground Truth
  1. Primary Human Blood Cancer Ex Vivo Drug Screen (BloodCancerMultiOmics2017, Dietrich JCI 2018, n=249 x 64 drugs):
     - Primary LPL/WM (n=4; 3 MYD88+) vs Primary MZL (n=6) vs MCL (n=10) vs CLL (n=200)
     - DNA-confirmed primary MYD88+ (n=8) vs MYD88 WT (TP53-WT controlled)
     - Primary patient ex vivo drug-treated expression (exprTreat, n=72: Ibrutinib, Idelalisib, Selumetinib, Everolimus)
  2. Real Sanger GDSC1 + GDSC2 (Release 8.5) IC50/AUC + Project Score2 CRISPR Gene Essentiality:
     - Plasma Cell Myeloma (PC/UPR extreme) vs B-Cell NHL + spotlight on OCI-Ly3 (MYD88 L265P + PRDM1-KO) & SLVL (NOTCH2-MUT SMZL)
     - CRISPR essentiality of MYD88/BTK/IRF4/XBP1/PRDM1/BCL2/PIK3CD/MYC vs Homing Receptors (CXCR4/ITGA4/S1PR1/CCR6/SELL)
  3. Real Experimental MYD88-Mutant Lymphoma Drug-Perturbation & Acquired-Resistance Cohorts (5 GEO series):
     - GSE63029  (IRAK4 inhibitor ND-2158 across TMD8, OCI-Ly10, HBL1, OCI-Ly3)
     - GSE312595 (Karpas-1718 MYD88+ SMZL + REC1 BTKi/BCL2i perturbations)
     - GSE173984 (Karpas-1718 MYD88+ SMZL & VL51 SMZL Idelalisib resistance)
     - GSE93156  (TMD8 MYD88+CD79B+ Idelalisib resistance)
     - GSE138126 & GSE93985 (HBL-1, OCI-Ly10, TMD8 Ibrutinib resistance)
"""
from pathlib import Path
import gzip
import json
import os
import warnings
import zipfile
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests
import rdata

warnings.filterwarnings("ignore")

PROJ = str(Path(__file__).resolve().parent.parent)
DDIR = os.path.join(PROJ, "data", "wp7_pharma")
OUT  = os.path.join(PROJ, "results", "wp7_pharma")
os.makedirs(OUT, exist_ok=True)

# Load 5-module dictionary
with open(os.path.join(PROJ, "data", "metadata", "five_module_genes.json")) as f:
    FM = json.load(f)
SUBMODS = {}
for mod_k, mod_v in FM.items():
    if isinstance(mod_v, dict):
        for sk, sv in mod_v.items():
            if isinstance(sv, list):
                SUBMODS[sk] = [g.upper() for g in sv]

def hedges_g(x, y):
    x = np.asarray(x, dtype=float); x = x[np.isfinite(x)]
    y = np.asarray(y, dtype=float); y = y[np.isfinite(y)]
    if len(x) < 2 or len(y) < 2:
        return np.nan
    nx, ny = len(x), len(y)
    sp = np.sqrt(((nx - 1)*np.var(x, ddof=1) + (ny - 1)*np.var(y, ddof=1)) / (nx + ny - 2))
    if sp == 0:
        return 0.0
    J = 1 - 3 / (4*(nx + ny - 2) - 1)
    return float(J * (np.mean(x) - np.mean(y)) / sp)

def score_submods_z(expr_genes_by_samples):
    """Row-wise z-score then mean per submodule -> samples x submodules."""
    df = expr_genes_by_samples.copy()
    df.index = df.index.astype(str).str.upper()
    df = df.groupby(df.index).mean()
    mu = df.mean(axis=1)
    sd = df.std(axis=1).replace(0, np.nan)
    z = df.sub(mu, axis=0).div(sd, axis=0)
    out = {}
    for sm, genes in SUBMODS.items():
        g_in = [g for g in genes if g in z.index]
        if len(g_in) >= 2:
            out[sm] = z.loc[g_in].mean(axis=0)
    return pd.DataFrame(out)

# ==============================================================================
# PART 1: Primary Human Ex Vivo Drug Screen (BloodCancerMultiOmics2017)
# ==============================================================================
print("=== PART 1: Primary Human Ex Vivo Drug Screen (BloodCancerMultiOmics2017) ===", flush=True)
bdir = os.path.join(DDIR, "BloodCancerMultiOmics2017", "data")
drugs = rdata.read_rda(os.path.join(bdir, "drugs.RData"))["drugs"]
pm    = rdata.read_rda(os.path.join(bdir, "patmeta.RData"))["patmeta"]
mut_o = rdata.read_rda(os.path.join(bdir, "mutCOM.RData"))["mutCOM"]
mut_x = mut_o.assayData["binary"]
mut_df = pd.DataFrame(mut_x.values, index=mut_x.coords["dim_0"].values, columns=mut_x.coords["dim_1"].values)
drpar = rdata.read_rda(os.path.join(bdir, "drpar.RData"))["drpar"]
via_x = drpar.assayData["viaraw.1_5"]  # mean viability across 5 concentrations (lower = MORE sensitive!)
via_df = pd.DataFrame(via_x.values, index=via_x.coords["dim_0"].values, columns=via_x.coords["dim_1"].values)  # drugs x patients

# Merge patient meta + mutations
meta = pm.join(mut_df[[c for c in ["MYD88", "TP53", "NOTCH1", "SF3B1", "BRAF", "BIRC3"] if c in mut_df.columns]], how="left")
common_pts = [p for p in via_df.columns if p in meta.index]
via_df = via_df[common_pts]
meta   = meta.loc[common_pts]

# Compute drug sensitivity summary across entities (LPL, MZL, MCL, CLL_MYD88+, CLL_MYD88_WT, All_MYD88+ vs All_WT_TP53WT)
lpl_pts     = meta[meta["Diagnosis"] == "LPL"].index.tolist()
lpl_m88_pts = meta[(meta["Diagnosis"] == "LPL") & (meta["MYD88"] == 1.0)].index.tolist()
mzl_pts     = meta[meta["Diagnosis"] == "MZL"].index.tolist()
mcl_pts     = meta[meta["Diagnosis"] == "MCL"].index.tolist()
cll_m88_pts = meta[(meta["Diagnosis"] == "CLL") & (meta["MYD88"] == 1.0)].index.tolist()
cll_wt_pts  = meta[(meta["Diagnosis"] == "CLL") & (meta["MYD88"] == 0.0) & (meta["TP53"] == 0.0)].index.tolist()
all_m88_pts = meta[meta["MYD88"] == 1.0].index.tolist()
all_wt_pts  = meta[(meta["MYD88"] == 0.0) & (meta["TP53"] == 0.0)].index.tolist()

print(f"  Primary patients in ex vivo screen: LPL={len(lpl_pts)} (MYD88+={len(lpl_m88_pts)}), MZL={len(mzl_pts)}, MCL={len(mcl_pts)}, CLL_MYD88+={len(cll_m88_pts)}, CLL_WT_TP53WT={len(cll_wt_pts)}")

rows_exv = []
for did in via_df.index:
    if did not in drugs.index:
        continue
    dname = str(drugs.loc[did, "name"])
    dtarg = str(drugs.loc[did, "main_targets"])
    dcat  = str(drugs.loc[did, "target_category"])
    v = via_df.loc[did]
    v_lpl = v.loc[lpl_pts].dropna().values
    v_lpl88 = v.loc[lpl_m88_pts].dropna().values
    v_mzl = v.loc[mzl_pts].dropna().values
    v_mcl = v.loc[mcl_pts].dropna().values
    v_c88 = v.loc[cll_m88_pts].dropna().values
    v_cwt = v.loc[cll_wt_pts].dropna().values
    v_a88 = v.loc[all_m88_pts].dropna().values
    v_awt = v.loc[all_wt_pts].dropna().values
    if len(v_lpl) < 2 or len(v_mzl) < 2:
        continue
    # Note: LOWER viability = MORE sensitive! So sensitivity_shift = -(mean_A - mean_B) = mean_B - mean_A (>0 means A MORE sensitive)
    _, p_lpl_mzl = stats.mannwhitneyu(v_lpl, v_mzl)
    _, p_m88_wt  = stats.mannwhitneyu(v_a88, v_awt) if len(v_a88) >= 3 and len(v_awt) >= 3 else (np.nan, np.nan)
    rows_exv.append({
        "drug_id": did, "drug_name": dname, "target": dtarg, "category": dcat,
        "LPL_mean_viab": float(np.mean(v_lpl)), "LPL_MYD88p_viab": float(np.mean(v_lpl88)) if len(v_lpl88) else np.nan,
        "MZL_mean_viab": float(np.mean(v_mzl)), "MCL_mean_viab": float(np.mean(v_mcl)) if len(v_mcl) else np.nan,
        "CLL_MYD88p_viab": float(np.mean(v_c88)) if len(v_c88) else np.nan,
        "CLL_WT_viab": float(np.mean(v_cwt)) if len(v_cwt) else np.nan,
        "LPL_more_sens_vs_MZL_diff": float(np.mean(v_mzl) - np.mean(v_lpl)),
        "g_LPL_more_sens_vs_MZL": -hedges_g(v_lpl, v_mzl),
        "p_LPL_vs_MZL": float(p_lpl_mzl),
        "MYD88p_more_sens_vs_WT_diff": float(np.mean(v_awt) - np.mean(v_a88)) if len(v_a88) >= 3 else np.nan,
        "g_MYD88p_more_sens_vs_WT": -hedges_g(v_a88, v_awt) if len(v_a88) >= 3 else np.nan,
        "p_MYD88p_vs_WT": float(p_m88_wt),
    })
df_exv = pd.DataFrame(rows_exv).sort_values("LPL_more_sens_vs_MZL_diff", ascending=False)
df_exv.to_csv(os.path.join(OUT, "WP7_1A_PACE_PrimaryHuman_ExVivo_LPL_vs_MZL_and_MYD88.csv"), index=False)
print("  Saved PACE Primary Human Ex Vivo results:", df_exv.shape)
print("  Top drugs MORE sensitive in Primary LPL vs MZL:")
print(df_exv[["drug_name","target","LPL_mean_viab","MZL_mean_viab","LPL_more_sens_vs_MZL_diff","p_LPL_vs_MZL"]].head(10).to_string(index=False))
print("  Top drugs MORE sensitive in Primary MZL vs LPL:")
print(df_exv[["drug_name","target","LPL_mean_viab","MZL_mean_viab","LPL_more_sens_vs_MZL_diff","p_LPL_vs_MZL"]].tail(10).to_string(index=False))
print("  Top drugs MORE sensitive in Primary MYD88+ (n=8) vs MYD88-WT/TP53-WT:")
print(df_exv.sort_values("MYD88p_more_sens_vs_WT_diff", ascending=False)[["drug_name","target","LPL_MYD88p_viab","CLL_MYD88p_viab","CLL_WT_viab","MYD88p_more_sens_vs_WT_diff","p_MYD88p_vs_WT"]].head(12).to_string(index=False))

# Also analyze Primary Human Ex Vivo Drug-Treated Expression (exprTreat, n=72: D_002 Ibrutinib, D_003 Idelalisib, D_012 Selumetinib, D_063 Everolimus, D_049)
et = rdata.read_rda(os.path.join(bdir, "exprTreat.RData"))["exprTreat"]
et_x = et.assayData["exprs"]
et_pd = et.phenoData.data
et_fd = et.featureData.data
et_df = pd.DataFrame(et_x.values, index=et_fd["Symbol"].astype(str).values, columns=et_pd.index)
et_df = et_df[~et_df.index.isin(["nan", "NA", ""])]
et_mod = score_submods_z(et_df)
et_mod["PatientID"] = et_pd["PatientID"].astype(str).values
et_mod["DrugID"]    = et_pd["DrugID"].astype(str).replace({"<NA>": "DMSO", "nan": "DMSO"}).values
drug_map_et = {d: str(drugs.loc[d, "name"]) for d in drugs.index}
drug_map_et["DMSO"] = "Untreated"
et_mod["DrugName"] = et_mod["DrugID"].map(lambda x: drug_map_et.get(x, x))

rows_et = []
for drg in ["ibrutinib", "idelalisib", "selumetinib", "everolimus"]:
    sub_d = et_mod[et_mod["DrugName"] == drg].set_index("PatientID")
    sub_u = et_mod[et_mod["DrugName"] == "Untreated"].set_index("PatientID")
    shared_p = [p for p in sub_d.index if p in sub_u.index]
    if len(shared_p) < 3:
        continue
    for sm in SUBMODS.keys():
        if sm not in sub_d.columns:
            continue
        diff = (sub_d.loc[shared_p, sm] - sub_u.loc[shared_p, sm]).values
        t_st, p_val = stats.ttest_1samp(diff, 0.0)
        rows_et.append({"drug": drg, "n_patients": len(shared_p), "submodule": sm,
                        "mean_paired_shift": float(np.mean(diff)), "t_stat": float(t_st), "p_val": float(p_val)})
df_et = pd.DataFrame(rows_et)
df_et.to_csv(os.path.join(OUT, "WP7_1A_PACE_PrimaryHuman_ExVivo_DrugTreated_5ModuleShift.csv"), index=False)
print("  Saved PACE Ex Vivo Drug-Treated 5-Module Shift:", df_et.shape, flush=True)

# ==============================================================================
# PART 2: Real Sanger GDSC1/GDSC2 Hematologic IC50 + Project Score2 CRISPR
# ==============================================================================
print("\n=== PART 2: Real Sanger GDSC1/GDSC2 IC50 & Project Score2 CRISPR (Lymphoid Ground Truth) ===", flush=True)
ml = pd.read_csv(os.path.join(DDIR, "CMP_model_list_latest.csv.gz"), low_memory=False)
hem = ml[ml["tissue"].astype(str).str.contains("Haematopoietic|Lymphoid", case=False, na=False)].copy()
hem["group"] = "Other_Heme"
hem.loc[hem["cancer_type"] == "Plasma Cell Myeloma", "group"] = "PlasmaCell_Myeloma"
hem.loc[hem["cancer_type"] == "B-Cell Non-Hodgkin's Lymphoma", "group"] = "B_NHL"
hem.loc[hem["cancer_type"] == "Burkitt's Lymphoma", "group"] = "Burkitt"
hem.loc[hem["cancer_type"] == "B-Lymphoblastic Leukemia", "group"] = "B_ALL"
hem.loc[hem["model_name"].astype(str).str.upper() == "OCI-LY3", "group"] = "B_NHL"  # keep in B_NHL and spotlight separately

# Load GDSC1 + GDSC2 fitted dose response
gdsc2 = pd.read_excel(os.path.join(DDIR, "GDSC2_fitted_dose_response_27Oct23.xlsx"),
                      usecols=["SANGER_MODEL_ID", "CELL_LINE_NAME", "DRUG_NAME", "PUTATIVE_TARGET", "PATHWAY_NAME", "LN_IC50", "AUC"])
gdsc2["DATASET"] = "GDSC2"
gdsc1 = pd.read_excel(os.path.join(DDIR, "GDSC1_fitted_dose_response_27Oct23.xlsx"),
                      usecols=["SANGER_MODEL_ID", "CELL_LINE_NAME", "DRUG_NAME", "PUTATIVE_TARGET", "PATHWAY_NAME", "LN_IC50", "AUC"])
gdsc1["DATASET"] = "GDSC1"
gdsc = pd.concat([gdsc2, gdsc1], ignore_index=True)
gdsc_h = gdsc.merge(hem[["model_id", "model_name", "cancer_type", "cancer_type_detail", "group"]],
                    left_on="SANGER_MODEL_ID", right_on="model_id", how="inner")

# Deduplicate (prefer GDSC2 when drug tested in both)
gdsc_h = gdsc_h.sort_values("DATASET", ascending=False).drop_duplicates(subset=["SANGER_MODEL_ID", "DRUG_NAME"])
print(f"  GDSC1+2 Hematologic measurements: {len(gdsc_h)} across {gdsc_h['SANGER_MODEL_ID'].nunique()} lymphoid models ({gdsc_h['DRUG_NAME'].nunique()} drugs)")

# Compare Plasma Cell Myeloma (PC/UPR differentiation extreme) vs B-NHL across ALL clinically relevant hematology drugs!
KEY_DRUGS = [
    "Ibrutinib", "Venetoclax", "Navitoclax", "Bortezomib", "MG-132", "Idelalisib",
    "Alpelisib", "Taselisib", "Pictilisib", "Dactolisib", "Buparlisib", "AZD5363", "Afuresertib", "MK-2206",
    "Nutlin-3a (-)", "JQ1", "OTX015", "Lenalidomide", "Trametinib", "Selumetinib", "Ulixertinib",
    "Palbociclib", "Dinaciclib", "Vorinostat", "Entinostat", "Ruxolitinib", "Fludarabine",
    "Doxorubicin", "Cyclophosphamide", "Dasatinib", "Linsitinib", "AZD7762", "WEE1 Inhibitor", "MK-1775",
    "RO-3306", "Tozasertib", "Alisertib", "GSK269962A", "Bicalutamide", "Sabutoclax", "WEHI-539", "MIM1"
]
# Case-insensitive drug matching
gdsc_h["DRUG_UPPER"] = gdsc_h["DRUG_NAME"].astype(str).str.upper()
rows_gdsc = []
for drg in gdsc_h["DRUG_NAME"].unique():
    sub = gdsc_h[gdsc_h["DRUG_NAME"] == drg]
    pcm = sub[sub["group"] == "PlasmaCell_Myeloma"]["LN_IC50"].dropna()
    bnhl = sub[sub["group"] == "B_NHL"]["LN_IC50"].dropna()
    if len(pcm) < 5 or len(bnhl) < 8:
        continue
    # Z-score across all hematologic models for spotlight lines (OCI-Ly3 = MYD88 L265P+PRDM1-KO, SLVL = NOTCH2 SMZL)
    mu_h, sd_h = sub["LN_IC50"].mean(), sub["LN_IC50"].std()
    ly3 = sub[sub["model_name"].astype(str).str.upper() == "OCI-LY3"]["LN_IC50"].values
    slvl = sub[sub["model_name"].astype(str).str.upper() == "SLVL"]["LN_IC50"].values
    _, pv = stats.mannwhitneyu(pcm, bnhl)
    rows_gdsc.append({
        "drug_name": drg, "dataset": sub["DATASET"].iloc[0],
        "target": str(sub["PUTATIVE_TARGET"].iloc[0]), "pathway": str(sub["PATHWAY_NAME"].iloc[0]),
        "n_PCM": len(pcm), "n_BNHL": len(bnhl),
        "mean_LNIC50_PCM": float(pcm.mean()), "mean_LNIC50_BNHL": float(bnhl.mean()),
        # Positive g = PCM MORE sensitive (lower IC50) than B-NHL
        "g_PCM_more_sens_vs_BNHL": -hedges_g(pcm, bnhl),
        "p_PCM_vs_BNHL": float(pv),
        "OCI_Ly3_MYD88_PRDM1_zIC50": float((ly3[0] - mu_h)/sd_h) if len(ly3) and sd_h > 0 else np.nan,
        "SLVL_NOTCH2_SMZL_zIC50": float((slvl[0] - mu_h)/sd_h) if len(slvl) and sd_h > 0 else np.nan,
    })
df_gdsc = pd.DataFrame(rows_gdsc)
df_gdsc["FDR"] = multipletests(df_gdsc["p_PCM_vs_BNHL"], method="fdr_bh")[1]
df_gdsc = df_gdsc.sort_values("g_PCM_more_sens_vs_BNHL", ascending=False)
df_gdsc.to_csv(os.path.join(OUT, "WP7_1B_GDSC_RealIC50_PCM_vs_BNHL_and_OCILy3_SLVL.csv"), index=False)
print("  Saved GDSC real hematologic IC50 comparison:", df_gdsc.shape)
kw_show = "IBRUTINIB|VENETOCLAX|NAVITOCLAX|BORTEZOMIB|MG-132|IDELALISIB|ALPELISIB|TASELISIB|PICTILISIB|DACTOLISIB|NUTLIN|JQ1|LENALIDOMIDE|TRAMETINIB|SELUMETINIB|PALBOCICLIB|DINACICLIB|VORINOSTAT|RUXOLITINIB|FLUDARABINE|DOXORUBICIN|DASATINIB|MK-2206|AZD5363|WEE1|AZD7762"
sub_show = df_gdsc[df_gdsc["drug_name"].str.upper().str.contains(kw_show, na=False)]
print(sub_show[["drug_name","target","mean_LNIC50_PCM","mean_LNIC50_BNHL","g_PCM_more_sens_vs_BNHL","FDR","OCI_Ly3_MYD88_PRDM1_zIC50","SLVL_NOTCH2_SMZL_zIC50"]].to_string(index=False))

# Real Project Score2 CRISPR gene knockout fitness (fold change: MORE NEGATIVE = MORE ESSENTIAL!)
print("\n  Reading Sanger/Broad Project Score2 CRISPR gene fitness...", flush=True)
CRISPR_GENES = [
    # Core MYD88/NFkB/Survival (Mod A)
    "MYD88", "IRAK1", "IRAK4", "BTK", "CARD11", "MALT1", "BCL10", "RELA", "NFKB1", "BCL2", "MCL1", "BCL2L1", "PIM1",
    # Differentiation / UPR (Mod C)
    "IRF4", "PRDM1", "XBP1", "MZB1", "PAX5", "EBF1", "SPIB", "POU2AF1", "MEF2B", "BCL6",
    # BCR / PI3K / MAPK / Cell Cycle / p53 (Mod D)
    "SYK", "CD79A", "CD79B", "PIK3CD", "PIK3CA", "MTOR", "MYC", "CCND2", "CDK4", "CDK6", "MDM2", "TP53", "NOTCH2",
    # Homing Receptors (Mod B) — NEGATIVE CONTROL FOR CELL-INTRINSIC ESSENTIALITY!
    "CXCR4", "CXCR5", "CCR6", "CCR7", "SELL", "S1PR1", "ITGA4", "ITGB1", "ITGB7", "SDC1", "CD44", "GPR183"
]
with zipfile.ZipFile(os.path.join(DDIR, "CMP_Project_Score2_fitness_scores.zip")) as zf:
    fc_name = [n for n in zf.namelist() if "fold_change" in n][0]
    with zf.open(fc_name) as f:
        # Read header first to inspect structure
        hdr = [f.readline().decode("utf-8", errors="ignore").rstrip("\n").split("\t") for _ in range(5)]
    print("  CRISPR header preview rows:")
    for i, h in enumerate(hdr):
        print(f"    row {i} (len={len(h)}): {h[:8]}")
    # Parse Project Score2 multi-header format cleanly:
    # row 0 = model_name, row 1 = model_id (SIDM...), row 2 = source, row 3 = qc_pass, row 4 = gene_id/symbol/ensembl
    with zf.open(fc_name) as f:
        cr_raw = pd.read_csv(f, sep="\t", header=None, low_memory=False)
    print("  CRISPR raw shape:", cr_raw.shape)
    model_ids_row = cr_raw.iloc[1].astype(str).values
    source_row    = cr_raw.iloc[2].astype(str).values
    qc_row        = cr_raw.iloc[3].astype(str).values
    genes_col     = cr_raw.iloc[5:, 1].astype(str).str.upper().values
    mask_g        = np.isin(genes_col, CRISPR_GENES)
    cr_body       = cr_raw.iloc[5:].loc[mask_g].copy()
    cr_body.index = cr_body.iloc[:, 1].astype(str).str.upper()
    # Keep qc_pass == TRUE columns with SIDM model_id; average duplicates across Broad & Sanger
    keep_idx = [j for j in range(3, cr_raw.shape[1]) if model_ids_row[j].startswith("SIDM") and qc_row[j].upper() == "TRUE"]
    cr_num = cr_body.iloc[:, keep_idx].apply(pd.to_numeric, errors="coerce")
    cr_num.columns = [model_ids_row[j] for j in keep_idx]
    cr_mat = cr_num.groupby(level=0).mean().T.groupby(level=0).mean().T
    print("  Parsed CRISPR matrix shape (genes x unique SIDM models):", cr_mat.shape)

if not cr_mat.empty:
    pcm_ids  = [m for m in hem[hem["group"] == "PlasmaCell_Myeloma"]["model_id"] if m in cr_mat.columns]
    bnhl_ids = [m for m in hem[hem["group"] == "B_NHL"]["model_id"] if m in cr_mat.columns]
    burk_ids = [m for m in hem[hem["group"] == "Burkitt"]["model_id"] if m in cr_mat.columns]
    all_h_ids = [m for m in hem["model_id"] if m in cr_mat.columns]
    print(f"  CRISPR matched lymphoid models: PCM={len(pcm_ids)}, B_NHL={len(bnhl_ids)}, Burkitt={len(burk_ids)}, Total_Heme={len(all_h_ids)}")
    # Check OCI-Ly3 (SIDM01778) and SLVL (SIDM00374)
    print(f"  OCI-Ly3 in CRISPR: {'SIDM01778' in cr_mat.columns} | SLVL in CRISPR: {'SIDM00374' in cr_mat.columns}")
    rows_cr = []
    for g in CRISPR_GENES:
        if g not in cr_mat.index:
            continue
        row = cr_mat.loc[g]
        if isinstance(row, pd.DataFrame):
            row = row.iloc[0]
        v_pcm  = row[pcm_ids].dropna().values
        v_bnhl = row[bnhl_ids].dropna().values
        v_all  = row[all_h_ids].dropna().values
        _, pv = stats.mannwhitneyu(v_pcm, v_bnhl) if len(v_pcm) >= 3 and len(v_bnhl) >= 3 else (np.nan, np.nan)
        mod_cat = "ModB_Homing" if g in ["CXCR4","CXCR5","CCR6","CCR7","SELL","S1PR1","ITGA4","ITGB1","ITGB7","SDC1","CD44","GPR183"] else (
                  "ModC_Diff_UPR" if g in ["IRF4","PRDM1","XBP1","MZB1","PAX5","EBF1","SPIB","POU2AF1","MEF2B","BCL6"] else (
                  "ModA_MYD88_NFkB_Surv" if g in ["MYD88","IRAK1","IRAK4","BTK","CARD11","MALT1","BCL10","RELA","NFKB1","BCL2","MCL1","BCL2L1","PIM1"] else "ModD_BCR_PI3K_MYC_p53"))
        rows_cr.append({
            "gene": g, "module_group": mod_cat,
            "n_PCM": len(v_pcm), "n_BNHL": len(v_bnhl),
            "CRISPR_FC_PCM": float(np.mean(v_pcm)) if len(v_pcm) else np.nan,
            "CRISPR_FC_BNHL": float(np.mean(v_bnhl)) if len(v_bnhl) else np.nan,
            "CRISPR_FC_AllHeme": float(np.mean(v_all)) if len(v_all) else np.nan,
            "g_PCM_more_dep_vs_BNHL": -hedges_g(v_pcm, v_bnhl),
            "p_PCM_vs_BNHL": float(pv),
            "OCI_Ly3_FC": float(row["SIDM01778"]) if "SIDM01778" in row.index else np.nan,
            "SLVL_FC": float(row["SIDM00374"]) if "SIDM00374" in row.index else np.nan,
        })
    df_cr = pd.DataFrame(rows_cr).sort_values("CRISPR_FC_PCM")
    df_cr.to_csv(os.path.join(OUT, "WP7_1B_ProjectScore2_CRISPR_Essentiality_Lymphoid.csv"), index=False)
    print("  Saved Project Score2 CRISPR Essentiality:")
    print(df_cr[["gene","module_group","CRISPR_FC_PCM","CRISPR_FC_BNHL","OCI_Ly3_FC","SLVL_FC","p_PCM_vs_BNHL"]].to_string(index=False))

# ==============================================================================
# PART 3: 5 Real MYD88+ Lymphoma Drug-Perturbation & Acquired-Resistance GEO Cohorts
# ==============================================================================
print("\n=== PART 3: Real MYD88+ SMZL & ABC-DLBCL Drug-Perturbation / Resistance GEO Cohorts ===", flush=True)

# Helper to load ENSG -> HGNC map from our cached metadata
ensg_map = {}
map_p = os.path.join(PROJ, "data", "metadata", "gse98588_ensg2symbol.tsv")
if os.path.exists(map_p):
    mdf = pd.read_csv(map_p, sep="\t")
    ensg_map = dict(zip(mdf.iloc[:, 0].astype(str), mdf.iloc[:, 1].astype(str).str.upper()))
# Also check if we have a broader gene map in Zenodo or GSE232994
g232_p = os.path.join(PROJ, "data", "bulk_rnaseq", "GSE232994_counts.tsv.gz")

def parse_geo_series_matrix_expr(path):
    """Read GEO series_matrix expression table + sample titles."""
    titles, gsms = [], []
    rows = []
    in_tbl = False
    header = None
    with gzip.open(path, "rt", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if line.startswith("!Sample_title"):
                titles = [x.strip('"') for x in line.rstrip("\n").split("\t")[1:]]
            elif line.startswith("!Sample_geo_accession"):
                gsms = [x.strip('"') for x in line.rstrip("\n").split("\t")[1:]]
            elif line.startswith("!series_matrix_table_begin"):
                in_tbl = True
                header = [x.strip('"') for x in f.readline().rstrip("\n").split("\t")]
            elif line.startswith("!series_matrix_table_end"):
                break
            elif in_tbl:
                parts = line.rstrip("\n").split("\t")
                if len(parts) == len(header):
                    rows.append(parts)
    df = pd.DataFrame(rows, columns=header).set_index(header[0])
    df = df.apply(pd.to_numeric, errors="coerce")
    return df, pd.DataFrame({"gsm": gsms, "title": titles}).set_index("gsm")

geo_res_rows = []

# 3A. GSE93156: TMD8 (MYD88 L265P + CD79B) Idelalisib-Resistant (n=8) vs DMSO (n=3)
print("  3A. GSE93156 (TMD8 MYD88+CD79B+ Idelalisib-Resistant vs DMSO)...", flush=True)
tmd_id = pd.read_csv(os.path.join(DDIR, "GSE93156_TMD8_Idela_RNASeq_log2CPM.txt.gz"), sep="\t", index_col=0)
tmd_id.index = tmd_id.index.astype(str).str.replace('"', '').str.upper()
tmd_mod = score_submods_z(tmd_id)
res_cols = [c for c in tmd_id.columns if "1uM_ID" in c or "ID_clone" in c]
dmso_cols = [c for c in tmd_id.columns if "DMSO" in c]
for sm in tmd_mod.columns:
    x = tmd_mod.loc[res_cols, sm].values
    y = tmd_mod.loc[dmso_cols, sm].values
    _, pv = stats.ttest_ind(x, y, equal_var=False)
    geo_res_rows.append({"cohort": "GSE93156_TMD8_IdelaRes_vs_DMSO", "model": "TMD8 (MYD88+CD79B+ MCD)", "drug": "Idelalisib_Resistant",
                         "submodule": sm, "diff": float(np.mean(x) - np.mean(y)), "hedges_g": hedges_g(x, y), "p_val": float(pv)})

# 3B. GSE173984: Karpas-1718 (MYD88 L265P+ SMZL!) Idelalisib-Resistant (n=2) vs Parental (n=2)
print("  3B. GSE173984 (Karpas-1718 MYD88+ SMZL Idelalisib-Resistant vs Parental)...", flush=True)
k17 = pd.read_csv(os.path.join(DDIR, "GSE173984_K1718_Normalized_lcpm.txt.gz"), sep="\t", index_col=0)
k17.index = [ensg_map.get(str(i).split(".")[0], str(i).split(".")[0]) for i in k17.index]
# Map any remaining missing ENSG via mygene batch if needed — check overlap with SUBMODS first
k17_mod = score_submods_z(k17)
k_res = [c for c in k17.columns if "IDE-R" in c]
k_par = [c for c in k17.columns if "-P-" in c]
for sm in k17_mod.columns:
    x = k17_mod.loc[k_res, sm].values
    y = k17_mod.loc[k_par, sm].values
    geo_res_rows.append({"cohort": "GSE173984_K1718_SMZL_IdelaRes_vs_Par", "model": "Karpas-1718 (MYD88+ SMZL)", "drug": "Idelalisib_Resistant",
                         "submodule": sm, "diff": float(np.mean(x) - np.mean(y)), "hedges_g": hedges_g(x, y), "p_val": np.nan})

# 3C. GSE312595: Karpas-1718 (MYD88+ SMZL) + REC1 Dual BTK + BCL2 targeting
print("  3C. GSE312595 (Karpas-1718 MYD88+ SMZL BTKi / BCL2i perturbation)...", flush=True)
# Check exact sample descriptions from series_matrix
g312_desc = {}
with gzip.open(os.path.join(DDIR, "GSE312595_series_matrix.txt.gz"), "rt", encoding="utf-8", errors="ignore") as f:
    ts, chars = [], []
    for line in f:
        if line.startswith("!Sample_title"):
            ts = [x.strip('"') for x in line.rstrip("\n").split("\t")[1:]]
        elif line.startswith("!Sample_characteristics_ch1"):
            chars.append([x.strip('"') for x in line.rstrip("\n").split("\t")[1:]])
        elif line.startswith("!Sample_description"):
            chars.append([x.strip('"') for x in line.rstrip("\n").split("\t")[1:]])
print("    GSE312595 sample characteristics:")
for i, t in enumerate(ts[:12]):
    cs = " | ".join(c[i] for c in chars if i < len(c))
    print(f"      {t:8s} -> {cs}")

cnt312 = pd.read_csv(os.path.join(DDIR, "GSE312595_rsem.merged.gene_counts.tsv.gz"), sep="\t")
cnt312["sym"] = [ensg_map.get(str(g).split(".")[0], str(g).split(".")[0]) for g in cnt312["gene_id"]]
sample_cols_312 = [c for c in cnt312.columns if c not in ("gene_id", "transcript_id(s)", "sym")]
mat312 = cnt312.groupby("sym")[sample_cols_312].sum()
# log2(CPM + 1)
cpm312 = np.log2(mat312.div(mat312.sum(axis=0), axis=1) * 1e6 + 1.0)
# Score K1718 separately (KB2=BCL2i/BGB, KP=Parental/DMSO, KTK=BTKi)
k_cols = [c for c in sample_cols_312 if c.startswith("K")]
mod312_k = score_submods_z(cpm312[k_cols])
kp_cols  = [c for c in k_cols if c.startswith("KP")]
kb_cols  = [c for c in k_cols if c.startswith("KB")]
ktk_cols = [c for c in k_cols if c.startswith("KTK")]
for grp_name, g_cols in [("KB_BCL2_arm", kb_cols), ("KTK_BTK_arm", ktk_cols)]:
    for sm in mod312_k.columns:
        x = mod312_k.loc[g_cols, sm].values
        y = mod312_k.loc[kp_cols, sm].values
        _, pv = stats.ttest_ind(x, y, equal_var=False)
        geo_res_rows.append({"cohort": f"GSE312595_K1718_{grp_name}_vs_KP", "model": "Karpas-1718 (MYD88+ SMZL)", "drug": grp_name,
                             "submodule": sm, "diff": float(np.mean(x) - np.mean(y)), "hedges_g": hedges_g(x, y), "p_val": float(pv)})

# 3D. Download platform annotation for GSE138126 (GPL13497) & GSE63029 (GPL4133) if needed via quick NCBI soft/annot or mygene — let's check what IDs are in GSE138126 & GSE63029 & GSE93985!
for gse in ["GSE138126", "GSE93985", "GSE63029"]:
    ex, md = parse_geo_series_matrix_expr(os.path.join(DDIR, f"{gse}_series_matrix.txt.gz"))
    print(f"    {gse}: expr shape={ex.shape}, first 5 probe IDs={list(ex.index[:5])}")

df_geo = pd.DataFrame(geo_res_rows)
df_geo.to_csv(os.path.join(OUT, "WP7_1C_GEO_MYD88_SMZL_MCD_DrugPerturb_Submodules.csv"), index=False)
print("\n  Saved GEO MYD88+ SMZL/MCD Drug Perturbation/Resistance summary:", df_geo.shape)
for coh, sub in df_geo.groupby("cohort"):
    top = sub.reindex(sub["diff"].abs().sort_values(ascending=False).index).head(6)
    print(f"\n  [{coh}] top 6 shifted submodules:")
    print(top[["submodule", "diff", "hedges_g", "p_val"]].to_string(index=False))

print("\nWP7 PART 1 (REAL EXPERIMENTAL GROUND TRUTH) COMPLETE!", flush=True)
