"""
Build HemaSphere Supplementary Information Package:
1. manuscript_hemasphere/Supplementary_Tables_S1_to_S10.xlsx (full machine-readable multi-sheet workbook)
2. manuscript_hemasphere/Supplementary_Information_HemaSphere.md
3. manuscript_hemasphere/Supplementary_Information_HemaSphere.docx (publication-formatted Word bundle)
"""
import json
import os
import re
import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml import parse_xml
from docx.oxml.ns import nsdecls

PROJ = r"c:\Users\guoch\OneDrive\01-研究\2026-30 WM vs MZL MYD88"
MDIR = os.path.join(PROJ, "manuscript_hemasphere")
RES = os.path.join(PROJ, "results")

# ---------------------------------------------------------------------------
# 1. Load all curated datasets for Tables S1-S10
# ---------------------------------------------------------------------------
with open(os.path.join(PROJ, "data", "metadata", "five_module_genes.json"), "r", encoding="utf-8") as f:
    gene_dict = json.load(f)

s1_rows = []
for mod_key, mod_obj in gene_dict["modules"].items():
    for sub_key, genes in mod_obj["submodules"].items():
        s1_rows.append({
            "Module": mod_key,
            "Module_Label": mod_obj["label"],
            "Submodule": sub_key,
            "N_Genes": len(genes),
            "Genes": ", ".join(genes),
        })
    if "strict_receptors_only" in mod_obj:
        strict_g = mod_obj["strict_receptors_only"]
        s1_rows.append({
            "Module": mod_key,
            "Module_Label": mod_obj["label"],
            "Submodule": "B_Strict_Receptors_Only (Ablation Core)",
            "N_Genes": len(strict_g),
            "Genes": ", ".join(strict_g),
        })
df_s1 = pd.DataFrame(s1_rows)

df_s2_gpl  = pd.read_csv(os.path.join(RES, "wp2_drivers", "GPL570_Submodule_TOST_WM19_vs_MYD88HiMZL.csv"))
df_s2_tri  = pd.read_csv(os.path.join(RES, "wp6_mcd_dlbcl", "Affy_Triad_TOST_C5MCD_vs_WM19_and_MZLHi.csv"))
df_s3_a1   = pd.read_csv(os.path.join(RES, "sensitivity_checks", "SensA1_Human_SMZL_PatientLevel_Paired_Pseudobulk.csv"))
df_s3_a2   = pd.read_csv(os.path.join(RES, "sensitivity_checks", "SensA2_Human_WM_vs_SMZL_PatientLevel_Pseudobulk.csv"))
df_s3_b    = pd.read_csv(os.path.join(RES, "sensitivity_checks", "SensB_Harmony_3prime_vs_5prime_Sensitivity.csv"))
df_s3_c    = pd.read_csv(os.path.join(RES, "sensitivity_checks", "SensC_Affy_QN_vs_RankZ_Normalization_Invariance.csv"))
df_s4_m4   = pd.read_csv(os.path.join(RES, "wp4_singlecell", "Mouse_Myd88L252P_4Replicate_Pseudobulk_Check.csv"))
df_s4_ko   = pd.read_csv(os.path.join(RES, "wp4_singlecell", "Mouse_Myd88L252P_Blimp1KO_Causal_Homing_Coupling.csv")).rename(columns={"Unnamed: 0": "Gene"})
df_s5_sc   = pd.read_csv(os.path.join(RES, "wp4_singlecell", "GSE235723_IntraClone_MYD88L265P_Diff_Homing_Coupling.csv"))
df_s5_pair = pd.read_csv(os.path.join(RES, "wp3_homing", "GSE171739_SamePatient_WM_Diff_Remodels_Homing.csv"))
df_s6_sig  = pd.read_csv(os.path.join(RES, "wp3_homing", "WP5_HomingIndependent_LASSO_Signature.csv")).rename(columns={"Unnamed: 0": "Gene", "0": "LASSO_Weight"})
df_s6_val  = pd.read_csv(os.path.join(RES, "wp3_homing", "WP5_External_Validation_Summary.csv"))
df_s6_proj = pd.read_csv(os.path.join(RES, "wp6_mcd_dlbcl", "WP5_WM_vs_MZL_Projection_Summary.csv"))
df_s7_pace = pd.read_csv(os.path.join(RES, "wp7_pharma", "WP7_1A_PACE_PrimaryHuman_ExVivo_LPL_vs_MZL_and_MYD88.csv"))
df_s7_tr   = pd.read_csv(os.path.join(RES, "wp7_pharma", "WP7_1A_PACE_PrimaryHuman_ExVivo_DrugTreated_5ModuleShift.csv"))
df_s8_cr   = pd.read_csv(os.path.join(RES, "wp7_pharma", "WP7_1B_ProjectScore2_CRISPR_Essentiality_Lymphoid.csv"))
df_s9_geo  = pd.read_csv(os.path.join(RES, "wp7_pharma", "WP7_1C_GEO_MYD88_SMZL_MCD_DrugPerturb_Submodules.csv"))
df_s10_cv  = pd.read_csv(os.path.join(RES, "wp7_pharma", "WP7_2A_LymphoidOnly_Ridge_CV_Benchmark.csv"))
df_s10_vp  = pd.read_csv(os.path.join(RES, "wp7_pharma", "WP7_2C_DrugSensitivity_Homing_vs_Diff_VarPart.csv"))
df_s10_mcd = pd.read_csv(os.path.join(RES, "wp7_pharma", "WP7_2D_Schmitz409_MCD_BN2_EZB_PRDM1_CD79B_DrugShift.csv"))
df_s10_sc  = pd.read_csv(os.path.join(RES, "wp7_pharma", "WP7_2E_HumanSingleCell_IntraCloneWM_and_PairedSMZL_DrugShift.csv"))
df_s10_m4  = pd.read_csv(os.path.join(RES, "wp7_pharma", "WP7_2F_Mouse_Myd88L252P_Causal_DrugShift_Summary.csv"))

# ---------------------------------------------------------------------------
# 2. Build Publication-Formatted Multi-Sheet Excel Workbook
# ---------------------------------------------------------------------------
sheets = [
    ("Table_S1_GeneOntology",   "Table S1. Curated 5-Module, 16-Submodule Gene Dictionary and Strict Homing Receptor List", df_s1),
    ("Table_S2a_GPL570_TOST",   "Table S2A. Same-Platform GPL570 TOST Equivalence and Effect Sizes (WM CD19+/CD138+ vs MYD88-High MZL)", df_s2_gpl),
    ("Table_S2b_Triad_TOST",    "Table S2B. Affymetrix Triad TOST Equivalence (C5/MCD-DLBCL vs WM CD19+ and MYD88-High MZL)", df_s2_tri),
    ("Table_S3a_Sens_SMZL_PB",  "Table S3A. Patient-Level Paired Pseudobulk Analysis of Human SMZL Spleen vs Peripheral Blood (GSE227833, n=3 pairs)", df_s3_a1),
    ("Table_S3b_Sens_WM_PB",    "Table S3B. Patient-Level Blom Rank-Z Pseudobulk Comparison (MYD88 L265P+ WM n=5 vs SMZL n=3)", df_s3_a2),
    ("Table_S3c_Sens_Harmony",  "Table S3C. Harmony 10x 3' vs 5' Cross-Chemistry Alignment Sensitivity Check", df_s3_b),
    ("Table_S3d_Sens_RankZ",    "Table S3D. Monotonic-Invariant Blom Rank-Z vs Quantile Normalization Cross-Array Sensitivity Check", df_s3_c),
    ("Table_S4a_Mouse_4Rep",    "Table S4A. Myd88 L252P Mouse Biological Replicate Check Across All n=4 BM LPL Mice vs MALT SG (GSE292177)", df_s4_m4),
    ("Table_S4b_Mouse_BlimpKO", "Table S4B. Causal Homing and Lineage Reversal Following Prdm1/Blimp1 Deletion in Myd88 L252P Mice (GSE292177)", df_s4_ko),
    ("Table_S5a_IntraClone_WM", "Table S5A. Intra-Clone MYD88 L265P+ Human WM Differentiation-Homing Coupling (GSE235723, 15,005 pure B cells, n=5)", df_s5_sc),
    ("Table_S5b_Paired32_WM",   "Table S5B. Same-Patient Paired BM WM CD138+ vs CD19+ Homing Receptor Remodeling (GSE171739, n=32 pairs)", df_s5_pair),
    ("Table_S6a_9Gene_LASSO",   "Table S6A. Parsimonious 9-Gene Homing-Independent L1-LASSO Diagnostic Signature and External Benchmarks", df_s6_sig),
    ("Table_S6b_DLBCL_Proj",    "Table S6B. Projection of Homing-Independent WM-vs-MZL Classifier Across Schmitz n=409 DLBCL and Control Cohorts", df_s6_proj),
    ("Table_S7a_PACE_64Drugs",  "Table S7A. WP7 Tier 1: Real Primary Human 64-Drug Ex Vivo Viability Screen (BloodCancerMultiOmics2017 PACE, n=249)", df_s7_pace),
    ("Table_S7b_PACE_ExprTrt",  "Table S7B. WP7 Tier 1: Paired Primary Patient Ex Vivo Drug-Treated 5-Module Transcriptome Shifts (exprTreat)", df_s7_tr),
    ("Table_S8_CRISPR_Score2",  "Table S8. WP7 Tier 2: Project Score2 CRISPR Knockout Essentiality in Plasma Cell Myeloma (n=20) vs B-NHL (n=12)", df_s8_cr),
    ("Table_S9_GEO_DrugPert",   "Table S9. WP7 Tier 3: Real MYD88-Mutant Drug-Perturbation and Resistance Cohorts (GSE312595, GSE63029, GSE173984, GSE93156)", df_s9_geo),
    ("Table_S10a_Ridge_CV",     "Table S10A. WP7 Tier 4: Lymphoid-Only RidgeCV 5-Fold Cross-Validation Benchmark (194 Hematopoietic/Lymphoid Lines)", df_s10_cv),
    ("Table_S10b_Drug_VarPart", "Table S10B. WP7 Tier 4: Cross-Validated 3-Way Variance Partitioning of Predicted Drug Sensitivity (Homing vs Diff/Drivers)", df_s10_vp),
    ("Table_S10c_DLBCL_Drug",   "Table S10C. WP7 Tier 4: Predicted Drug Vulnerabilities Across Schmitz n=409 DLBCL Subtypes and Somatic PRDM1/CD79B Mutations", df_s10_mcd),
    ("Table_S10d_HumanSC_Drug", "Table S10D. WP7 Tier 4: Single-Cell Intra-Clone WM (n=5) and Paired SMZL Spleen-vs-Blood (n=3) Drug Sensitivity Shifts", df_s10_sc),
    ("Table_S10e_Mouse_Drug",   "Table S10E. WP7 Tier 4: Causal Reversal of Core Lymphoid Drug Sensitivities by Prdm1/Blimp1 Knockout in Myd88 L252P Mice", df_s10_m4),
]

wb = Workbook()
ws_idx = wb.active
ws_idx.title = "00_Table_of_Contents"

navy_fill = PatternFill("solid", fgColor="1B2631")
sub_fill  = PatternFill("solid", fgColor="2C3E50")
zebra_fill = PatternFill("solid", fgColor="F4F6F7")
thin_border = Border(
    bottom=Side(style="thin", color="D5D8DC"),
    top=Side(style="thin", color="D5D8DC"),
)
hdr_font  = Font(name="Arial", size=10, bold=True, color="FFFFFF")
title_font = Font(name="Arial", size=12, bold=True, color="1B2631")
sub_font   = Font(name="Arial", size=10, italic=True, color="566573")
body_font  = Font(name="Arial", size=9.5, color="1C2833")

ws_idx["A1"] = "Supplementary Tables S1–S10 — HemaSphere Original Article"
ws_idx["A1"].font = Font(name="Arial", size=13, bold=True, color="1B2631")
ws_idx["A2"] = "Title: Master Differentiation Switches—Not Homing Receptors—Decouple Driver Pathways and Drug Vulnerabilities Across MYD88-Driven Waldenström Macroglobulinemia, Marginal Zone Lymphoma, and MCD-DLBCL"
ws_idx["A2"].font = sub_font
ws_idx["A3"] = "Authors: Chao Guo* (ORCID: 0000-0003-3729-4594), Ya-yue Gao, Zhen-ling Li (Department of Hematology, China-Japan Friendship Hospital, Beijing, China; Email: guochao@cjfh.org.cn)"
ws_idx["A3"].font = sub_font

idx_headers = ["Sheet Name", "Rows", "Columns", "Supplementary Table Title & Description"]
for c_i, h in enumerate(idx_headers, 1):
    cell = ws_idx.cell(row=5, column=c_i, value=h)
    cell.fill = navy_fill
    cell.font = hdr_font
    cell.alignment = Alignment(horizontal="left", vertical="center")

for r_i, (sname, stitle, df) in enumerate(sheets, 6):
    vals = [sname, len(df), len(df.columns), stitle]
    for c_i, v in enumerate(vals, 1):
        cell = ws_idx.cell(row=r_i, column=c_i, value=v)
        cell.font = body_font
        cell.border = thin_border
        if r_i % 2 == 0:
            cell.fill = zebra_fill

ws_idx.column_dimensions["A"].width = 28
ws_idx.column_dimensions["B"].width = 10
ws_idx.column_dimensions["C"].width = 10
ws_idx.column_dimensions["D"].width = 115
ws_idx.freeze_panes = "A6"

for sname, stitle, df in sheets:
    ws = wb.create_sheet(title=sname[:31])
    ws["A1"] = stitle
    ws["A1"].font = title_font
    for c_i, col_name in enumerate(df.columns, 1):
        cell = ws.cell(row=3, column=c_i, value=str(col_name))
        cell.fill = sub_fill
        cell.font = hdr_font
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    for r_idx, (_, row) in enumerate(df.iterrows(), 4):
        for c_i, val in enumerate(row, 1):
            if pd.isna(val):
                v_out = ""
            elif isinstance(val, (float, np.floating)):
                v_out = float(val)
            elif isinstance(val, (int, np.integer)):
                v_out = int(val)
            else:
                v_out = str(val)
            cell = ws.cell(row=r_idx, column=c_i, value=v_out)
            cell.font = body_font
            cell.border = thin_border
            if isinstance(v_out, float):
                if abs(v_out) > 0 and abs(v_out) < 0.001:
                    cell.number_format = "0.00E+00"
                else:
                    cell.number_format = "0.0000" if abs(v_out) < 10 else "0.00"
            if r_idx % 2 == 0:
                cell.fill = zebra_fill
    for c_i, col_name in enumerate(df.columns, 1):
        max_len = max([len(str(col_name))] + [len(str(v)) for v in df.iloc[:100, c_i - 1]])
        ws.column_dimensions[get_column_letter(c_i)].width = min(max(max_len + 3, 12), 55)
    ws.freeze_panes = "A4"

xlsx_path = os.path.join(MDIR, "Supplementary_Tables_S1_to_S10.xlsx")
wb.save(xlsx_path)
print(f"Saved Excel workbook -> {xlsx_path} ({os.path.getsize(xlsx_path)/1e3:.1f} KB, {len(sheets)} data sheets)")

# ---------------------------------------------------------------------------
# 3. Helper to render concise Markdown tables from DataFrames
# ---------------------------------------------------------------------------
def fmt_val(v):
    if pd.isna(v):
        return "—"
    if isinstance(v, (float, np.floating)):
        if abs(v) > 0 and abs(v) < 0.001:
            return f"{v:.2e}"
        return f"{v:.3f}"
    return str(v)

def df_to_md(df, cols, rename_map=None):
    sub = df[cols].copy()
    if rename_map:
        sub = sub.rename(columns=rename_map)
    hdrs = list(sub.columns)
    lines = ["| " + " | ".join(hdrs) + " |", "| " + " | ".join([":---"] + [":---:"] * (len(hdrs) - 1)) + " |"]
    for _, r in sub.iterrows():
        lines.append("| " + " | ".join(fmt_val(r[h]) for h in hdrs) + " |")
    return "\n".join(lines)

# Build concise summary tables for DOCX
s1_md = df_to_md(df_s1, ["Submodule", "N_Genes", "Genes"], {"N_Genes": "n", "Genes": "Curated Gene Symbols"})

s2_md = df_to_md(
    df_s2_gpl.merge(df_s2_tri[["submodule", "g_C5MCD_vs_WM19", "pTOST_C5MCD_vs_WM19", "g_C5MCD_vs_MZLHi", "pTOST_C5MCD_vs_MZLHi"]], on="submodule", how="left"),
    ["submodule", "g_WM19_vs_MYD88HiMZL", "pTOST_WM19_vs_MYD88HiMZL", "g_C5MCD_vs_WM19", "pTOST_C5MCD_vs_WM19", "g_C5MCD_vs_MZLHi", "pTOST_C5MCD_vs_MZLHi"],
    {
        "submodule": "Submodule",
        "g_WM19_vs_MYD88HiMZL": "WM19 vs MZL_Hi (g)",
        "pTOST_WM19_vs_MYD88HiMZL": "p_TOST (WM vs MZL)",
        "g_C5MCD_vs_WM19": "MCD vs WM19 (g)",
        "pTOST_C5MCD_vs_WM19": "p_TOST (MCD vs WM)",
        "g_C5MCD_vs_MZLHi": "MCD vs MZL_Hi (g)",
        "pTOST_C5MCD_vs_MZLHi": "p_TOST (MCD vs MZL)",
    },
)

s3a_md = df_to_md(
    df_s3_a2[["submodule", "g_WM_vs_SMZLSpleen_PB", "p_Spleen_PB", "g_WM_vs_SMZLBlood_PB", "p_Blood_PB"]].merge(
        df_s3_a1[["submodule", "paired_diff", "patients_Spleen_gt_Blood", "paired_p"]], on="submodule"
    ),
    ["submodule", "g_WM_vs_SMZLBlood_PB", "p_Blood_PB", "paired_diff", "patients_Spleen_gt_Blood", "paired_p"],
    {
        "submodule": "Submodule",
        "g_WM_vs_SMZLBlood_PB": "WM (n=5) vs Blood SMZL (n=3) g",
        "p_Blood_PB": "Pseudobulk p",
        "paired_diff": "SMZL Spleen−Blood Δ",
        "patients_Spleen_gt_Blood": "Concordance",
        "paired_p": "Paired p (n=3)",
    },
)

s3b_md = df_to_md(
    df_s3_b,
    ["feature_set", "n_genes", "HD_Chemistry_R2_BeforeHarmony", "HD_Chemistry_R2_AfterHarmony", "Malignant_WM_vs_SMZL_R2_AfterHarmony", "Harmony_CV_AUC_RF", "Max_Abs_Rho_HarmonyPC_with_C2_UPR"],
    {
        "feature_set": "Feature Set",
        "n_genes": "n Genes",
        "HD_Chemistry_R2_BeforeHarmony": "HD Chem R² Pre",
        "HD_Chemistry_R2_AfterHarmony": "HD Chem R² Post",
        "Malignant_WM_vs_SMZL_R2_AfterHarmony": "WM vs SMZL R² Post",
        "Harmony_CV_AUC_RF": "Harmony RF AUC",
        "Max_Abs_Rho_HarmonyPC_with_C2_UPR": "|ρ| PC–C2_UPR",
    },
)

s3c_md = df_to_md(
    df_s3_c,
    ["submodule", "g_C5_vs_WM19_QN", "g_C5_vs_WM19_RankZ", "pTOST_WM19_RankZ", "g_C5_vs_MZLHi_QN", "g_C5_vs_MZLHi_RankZ"],
    {
        "submodule": "Submodule",
        "g_C5_vs_WM19_QN": "MCD vs WM19 (QN g)",
        "g_C5_vs_WM19_RankZ": "MCD vs WM19 (RankZ g)",
        "pTOST_WM19_RankZ": "p_TOST (RankZ)",
        "g_C5_vs_MZLHi_QN": "MCD vs MZL_Hi (QN g)",
        "g_C5_vs_MZLHi_RankZ": "MCD vs MZL_Hi (RankZ g)",
    },
)

s4a_md = df_to_md(
    df_s4_m4,
    ["submodule", "LPL_4mice_mean", "LPL_4mice_sd", "MALT_SG_mean", "diff", "concordant_mice", "p_1samp_4mice"],
    {
        "submodule": "Submodule",
        "LPL_4mice_mean": "LPL BM Mean (n=4)",
        "LPL_4mice_sd": "SD",
        "MALT_SG_mean": "MALT SG",
        "diff": "LPL − MALT",
        "concordant_mice": "Mouse Conc.",
        "p_1samp_4mice": "4-Mouse p",
    },
)

s4b_md = df_to_md(
    df_s4_ko,
    ["Gene", "LFC_LPL_BM_vs_MALT_SG", "LFC_Blimp1KO_vs_MALT_SG", "LFC_LPL_BM_vs_Blimp1KO_SG"],
    {
        "LFC_LPL_BM_vs_MALT_SG": "LPL BM vs MALT SG (LFC)",
        "LFC_Blimp1KO_vs_MALT_SG": "Blimp1-KO SG vs MALT SG (LFC)",
        "LFC_LPL_BM_vs_Blimp1KO_SG": "LPL BM vs Blimp1-KO SG (LFC)",
    },
)

s5_top = df_s5_sc.loc[df_s5_sc["FDR"] < 0.01].sort_values("within_clone_spearman_rho")
s5_md = df_to_md(
    s5_top,
    ["homing_receptor", "pct_expressing", "within_clone_spearman_rho", "LFC_PClike_minus_MBClike", "n_patients_same_sign", "n_patients_tested", "FDR"],
    {
        "homing_receptor": "Homing Receptor",
        "pct_expressing": "% Cells",
        "within_clone_spearman_rho": "Within-Clone ρ (vs C2−C1)",
        "LFC_PClike_minus_MBClike": "PC-like − MBC-like LFC",
        "n_patients_same_sign": "Concordant Pts",
        "n_patients_tested": "Tested Pts",
        "FDR": "FDR",
    },
)

s6_md = df_to_md(df_s6_sig.sort_values("LASSO_Weight", ascending=False), ["Gene", "LASSO_Weight"], {"LASSO_Weight": "L1-LASSO Weight (+WM / −MZL)"})

# S7 top 18 PACE hits sorted by p_LPL_vs_MZL
pcol_pace = [c for c in df_s7_pace.columns if "p_LPL_vs_MZL" in c][0]
dcol_pace = [c for c in df_s7_pace.columns if "diff_MZL_minus_LPL" in c or "LPL_vs_MZL" in c][0]
s7_top = df_s7_pace.sort_values(pcol_pace).head(18)
s7_cols = ["drug_name", "target", "LPL_mean_viab", "LPL_MYD88p_viab", "MZL_mean_viab", pcol_pace]
if "p_MYD88p_vs_WT" in df_s7_pace.columns:
    s7_cols.append("p_MYD88p_vs_WT")
s7_md = df_to_md(
    s7_top,
    s7_cols,
    {
        "drug_name": "Drug",
        "target": "Target / Mechanism",
        "LPL_mean_viab": "LPL Viab (n=4)",
        "LPL_MYD88p_viab": "MYD88+ LPL (n=3)",
        "MZL_mean_viab": "MZL Viab (n=6)",
        pcol_pace: "p (LPL vs MZL)",
        "p_MYD88p_vs_WT": "p (MYD88+ vs WT)",
    },
)

# S8 CRISPR top differential + all homing receptors
s8_sub = pd.concat([
    df_s8_cr[df_s8_cr["module_group"].str.contains("Diff|Driver|Bypass", case=False, na=False)].sort_values("p_PCM_vs_BNHL").head(16),
    df_s8_cr[df_s8_cr["module_group"].str.contains("Homing", case=False, na=False)].sort_values("p_PCM_vs_BNHL"),
]).drop_duplicates("gene")
s8_md = df_to_md(
    s8_sub,
    ["gene", "module_group", "CRISPR_FC_PCM", "CRISPR_FC_BNHL", "g_PCM_more_dep_vs_BNHL", "p_PCM_vs_BNHL"],
    {
        "gene": "Gene",
        "module_group": "Module Group",
        "CRISPR_FC_PCM": "PCM Fitness FC (n=20)",
        "CRISPR_FC_BNHL": "B-NHL Fitness FC (n=12)",
        "g_PCM_more_dep_vs_BNHL": "Hedges' g (PCM Dep.)",
        "p_PCM_vs_BNHL": "p-value",
    },
)

# S9 GEO top significant shifts
s9_top = df_s9_geo.loc[df_s9_geo["p_val"] < 0.05].sort_values(["cohort", "p_val"]).head(24)
s9_md = df_to_md(
    s9_top,
    ["cohort", "model", "perturbation", "submodule", "diff", "hedges_g", "p_val"],
    {
        "cohort": "GEO Cohort",
        "model": "Model",
        "perturbation": "Perturbation / Contrast",
        "submodule": "Submodule",
        "diff": "Δ Score",
        "hedges_g": "Hedges' g",
        "p_val": "p-value",
    },
)

# S10 merged summary across the 20 CV-validated drugs
s10_merge = (
    df_s10_vp[["drug", "drug_class", "CV_R2_Total", "Unique_B_Homing", "Unique_C_DiffUPR", "Unique_AD_Drivers"]]
    .merge(df_s10_sc[["drug", "WM_PClike_minus_MBClike", "WM_concordance", "WM_paired_p"]], on="drug", how="left")
    .merge(df_s10_m4[["drug", "LPL_minus_MALT", "Blimp1KO_minus_MALT"]], on="drug", how="left")
)
s10_merge["Unique_B_pct"] = (s10_merge["Unique_B_Homing"] * 100).round(1).astype(str) + "%"
s10_merge["Blimp1_Reversal"] = np.where(
    (s10_merge["LPL_minus_MALT"] * s10_merge["Blimp1KO_minus_MALT"]) < 0, "Yes (Reversed)", "No"
)
s10_md = df_to_md(
    s10_merge,
    ["drug", "drug_class", "Unique_B_pct", "WM_PClike_minus_MBClike", "WM_concordance", "WM_paired_p", "LPL_minus_MALT", "Blimp1KO_minus_MALT", "Blimp1_Reversal"],
    {
        "drug": "Drug (n=20 CV-Passed)",
        "drug_class": "Class",
        "Unique_B_pct": "Unique Homing (uB)",
        "WM_PClike_minus_MBClike": "WM PC−MBC ΔZ",
        "WM_concordance": "WM Pts",
        "WM_paired_p": "WM p",
        "LPL_minus_MALT": "Mouse LPL−MALT",
        "Blimp1KO_minus_MALT": "Blimp1KO−MALT",
        "Blimp1_Reversal": "KO Reversal",
    },
)

# ---------------------------------------------------------------------------
# 4. Compose Supplementary Information Markdown & DOCX
# ---------------------------------------------------------------------------
si_md = f"""# Supplementary Information

**Manuscript Title:**  
Master Differentiation Switches—Not Homing Receptors—Decouple Driver Pathways and Drug Vulnerabilities Across *MYD88*-Driven Waldenström Macroglobulinemia, Marginal Zone Lymphoma, and MCD-DLBCL

**Target Journal:** *HemaSphere* (Official Journal of the European Hematology Association, Wiley)

**Authors:**  
Chao Guo* (guochao@cjfh.org.cn; ORCID: 0000-0003-3729-4594), Ya-yue Gao (gaoyayue19@163.com), Zhen-ling Li (lizhenling03@163.com)

**Affiliation:**  
Department of Hematology, China-Japan Friendship Hospital, Beijing, China

**Corresponding Author:**  
Chao Guo (ORCID: 0000-0003-3729-4594; Email: guochao@cjfh.org.cn)

**Code & Data Archive:**  
GitHub Repository: `https://github.com/shuragc/myd88-lymphoma-differentiation-pharma` (v1.0.0) | Zenodo Archive: `https://doi.org/10.5281/zenodo.25154584`

**Companion Workbook:** Complete full-row, machine-readable datasets for all Supplementary Tables S1–S10 (22 tabs) are provided in `Supplementary_Tables_S1_to_S10.xlsx`.

---

# Supplementary Methods

## S1. Standardized Five-Module, Sixteen-Submodule Ontology and Pathway Inference

To enable cross-platform, cross-species comparisons without gene-level batch distortion, every bulk microarray, bulk RNA-seq, NanoString, and single-cell expression matrix was scored against a pre-specified 5-module, 16-submodule gene ontology (`five_module_genes.json`; **Supplementary Table S1**). For each cohort, genes were standardized (within-cohort *Z*-score for bulk cohorts; log1p-CP10K within-entity standardization for single-cell cohorts), and submodule activities were computed as the unweighted mean across expressed member genes. Homing-receptor ablation tests operated on two nested dictionaries: (i) **Strict Homing Receptors** (50 core chemokine, S1P/oxysterol GPCR, integrin, selectin, and adhesion surface receptors) and (ii) **Extended Homing & Trafficking** (98 genes combining `B1`, `B2`, and `B3` cytoskeleton/chemokine-ligand effectors). Signaling pathway footprints (14 canonical pathways, PROGENy top 500 weighted genes per pathway) and master transcription factor (TF) regulon activities (CollecTRI signed human/murine regulons, 42,990 edges) were estimated via univariate linear modeling (ULM) in `decoupleR`.

## S2. Formal Two One-Sided Tests (TOST) Equivalence and Difference-in-Differences (DiD)

Standard null-hypothesis testing cannot establish biological equivalence (*p* > 0.05 indicates absence of evidence rather than evidence of absence). We therefore paired Welch's two-sample *t*-tests (Benjamini–Hochberg FDR) and bias-corrected Hedges' *g* with formal Two One-Sided Tests (TOST) using a pre-specified standardized equivalence margin of |*g*| < 0.50 (Cohen's medium effect bound). A submodule or signaling axis achieved **strict statistical equivalence** only when both one-sided boundary tests rejected non-equivalence (*p*_TOST = max[*p*_lower, *p*_upper] < 0.05) and standard differential testing remained non-significant (FDR ≥ 0.05).

To eliminate bulk stromal niche confounding ("stromal niche trap" caused by contrasting bone marrow biopsies against lymph node or extranodal mucosal biopsies), we computed tumor-intrinsic Difference-in-Differences (DiD) contrasts:
DiD = (Tumor_WM_BM − Normal_BM) − (Tumor_MZL_Site − Normal_Site),
with exact Welch variance propagation Var(DiD) = Var(WM_BM) + Var(Normal_BM) + Var(MZL_Site) + Var(Normal_Site).

## S3. Four-Protocol Homing Decoupling Suite

Across every bulk, single-cell, and Harmony-corrected cohort, the independent homing-receptor hypothesis was subjected to four orthogonal falsification tests:
1. **Hard Homing Ablation:** Deletion of all expressed strict (up to 50) or extended (up to 98) homing genes followed by recalculation of global Euclidean PERMANOVA *R*² (1,000 permutations) and 5-fold stratified cross-validated logistic regression (LR) and Random Forest (RF) AUCs.
2. **Leak-Free In-Fold Homing Residualization:** Within each training fold of 5-fold stratified CV, the top 5 principal components of the homing gene matrix (`H_PC1–5`) were extracted and regressed out of every non-homing gene via Ridge regression (α = 1.0); the learned projection and Ridge weights were then applied unchanged to the held-out test fold prior to classifier fitting and scoring, preventing any test-set data leakage.
3. **Expression-Matched Permutation Null (200–500 iterations):** Because removing any gene block alters matrix dimensionality, observed *R*² drops after homing residualization were compared against 200–500 random non-homing gene sets matched exactly in size and mean-expression quintile distribution, reporting permutation *Z*-scores and empirical one-sided *p*-values.
4. **Three-Way Adjusted *R*² Variance Partitioning:** Entity-label variance (or predicted drug-sensitivity variance in WP7) explained by cross-validated Ridge predictors built from `Mod B` (Homing), `Mod C` (Differentiation/UPR), and `Mod A+D` (Core + Bypass Drivers) was decomposed via Venn inclusion–exclusion into unique homing (`Unique B = R²_full − R²_{{C+AD}}`), unique differentiation (`Unique C = R²_full − R²_{{B+AD}}`), unique drivers (`Unique A+D = R²_full − R²_{{B+C}}`), and shared coupled variance (`Shared = R²_full − Unique B − Unique C − Unique A+D`).

## S4. Single-Cell B-Lineage Purification, Sensitivity Controls, and SRA Genotyping Verification

- **Mouse *Myd88* L252P scRNA-seq (`GSE292177`):** Across all 9 samples (including all *n* = 4 independent *Myd88* L252P BM LPL mice `1690`, `1693`, `1696`, and `2173`), raw 10x matrices were loaded via `scipy.io.mmread` and filtered to QC-passing cells (≥200 genes, <15% mitochondrial UMI). Pure B/plasma-lineage cells (*n* = 13,979 of 84,979 total cells; 1,444 LPL BM, 4,663 MALT SG, 2,275 premalignant SG, 1,530 *Blimp1*-KO SG, 4,067 healthy SG/BM) required mean B/plasma score (`Cd19`, `Ms4a1`, `Cd79a`, `Cd79b`, `Mzb1`, `Sdc1`, `Ighm`, `Jchain`, `Pax5`) > 0.40 and non-B myeloid/T/stromal score (`Cd3d`, `Cd3e`, `Nkg7`, `Lyz2`, `C1qa`, `Col1a1`, `Epcam`, `Hba-a1`) < 0.40.
- **Human Clonal scRNA-seq (`GSE235723` & `GSE227833`):** `GSE235723` BM WM/HD cells (10x 3′) were purified to light-chain-restricted malignant B/plasma clones (`IGKC` vs `IGLC1–3` patient dominance >80% inside B-lineage clusters; 15,005 *MYD88* L265P+ WM, 6,693 *MYD88* WT WM, 5,039 HD BM). `GSE227833` paired SMZL spleen and peripheral blood cells (10x 5′+BCR) were restricted strictly to V(D)J `Hyperexpanded` dominant malignant BCR clonotypes (*n* = 4,800 clonal cells across 3 paired patients + 98 HD spleen B cells).
- **Three Reviewer-Grade Sensitivity Controls:** (A) Patient-level pseudobulk aggregation (paired *t*-tests across *n* = 3 SMZL pairs; Blom Rank-Z pseudobulk across *n* = 5 L265P+ WM vs *n* = 3 SMZL; replicate-level 1-sample *t*-tests across *n* = 4 LPL mice) to eliminate cell-level pseudoreplication; (B) `Harmony` cross-chemistry integration (`harmonypy`, 3′ vs 5′ batch covariate) before and after ablating all 97 homing genes; and (C) monotonic-invariant per-sample Blom Rank-Normal (`Φ⁻¹[(r − 3/8)/(N + 1/4)]`) transformation replacing Quantile Normalization when harmonizing standard GPL570 with BrainArray `GSE98588`.
- **Zero-Disk Genomic Locus Verification:** Using Ensembl GRCh38 (`ENST00000650905`), *MYD88* L265P (`chr3:38141150 T>C`) sits 1,872 bp upstream of the 3′ poly(A) tail, quantitatively explaining the sparse *MYD88* coverage in standard 10x 3′ scRNA-seq (5.2% of cells, 0.06 UMI/cell) and establishing why DNA-genotyped cohorts and knock-in mice are indispensable. A zero-disk streaming SRA genotyping pipeline (`00_sra_myd88_cxcr4_genotyper_pipeline.py`) is bundled in the companion repository for controlled-access cohort verification.

## S5. Four-Tier Hematology Pharmacogenomics Pipeline (WP7)

To eliminate pan-cancer epithelial confounding (solid-tumor cell lines represent ~85% of pan-cancer GDSC training matrices and distort lymphoid drug models), WP7 integrated four strictly hematology-grounded tiers:
1. **Primary Human Ex Vivo Ground Truth (`BloodCancerMultiOmics2017` PACE v1.34.0):** 5-concentration mean relative viability across 64 hematology agents in 249 primary patient specimens (4 LPL [3 DNA-confirmed *MYD88*+], 6 MZL, 10 MCL, 200 CLL [5 *MYD88*+]), analyzed via exact Mann–Whitney *U* tests, plus paired pre/post ex vivo drug-treated primary transcriptomes (`exprTreat`, *n* = 12 patients/drug) evaluated via paired *t*-tests across all 16 submodules.
2. **Project Score2 CRISPR Knockout Essentiality:** Sanger Cell Model Passports gene-level fitness fold-change scores contrasting Plasma Cell Myeloma (*n* = 20 lines) against B-cell NHL (*n* = 12 lines) across 48 curated driver, differentiation, and homing genes.
3. **Real *MYD88*-Mutant Experimental Drug Perturbation & Resistance Cohorts:** Uniform 16-submodule scoring of `GSE312595` (*MYD88* L265P+ SMZL `Karpas-1718` treated with zanubrutinib and BTK PROTAC degrader `BGB-16673`), `GSE63029` (IRAK4 inhibitor `ND-2158` across 4 *MYD88* L265P+ ABC-DLBCL lines), `GSE173984` (`Karpas-1718` idelalisib resistance), and `GSE93156` (`TMD8` idelalisib resistance).
4. **Lymphoid-Only RidgeCV Drug Transfer (`oncoPredict`-adapted):** GDSC1/GDSC2 RMA expression and ln(IC50) matrices were restricted strictly to *n* = 194 Hematopoietic and Lymphoid cell lines. For 28 curated hematology drugs, nested 5-fold cross-validation (`RidgeCV`, log-spaced α ∈ [10⁻¹, 10⁵], Blom Rank-Z harmonized common gene space) gated out unpredictable pan-toxic agents (such as GDSC bortezomib, lymphoid CV ρ = −0.102) and retained **20 CV-validated drugs** (Spearman ρ ≥ 0.14, up to 0.63). Predicted sensitivity *Z*-scores (`Z_sens = −z[predicted ln(IC50)]`, higher = more sensitive) were projected onto bulk, DLBCL, human single-cell, and murine knockout cohorts and subjected to 5-fold CV 3-way variance partitioning. Predicted IC50 scores are interpreted strictly as **transcriptome-inferred therapeutic vulnerability hypotheses** anchored against Tiers 1–3.

---

# Supplementary Tables

## Supplementary Table S1. Complete Curated 5-Module, 16-Submodule Gene Ontology and Strict Homing Receptor Dictionary

{s1_md}

---

## Supplementary Table S2. Same-Platform GPL570 and Affymetrix Triad TOST Equivalence and Effect-Size Statistics Across All 16 Submodules

*Full 15-column GPL570 and 13-column Triad outputs (including FDRs and C1/BN2 contrasts) are provided in `Supplementary_Tables_S1_to_S10.xlsx` (`Table_S2a_GPL570_TOST`, `Table_S2b_Triad_TOST`).*

{s2_md}

---

## Supplementary Table S3. Methodological Sensitivity Controls (Patient-Level Pseudobulk, Harmony 3′/5′ Cross-Chemistry Alignment, and Blom Rank-Z Normalization Invariance)

### Table S3A. Patient-Level Pseudobulk Comparisons (Zero Single-Cell Pseudoreplication)

{s3a_md}

### Table S3B. Harmony 10x 3′ vs 5′ Cross-Chemistry Integration Before and After Homing Ablation

{s3b_md}

### Table S3C. Monotonic-Invariant Blom Rank-Z vs Quantile Normalization Cross-Array Verification (ρ = 0.9941 for MCD vs WM19; ρ = 0.9882 for MCD vs MZL_Hi)

{s3c_md}

---

## Supplementary Table S4. Four-Replicate *Myd88* L252P Mouse Reproducibility (`n`=4 BM LPL Mice) and Causal *Prdm1*/*Blimp1*-KO Homing Reversal (`GSE292177`)

### Table S4A. All *n* = 4 Independent *Myd88* L252P BM LPL Mice (`1690`, `1693`, `1696`, `2173`) vs MALT SG (15/16 Submodules 4/4 Concordant)

{s4a_md}

### Table S4B. Direct Genetic Deletion of *Prdm1*/*Blimp1* on the Identical *Myd88* L252P Mutation and Salivary Gland Organ Flips Homing Receptors Back to the MZL Pole

{s4b_md}

---

## Supplementary Table S5. Intra-Clone *MYD88* L265P+ Human WM Single-Cell Differentiation–Homing Coupling (`GSE235723`, 15,005 Pure Clonal B Cells, *n* = 5 Patients)

*Showing all 19 strict homing receptors significantly coupled with the within-clone `C2 − C1` differentiation axis (FDR < 0.01); complete 32-receptor table and 32 same-patient paired BM WM remodeling (`GSE171739`) are provided in `Supplementary_Tables_S1_to_S10.xlsx` (`Table_S5a`, `Table_S5b`).*

{s5_md}

---

## Supplementary Table S6. Parsimonious 9-Gene Homing-Independent L1-LASSO Signature Weights

*External held-out GPL570 AUC = 0.957 (81.8% specificity on unseen `GSE146814` NMZL/EMZL/SMZL); cross-platform bulk RNA-seq AUC = 0.799. Full Schmitz n = 409 DLBCL dual-axis projection summary (`MCD vs BN2 p = 2.56×10⁻⁵`) is provided in `Table_S6b_DLBCL_Proj`.*

{s6_md}

---

## Supplementary Table S7. WP7 Tier 1 — Primary Human Patient 64-Drug Ex Vivo Viability Screen (`BloodCancerMultiOmics2017` PACE, *n* = 249)

*Top 18 drugs ranked by primary LPL/WM (n = 4; 3 MYD88+) vs MZL (n = 6) Mann–Whitney p-value (lower viability = greater drug sensitivity). All 64 drugs and 80 paired ex vivo drug-treated transcriptome shifts (`exprTreat`) are in `Table_S7a_PACE_64Drugs` and `Table_S7b_PACE_ExprTrt`.*

{s7_md}

---

## Supplementary Table S8. WP7 Tier 2 — Project Score2 CRISPR Knockout Fitness in Plasma Cell Myeloma (*n* = 20) vs B-NHL (*n* = 12)

*More negative fitness fold-change (FC) indicates stronger essentiality. All 11 homing receptors exhibit zero selective or intrinsic essentiality (all p > 0.09). Complete 48-gene table is in `Table_S8_CRISPR_Score2`.*

{s8_md}

---

## Supplementary Table S9. WP7 Tier 3 — Four Real *MYD88*-Mutant Experimental Drug-Perturbation and Resistance Cohorts

*Top significant submodule shifts (p < 0.05) across `GSE312595` (zanubrutinib and BTK PROTAC `BGB-16673` in MYD88 L265P+ SMZL `Karpas-1718`), `GSE63029` (IRAK4i `ND-2158`), `GSE173984`, and `GSE93156`. Full 80-row table is in `Table_S9_GEO_DrugPert`.*

{s9_md}

---

## Supplementary Table S10. WP7 Tier 4 — Lymphoid-Only RidgeCV Drug Sensitivity Decoupling, Intra-Clone WM Escape, and Causal *Prdm1*/*Blimp1*-KO Reversal (All 20 CV-Validated Drugs)

*Complete CV benchmarks (27/28 drugs), Schmitz n = 409 DLBCL subtype/*PRDM1*-MUT drug shifts, and paired SMZL spleen-vs-blood sensitization tables are provided in `Table_S10a` through `Table_S10e` of `Supplementary_Tables_S1_to_S10.xlsx`.*

{s10_md}
"""

si_md_path = os.path.join(MDIR, "Supplementary_Information_HemaSphere.md")
with open(si_md_path, "w", encoding="utf-8") as f:
    f.write(si_md)

# Render clean DOCX
def add_formatted_runs(p, text_line):
    s = text_line.replace("`", "")
    pattern = re.compile(r"(\*\*[^*]+\*\*|\*[^*]+\*)")
    pos = 0
    for m in pattern.finditer(s):
        if m.start() > pos:
            seg = s[pos:m.start()]
            if "Chao Guo*" in seg:
                pre, post = seg.split("Chao Guo*", 1)
                if pre: p.add_run(pre)
                p.add_run("Chao Guo")
                ra = p.add_run("*"); ra.font.superscript = True
                if post: p.add_run(post)
            else:
                p.add_run(seg)
        tok = m.group(0)
        if tok.startswith("**") and tok.endswith("**"):
            r = p.add_run(tok[2:-2]); r.bold = True
        elif tok.startswith("*") and tok.endswith("*"):
            r = p.add_run(tok[1:-1]); r.italic = True
        pos = m.end()
    if pos < len(s):
        seg = s[pos:]
        if "Chao Guo*" in seg:
            pre, post = seg.split("Chao Guo*", 1)
            if pre: p.add_run(pre)
            p.add_run("Chao Guo")
            ra = p.add_run("*"); ra.font.superscript = True
            if post: p.add_run(post)
        else:
            p.add_run(seg)

def set_cell_shading(cell, fill_hex):
    cell._tc.get_or_add_tcPr().append(parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>'))

def set_table_borders(table):
    table._tbl.tblPr.append(parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        '<w:top w:val="single" w:sz="8" w:space="0" w:color="2C3E50"/>'
        '<w:bottom w:val="single" w:sz="8" w:space="0" w:color="2C3E50"/>'
        '<w:insideH w:val="single" w:sz="4" w:space="0" w:color="D5D8DC"/>'
        '<w:left w:val="none"/><w:right w:val="none"/><w:insideV w:val="none"/>'
        '</w:tblBorders>'
    ))

doc = Document()
for sec in doc.sections:
    sec.top_margin = Inches(0.8); sec.bottom_margin = Inches(0.8)
    sec.left_margin = Inches(0.75); sec.right_margin = Inches(0.75)
normal = doc.styles["Normal"]
normal.font.name = "Times New Roman"
normal.font.size = Pt(10.5)
normal.paragraph_format.line_spacing = 1.35
normal.paragraph_format.space_after = Pt(5)

lines = si_md.splitlines()
i = 0
first_h1 = True
while i < len(lines):
    ln = lines[i].rstrip()
    if not ln or ln == "---":
        i += 1; continue
    if ln.startswith("|") and i + 1 < len(lines) and lines[i + 1].strip().startswith("|"):
        tbl_lines = []
        while i < len(lines) and lines[i].strip().startswith("|"):
            tbl_lines.append(lines[i].strip()); i += 1
        rows_raw = [[c.strip() for c in rl.strip("|").split("|")] for rl in tbl_lines]
        rows_clean = [r for r in rows_raw if not all(re.match(r"^:?-+:?$", c) for c in r)]
        if rows_clean:
            ncols = len(rows_clean[0])
            tbl = doc.add_table(rows=len(rows_clean), cols=ncols)
            tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
            set_table_borders(tbl)
            for r_idx, row in enumerate(rows_clean):
                for c_idx in range(min(ncols, len(row))):
                    cell = tbl.cell(r_idx, c_idx)
                    p = cell.paragraphs[0]
                    p.paragraph_format.line_spacing = 1.1
                    p.paragraph_format.space_after = Pt(1.5)
                    p.paragraph_format.space_before = Pt(1.5)
                    add_formatted_runs(p, row[c_idx])
                    for run in p.runs:
                        run.font.name = "Arial"
                        run.font.size = Pt(7.5 if ncols >= 7 else 8.0)
                        if r_idx == 0:
                            run.bold = True
                            run.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
                    if r_idx == 0: set_cell_shading(cell, "2C3E50")
                    elif r_idx % 2 == 0: set_cell_shading(cell, "F4F6F7")
            doc.add_paragraph("")
        continue
    if ln.startswith("# "):
        if not first_h1:
            doc.add_page_break()
        first_h1 = False
        h = doc.add_heading(ln[2:].strip(), level=1)
        for r in h.runs:
            r.font.name = "Arial"; r.font.color.rgb = RGBColor(0x1B, 0x26, 0x31)
    elif ln.startswith("## "):
        hdr_s = ln[3:].strip()
        if hdr_s.startswith("Supplementary Table S") and not hdr_s.startswith("Supplementary Table S1."):
            doc.add_page_break()
        h = doc.add_heading(hdr_s, level=2)
        for r in h.runs:
            r.font.name = "Arial"; r.font.size = Pt(11.5); r.font.color.rgb = RGBColor(0x2C, 0x3E, 0x50)
    elif ln.startswith("### "):
        h = doc.add_heading(ln[4:].strip(), level=3)
        for r in h.runs:
            r.font.name = "Arial"; r.font.size = Pt(10.5); r.font.color.rgb = RGBColor(0x34, 0x49, 0x5E)
    elif ln.startswith("- "):
        p = doc.add_paragraph(style="List Bullet")
        add_formatted_runs(p, ln[2:].strip())
    elif re.match(r"^\d+\.\s+", ln):
        p = doc.add_paragraph()
        p.paragraph_format.left_indent = Inches(0.25)
        p.paragraph_format.first_line_indent = Inches(-0.25)
        add_formatted_runs(p, ln)
    else:
        p = doc.add_paragraph()
        add_formatted_runs(p, ln)
    i += 1

si_docx_path = os.path.join(MDIR, "Supplementary_Information_HemaSphere.docx")
doc.save(si_docx_path)
print(f"Saved Supplementary DOCX -> {si_docx_path} ({os.path.getsize(si_docx_path)/1e3:.1f} KB)")
print("DONE: Supplementary Information package complete!")
