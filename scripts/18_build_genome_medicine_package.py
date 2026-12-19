"""
Build the complete Genome Medicine (BioMed Central / Springer Nature) Route B (WP1-WP8)
submission package in manuscript_genome_medicine/ with automated zero-defect QC verification.

Guarantees (strictly enforcing submission-package-qc.md & multi-pc-sync-and-paths.md):
  1. 100% portable relative root: ROOT = Path(__file__).resolve().parent.parent.
  2. Zero <w:vanish/> hidden text and zero white/light-on-dark text across all DOCX, XLSX, and GA files.
  3. Builds 46-sheet Additional_File_2_Supplementary_Tables_S1_to_S15.xlsx (TOC + 45 tables S1-S15I).
  4. Builds Manuscript_Genome_Medicine.docx, Cover_Letter_Genome_Medicine.docx, and
     Additional_File_1_Supplementary_Methods_and_Legends.docx (no EndNote version).
  5. Copies updated Figures 1-10 (.pdf + .png) from figures_pub/ and renders updated WP1-WP8
     light-fill/dark-text Graphical_Abstract_WP1_WP8 (.pdf + .png).
  6. Runs strict automated QC gate checking Abstract <= 350 words, 52/52 bidirectional refs,
     3/3 main tables, 10/10 main figures, 45/45 supplementary tables, zero hidden/white text.
"""
from __future__ import annotations

import json
import re
import shutil
import zipfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np
import openpyxl
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter
import pandas as pd
from lxml import etree
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml import parse_xml
from docx.oxml.ns import nsdecls


ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
FIG_PUB = ROOT / "figures_pub"
OUT_DIR = ROOT / "manuscript_genome_medicine"
FIG_OUT = OUT_DIR / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)
FIG_OUT.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# 1. Clean DOCX Renderer (light #E8EEF5 headers + #111827 ink; zero white text)
# ---------------------------------------------------------------------------
def add_inline_runs(p, text_line: str):
    """Render bold (**...**), italic (*...*), superscript (^1, *), and clean inline text."""
    s = text_line.replace("`", "")
    # Tokenize **bold**, *italic*, ^sup
    token_re = re.compile(r"(\*\*[^*]+\*\*|\*[^*]+\*|\^\d+\*?)")
    pos = 0
    for m in token_re.finditer(s):
        if m.start() > pos:
            p.add_run(s[pos:m.start()])
        tok = m.group(0)
        if tok.startswith("**") and tok.endswith("**"):
            # Handle nested italics inside bold cleanly
            inner = tok[2:-2]
            sub_pos = 0
            for im in re.finditer(r"(\*[^*]+\*)", inner):
                if im.start() > sub_pos:
                    r = p.add_run(inner[sub_pos:im.start()]); r.bold = True
                r = p.add_run(im.group(0)[1:-1]); r.bold = True; r.italic = True
                sub_pos = im.end()
            if sub_pos < len(inner):
                r = p.add_run(inner[sub_pos:]); r.bold = True
        elif tok.startswith("*") and tok.endswith("*"):
            r = p.add_run(tok[1:-1]); r.italic = True
        elif tok.startswith("^"):
            r = p.add_run(tok[1:]); r.font.superscript = True
        pos = m.end()
    if pos < len(s):
        rem = s[pos:]
        # Handle escaped \* for corresponding author marker
        if r"\*" in rem:
            parts = rem.split(r"\*")
            for idx, part in enumerate(parts):
                if part:
                    p.add_run(part)
                if idx < len(parts) - 1:
                    r = p.add_run("*"); r.font.superscript = True
        else:
            p.add_run(rem)


def set_cell_shading(cell, fill_hex: str):
    cell._tc.get_or_add_tcPr().append(parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>'))


def set_table_borders(table):
    table._tbl.tblPr.append(parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        '<w:top w:val="single" w:sz="10" w:space="0" w:color="334155"/>'
        '<w:bottom w:val="single" w:sz="10" w:space="0" w:color="334155"/>'
        '<w:insideH w:val="single" w:sz="4" w:space="0" w:color="CBD5E1"/>'
        '<w:left w:val="none"/><w:right w:val="none"/><w:insideV w:val="none"/>'
        '</w:tblBorders>'
    ))


def md_to_clean_docx(md_path: Path, out_docx: Path, page_break_sections=None):
    md_text = md_path.read_text(encoding="utf-8")
    doc = Document()
    for sec in doc.sections:
        sec.top_margin = Inches(1.0); sec.bottom_margin = Inches(1.0)
        sec.left_margin = Inches(1.0); sec.right_margin = Inches(1.0)
    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(11)
    normal.font.color.rgb = RGBColor(0x11, 0x18, 0x27)
    normal.paragraph_format.line_spacing = 1.5
    normal.paragraph_format.space_after = Pt(6)

    in_refs = False
    lines = md_text.splitlines()
    i = 0
    while i < len(lines):
        ln = lines[i].rstrip()
        if not ln or ln == "---":
            i += 1
            continue
        if ln.startswith("|") and i + 1 < len(lines) and lines[i + 1].strip().startswith("|"):
            tbl_lines = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                tbl_lines.append(lines[i].strip())
                i += 1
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
                        p.paragraph_format.line_spacing = 1.15
                        p.paragraph_format.space_after = Pt(2)
                        p.paragraph_format.space_before = Pt(2)
                        add_inline_runs(p, row[c_idx])
                        for run in p.runs:
                            run.font.name = "Arial"
                            run.font.size = Pt(8.2)
                            run.font.color.rgb = RGBColor(0x11, 0x18, 0x27)
                            if r_idx == 0:
                                run.bold = True
                        if r_idx == 0:
                            set_cell_shading(cell, "E8EEF5")
                        elif r_idx % 2 == 0:
                            set_cell_shading(cell, "F8FAFC")
                doc.add_paragraph("")
            continue
        if ln.startswith("# "):
            hdr_txt = ln[2:].strip()
            in_refs = hdr_txt.startswith("References")
            if page_break_sections and any(hdr_txt.startswith(k) for k in page_break_sections):
                doc.add_page_break()
            h = doc.add_heading("", level=1)
            add_inline_runs(h, hdr_txt)
            for r in h.runs:
                r.font.name = "Arial"
                r.font.color.rgb = RGBColor(0x11, 0x18, 0x27)
        elif ln.startswith("## "):
            h = doc.add_heading("", level=2)
            add_inline_runs(h, ln[3:].strip())
            for r in h.runs:
                r.font.name = "Arial"; r.font.size = Pt(12)
                r.font.color.rgb = RGBColor(0x1E, 0x29, 0x3B)
        elif ln.startswith("### "):
            h = doc.add_heading("", level=3)
            add_inline_runs(h, ln[4:].strip())
            for r in h.runs:
                r.font.name = "Arial"; r.font.size = Pt(11)
                r.font.color.rgb = RGBColor(0x1E, 0x29, 0x3B)
        elif ln.startswith("- "):
            p = doc.add_paragraph(style="List Bullet")
            add_inline_runs(p, ln[2:].strip())
        elif re.match(r"^\d+\.\s+", ln):
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Inches(0.28)
            p.paragraph_format.first_line_indent = Inches(-0.28)
            p.paragraph_format.line_spacing = 1.25
            p.paragraph_format.space_after = Pt(3)
            add_inline_runs(p, ln)
            for r in p.runs:
                r.font.size = Pt(9.5 if in_refs else 11.0)
        else:
            p = doc.add_paragraph()
            add_inline_runs(p, ln)
        i += 1
    doc.save(out_docx)
    print(f"  Saved DOCX -> {out_docx.relative_to(ROOT)} ({out_docx.stat().st_size/1e3:.1f} KB)")


# ---------------------------------------------------------------------------
# 2. Build 46-Sheet Additional_File_2_Supplementary_Tables_S1_to_S15.xlsx
# ---------------------------------------------------------------------------
def build_supplementary_xlsx() -> tuple[Path, list[tuple[str, str, str]]]:
    gene_dict = json.loads((ROOT / "data" / "metadata" / "five_module_genes.json").read_text(encoding="utf-8"))
    s1_rows = []
    for mod_key, mod_obj in gene_dict["modules"].items():
        for sub_key, genes in mod_obj["submodules"].items():
            s1_rows.append({"Module": mod_key, "Module_Label": mod_obj["label"], "Submodule": sub_key, "N_Genes": len(genes), "Genes": ", ".join(genes)})
        if "strict_receptors_only" in mod_obj:
            strict_g = mod_obj["strict_receptors_only"]
            s1_rows.append({"Module": mod_key, "Module_Label": mod_obj["label"], "Submodule": "B_Strict_Receptors_Only (Ablation Core)", "N_Genes": len(strict_g), "Genes": ", ".join(strict_g)})
    df_s1 = pd.DataFrame(s1_rows)

    specs = [
        # WP1-WP7 (22 sheets)
        ("Table S1",   "Table_S1_GeneOntology",   "Table S1. Curated 5-Module, 16-Submodule Gene Dictionary and Strict Homing Receptor List", df_s1),
        ("Table S2A",  "Table_S2a_GPL570_TOST",   "Table S2A. Same-Platform GPL570 TOST Equivalence and Effect Sizes (WM CD19+/CD138+ vs MYD88-High MZL)", pd.read_csv(RES / "wp2_drivers/GPL570_Submodule_TOST_WM19_vs_MYD88HiMZL.csv")),
        ("Table S2B",  "Table_S2b_Triad_TOST",    "Table S2B. Affymetrix Triad TOST Equivalence (C5/MCD-DLBCL vs WM CD19+ and MYD88-High MZL)", pd.read_csv(RES / "wp6_mcd_dlbcl/Affy_Triad_TOST_C5MCD_vs_WM19_and_MZLHi.csv")),
        ("Table S3A",  "Table_S3a_Sens_SMZL_PB",  "Table S3A. Patient-Level Paired Pseudobulk Analysis of Human SMZL Spleen vs Peripheral Blood (GSE227833, n=3 pairs)", pd.read_csv(RES / "sensitivity_checks/SensA1_Human_SMZL_PatientLevel_Paired_Pseudobulk.csv")),
        ("Table S3B",  "Table_S3b_Sens_WM_PB",    "Table S3B. Patient-Level Blom Rank-Z Pseudobulk Comparison (MYD88 L265P+ WM n=5 vs SMZL n=3)", pd.read_csv(RES / "sensitivity_checks/SensA2_Human_WM_vs_SMZL_PatientLevel_Pseudobulk.csv")),
        ("Table S3C",  "Table_S3c_Sens_Harmony",  "Table S3C. Harmony 10x 3' vs 5' Cross-Chemistry Alignment Sensitivity Check", pd.read_csv(RES / "sensitivity_checks/SensB_Harmony_3prime_vs_5prime_Sensitivity.csv")),
        ("Table S3D",  "Table_S3d_Sens_RankZ",    "Table S3D. Monotonic-Invariant Blom Rank-Z vs Quantile Normalization Cross-Array Sensitivity Check", pd.read_csv(RES / "sensitivity_checks/SensC_Affy_QN_vs_RankZ_Normalization_Invariance.csv")),
        ("Table S4A",  "Table_S4a_Mouse_4Rep",    "Table S4A. Myd88 L252P Mouse Biological Replicate Check Across All n=4 BM LPL Mice vs MALT SG (GSE292177)", pd.read_csv(RES / "wp4_singlecell/Mouse_Myd88L252P_4Replicate_Pseudobulk_Check.csv")),
        ("Table S4B",  "Table_S4b_Mouse_BlimpKO", "Table S4B. Causal Homing and Lineage Reversal Following Prdm1/Blimp1 Deletion in Myd88 L252P Mice (GSE292177)", pd.read_csv(RES / "wp4_singlecell/Mouse_Myd88L252P_Blimp1KO_Causal_Homing_Coupling.csv").rename(columns={"Unnamed: 0": "Gene"})),
        ("Table S5A",  "Table_S5a_IntraClone_WM", "Table S5A. Intra-Clone MYD88 L265P+ Human WM Differentiation-Homing Coupling (GSE235723, 15,005 pure B cells, n=5)", pd.read_csv(RES / "wp4_singlecell/GSE235723_IntraClone_MYD88L265P_Diff_Homing_Coupling.csv")),
        ("Table S5B",  "Table_S5b_Paired32_WM",   "Table S5B. Same-Patient Paired BM WM CD138+ vs CD19+ Homing Receptor Remodeling (GSE171739, n=32 pairs)", pd.read_csv(RES / "wp3_homing/GSE171739_SamePatient_WM_Diff_Remodels_Homing.csv")),
        ("Table S6A",  "Table_S6a_9Gene_LASSO",   "Table S6A. Parsimonious 9-Gene Homing-Independent Binary L1-LASSO Signature Weights", pd.read_csv(RES / "wp3_homing/WP5_HomingIndependent_LASSO_Signature.csv").rename(columns={"Unnamed: 0": "Gene", "0": "LASSO_Weight"})),
        ("Table S6B",  "Table_S6b_DLBCL_Proj",    "Table S6B. Projection of Homing-Independent WM-vs-MZL Classifier Across Schmitz n=409 DLBCL and Control Cohorts", pd.read_csv(RES / "wp6_mcd_dlbcl/WP5_WM_vs_MZL_Projection_Summary.csv")),
        ("Table S7A",  "Table_S7a_PACE_64Drugs",  "Table S7A. Tier 1: Real Primary Human 64-Drug Ex Vivo Viability Screen (BloodCancerMultiOmics2017 PACE, n=249)", pd.read_csv(RES / "wp7_pharma/WP7_1A_PACE_PrimaryHuman_ExVivo_LPL_vs_MZL_and_MYD88.csv")),
        ("Table S7B",  "Table_S7b_PACE_ExprTrt",  "Table S7B. Tier 1: Paired Primary Patient Ex Vivo Drug-Treated 5-Module Transcriptome Shifts (exprTreat)", pd.read_csv(RES / "wp7_pharma/WP7_1A_PACE_PrimaryHuman_ExVivo_DrugTreated_5ModuleShift.csv")),
        ("Table S8",   "Table_S8_CRISPR_Score2",  "Table S8. Tier 2: Project Score2 CRISPR Knockout Essentiality in Plasma Cell Myeloma (n=20) vs B-NHL (n=12)", pd.read_csv(RES / "wp7_pharma/WP7_1B_ProjectScore2_CRISPR_Essentiality_Lymphoid.csv")),
        ("Table S9",   "Table_S9_GEO_DrugPert",   "Table S9. Tier 3: Real MYD88-Mutant Drug-Perturbation and Resistance Cohorts (GSE312595, GSE63029, GSE173984, GSE93156)", pd.read_csv(RES / "wp7_pharma/WP7_1C_GEO_MYD88_SMZL_MCD_DrugPerturb_Submodules.csv")),
        ("Table S10A", "Table_S10a_Ridge_CV",     "Table S10A. Tier 4: Lymphoid-Only RidgeCV 5-Fold Cross-Validation Benchmark (194 Hematopoietic/Lymphoid Lines)", pd.read_csv(RES / "wp7_pharma/WP7_2A_LymphoidOnly_Ridge_CV_Benchmark.csv")),
        ("Table S10B", "Table_S10b_Drug_VarPart", "Table S10B. Tier 4: Cross-Validated 3-Way Variance Partitioning of Predicted Drug Sensitivity (Homing vs Diff/Drivers)", pd.read_csv(RES / "wp7_pharma/WP7_2C_DrugSensitivity_Homing_vs_Diff_VarPart.csv")),
        ("Table S10C", "Table_S10c_DLBCL_Drug",   "Table S10C. Tier 4: Predicted Drug Vulnerabilities Across Schmitz n=409 DLBCL Subtypes and Somatic PRDM1/CD79B Mutations", pd.read_csv(RES / "wp7_pharma/WP7_2D_Schmitz409_MCD_BN2_EZB_PRDM1_CD79B_DrugShift.csv")),
        ("Table S10D", "Table_S10d_HumanSC_Drug", "Table S10D. Tier 4: Single-Cell Intra-Clone WM (n=5) and Paired SMZL Spleen-vs-Blood (n=3) Drug Sensitivity Shifts", pd.read_csv(RES / "wp7_pharma/WP7_2E_HumanSingleCell_IntraCloneWM_and_PairedSMZL_DrugShift.csv")),
        ("Table S10E", "Table_S10e_Mouse_Drug",   "Table S10E. Tier 4: Causal Reversal of Core Lymphoid Drug Sensitivities by Prdm1/Blimp1 Knockout in Myd88 L252P Mice", pd.read_csv(RES / "wp7_pharma/WP7_2F_Mouse_Myd88L252P_Causal_DrugShift_Summary.csv")),
        # WP8 Expansion (23 sheets: S11A - S15I)
        ("Table S11A", "Table_S11a_2x2_ANOVA",     "Table S11A. Type-III 2x2 Factorial ANOVA (Entity x MYD88) Across DNA-Confirmed WM x M-CLL and CLL x DLBCL", pd.read_csv(RES / "wp8_factorial_cll/WP8_Model8_1_2x2_Factorial_Type3_ANOVA.csv")),
        ("Table S11B", "Table_S11b_2x2_PERMANOVA", "Table S11B. Type-III Marginal PERMANOVA Variance Explained by Entity vs MYD88 vs Interaction", pd.read_csv(RES / "wp8_factorial_cll/WP8_Model8_2_Type3_PERMANOVA_2x2.csv")),
        ("Table S11C", "Table_S11c_MALT_Subarms",  "Table S11C. Nested MYD88-WT MALT Sub-arm 4a (MALT1-Tx+/BIRC3::MALT1/TNFAIP3) vs Sub-arm 4b vs WM Contrasts", pd.read_csv(RES / "wp8_factorial_cll/WP8_Model8_1_Nested_MALT_Subarm4a_vs_4b_vs_WM.csv")),
        ("Table S11D", "Table_S11d_MYD88_Vectors", "Table S11D. Cross-Entity MYD88 L265P Perturbation Vector Cosine Alignment Across WM, CLL, DLBCL, and MALT 4a", pd.read_csv(RES / "wp8_factorial_cll/WP8_Model8_3_CrossEntity_MYD88_Vector_Alignment.csv")),
        ("Table S12A", "Table_S12a_CLL_Triangul",  "Table S12A. CLL Same-Compartment Orthogonal Triangulation, Homing Ablation, and Variance Partitioning", pd.read_csv(RES / "wp8_factorial_cll/WP8_Model8_4a_CLL_Triangulation_HomingAblation_VarPart.csv")),
        ("Table S12B", "Table_S12b_PACE_450K_Meth","Table S12B. PACE 450K CLL Methylome Type-III PERMANOVA (IGHV Cell-of-Origin vs MYD88 vs TP53, n=178)", pd.read_csv(RES / "wp8_factorial_cll/WP8_Model8_4b_PACE_450K_Methylation_COO_vs_MYD88.csv")),
        ("Table S12C", "Table_S12c_SC_4Entity_PB", "Table S12C. Human 4-Entity Pure Clonal scRNA-seq Patient-Level Pseudobulk Submodule Comparison", pd.read_csv(RES / "wp8_factorial_cll/WP8_SC1_PatientLevel_WML265P_WMWT_SMZL_vs_CLL_Stats.csv")),
        ("Table S12D", "Table_S12d_SC_Ibrutinib",  "Table S12D. Paired Human In Vivo Ibrutinib Longitudinal CLL scRNA-seq Module Shifts (GSE111014, n=4)", pd.read_csv(RES / "wp8_factorial_cll/WP8_SC4_GSE111014_CLL_InVivo_Ibrutinib_PairedShift.csv")),
        ("Table S13A", "Table_S13a_15Gene_Sig",    "Table S13A. Parsimonious 15-Gene Zero-Homing Multinomial L1-LASSO 3-Class Signature Weights (WM vs MZL vs CLL)", pd.read_csv(RES / "wp8_factorial_cll/WP8_Model8_5_3Class_ZeroHoming_Signature.csv").rename(columns={"Unnamed: 0": "Gene"})),
        ("Table S13B", "Table_S13b_3Class_Bench",  "Table S13B. Four-Platform External Generalization Benchmarks of the 15-Gene 3-Class Diagnostic Classifier", pd.read_csv(RES / "wp8_factorial_cll/WP8_Model8_5_3Class_Validation_Summary.csv")),
        ("Table S13C", "Table_S13c_3Class_Bulk",   "Table S13C. Cross-Platform Bulk RNA-seq 3-Class Subgroup Calibration (MYD88+ CLL, BIRC3::MALT1, TNFAIP3, WM)", pd.read_csv(RES / "wp8_factorial_cll/WP8_Model8_5_3Class_CrossPlatform_Subgroup_Breakdown.csv")),
        ("Table S13D", "Table_S13d_3Class_SC",     "Table S13D. Cross-Platform Human Single-Cell Patient Pseudobulk 3-Class Predictions (n=17 patients)", pd.read_csv(RES / "wp8_factorial_cll/WP8_SC3_ZeroHoming_3Class_SingleCell_Pseudobulk_Validation.csv")),
        ("Table S14A", "Table_S14a_PACE_7Grp_Drug","Table S14A. Cross-Entity Primary Human 64-Drug Ex Vivo Decoupling Across 7 Molecular Subgroups (PACE, n=249)", pd.read_csv(RES / "wp8_factorial_cll/WP8_Model8_6_PACE_64Drug_7Group_ExVivo_Decoupling.csv")),
        ("Table S14B", "Table_S14b_CLL_Drug_Attr", "Table S14B. Paired Primary CLL Multivariate Ex Vivo Drug Sensitivity Attribution (n=108: IGHV vs TP53 vs MYD88 vs Homing)", pd.read_csv(RES / "wp8_factorial_cll/WP8_Model8_6_PrimaryCLL_ExVivo_Multivariate_Attribution.csv")),
        ("Table S15A", "Table_S15a_Surv_Cohorts",  "Table S15A. Pan-Lymphoma Clinical Survival (7 Cohorts, n=1,167) and WM Progression (n=116) Inventory", pd.read_csv(RES / "wp8_prognosis/P0_Survival_Cohort_Inventory.csv")),
        ("Table S15B", "Table_S15b_Locked_Surv",   "Table S15B. Zero-Survival-Fit Locked 15-Gene Diagnostic Axis Univariate Survival Associations Across Cohorts", pd.read_csv(RES / "wp8_prognosis/P1_Locked_Diagnostic_Probs_Survival.csv")),
        ("Table S15C", "Table_S15c_Locked_MV",     "Table S15C. Multivariable Clinical Independence of Locked 15-Gene Diagnostic Axis (CLL and DLBCL)", pd.read_csv(RES / "wp8_prognosis/P1b_Locked_Diagnostic_Axis_Multivariable_Summary.csv")),
        ("Table S15D", "Table_S15d_15G_MetaCox",   "Table S15D. Cross-Cohort DerSimonian-Laird Random-Effects Meta-Analysis of All 15 Signature Genes", pd.read_csv(RES / "wp8_prognosis/P2_CrossCohort_MetaAnalysis_15Genes.csv")),
        ("Table S15E", "Table_S15e_Bidir_PRS",     "Table S15E. Bidirectional Cross-Platform 15G-PRS Blind External Validation Summary", pd.read_csv(RES / "wp8_prognosis/P3b_Bidirectional_CrossPlatform_PRS_Summary.csv")),
        ("Table S15F", "Table_S15f_PBMC_Audit",    "Table S15F. PBMC Myeloid/T-Cell Dilution Purity Audit Comparing Unfractionated PBMC vs CD19+ PACE", pd.read_csv(RES / "wp8_prognosis/P3c_PBMC_vs_CD19Pure_Compartment_Purity_Audit.csv")),
        ("Table S15G", "Table_S15g_MV_DeltaC",     "Table S15G. Multivariable Cox and Incremental C-Index Gains of Blind Cross-Platform 15G-PRS Models", pd.read_csv(RES / "wp8_prognosis/P4b_Bidirectional_PRS_Multivariable_Summary.csv")),
        ("Table S15H", "Table_S15h_SingleGene_MV", "Table S15H. Multivariable Clinical Independence of Single-Gene Anchors (PKM, TOP2A, EBF1) Across MALT, CLL, and DLBCL", pd.read_csv(RES / "wp8_prognosis/P4c_SingleGene_Anchors_Multivariable_Summary.csv")),
        ("Table S15I", "Table_S15i_WM_Progress",   "Table S15I. Dual-Platform WM Malignant Progression Axis (Normal BM B -> IgM-MGUS -> WM CD19+ -> WM CD138+)", pd.read_csv(RES / "wp8_prognosis/P5_WM_Progression_Axis_15Genes.csv")),
    ]

    wb = Workbook()
    ws_idx = wb.active
    ws_idx.title = "00_Table_of_Contents"

    # LIGHT FILL + DARK INK (zero white text!)
    hdr_fill   = PatternFill("solid", fgColor="E8EEF5")
    zebra_fill = PatternFill("solid", fgColor="F8FAFC")
    thin_border = Border(bottom=Side(style="thin", color="CBD5E1"), top=Side(style="thin", color="CBD5E1"))
    hdr_font   = Font(name="Arial", size=10, bold=True, color="111827")
    title_font = Font(name="Arial", size=12, bold=True, color="111827")
    sub_font   = Font(name="Arial", size=10, italic=True, color="475569")
    body_font  = Font(name="Arial", size=9.5, color="111827")

    ws_idx["A1"] = "Additional file 2: Supplementary Tables S1–S15 — Genome Medicine Research Article"
    ws_idx["A1"].font = Font(name="Arial", size=13, bold=True, color="111827")
    ws_idx["A2"] = "Title: Master Differentiation Switches—Not Homing Receptors—Govern Signaling Wiring, Drug Vulnerabilities, and Pan-Lymphoma Prognosis Across MYD88-Driven and Related B-Cell Neoplasms"
    ws_idx["A2"].font = sub_font
    ws_idx["A3"] = "Authors: Chao Guo* (ORCID: 0000-0003-3729-4594), Ya-yue Gao, Zhen-ling Li (Department of Hematology, China-Japan Friendship Hospital, Beijing, China; guochao@cjfh.org.cn)"
    ws_idx["A3"].font = sub_font

    for c_i, h in enumerate(["Table ID", "Sheet Name", "Rows", "Columns", "Supplementary Table Title & Description"], 1):
        cell = ws_idx.cell(row=5, column=c_i, value=h)
        cell.fill = hdr_fill; cell.font = hdr_font; cell.alignment = Alignment(horizontal="left", vertical="center")
        cell.border = thin_border
    for r_i, (tid, sname, stitle, df) in enumerate(specs, 6):
        for c_i, v in enumerate([tid, sname, len(df), len(df.columns), stitle], 1):
            cell = ws_idx.cell(row=r_i, column=c_i, value=v)
            cell.font = body_font; cell.border = thin_border
            if r_i % 2 == 0:
                cell.fill = zebra_fill
    ws_idx.column_dimensions["A"].width = 13
    ws_idx.column_dimensions["B"].width = 28
    ws_idx.column_dimensions["C"].width = 9
    ws_idx.column_dimensions["D"].width = 10
    ws_idx.column_dimensions["E"].width = 115
    ws_idx.freeze_panes = "A6"

    meta_list = []
    for tid, sname, stitle, df in specs:
        ws = wb.create_sheet(title=sname[:31])
        ws["A1"] = stitle; ws["A1"].font = title_font
        for c_i, col_name in enumerate(df.columns, 1):
            cell = ws.cell(row=3, column=c_i, value=str(col_name))
            cell.fill = hdr_fill; cell.font = hdr_font; cell.border = thin_border
            cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        for r_idx, (_, row) in enumerate(df.iterrows(), 4):
            for c_i, val in enumerate(row, 1):
                v_out = "" if pd.isna(val) else (float(val) if isinstance(val, (float, np.floating)) else (int(val) if isinstance(val, (int, np.integer)) else str(val)))
                cell = ws.cell(row=r_idx, column=c_i, value=v_out)
                cell.font = body_font; cell.border = thin_border
                if isinstance(v_out, float):
                    cell.number_format = "0.00E+00" if (0 < abs(v_out) < 0.001) else ("0.0000" if abs(v_out) < 10 else "0.00")
                if r_idx % 2 == 0:
                    cell.fill = zebra_fill
        for c_i, col_name in enumerate(df.columns, 1):
            max_len = max([len(str(col_name))] + [len(str(v)) for v in df.iloc[:100, c_i - 1]])
            ws.column_dimensions[get_column_letter(c_i)].width = min(max(max_len + 3, 12), 55)
        ws.freeze_panes = "A4"
        meta_list.append((tid, sname, stitle))

    out_xlsx = OUT_DIR / "Additional_File_2_Supplementary_Tables_S1_to_S15.xlsx"
    wb.save(out_xlsx)
    wb.close()
    print(f"  Saved XLSX -> {out_xlsx.relative_to(ROOT)} ({out_xlsx.stat().st_size/1e3:.1f} KB, 46 sheets)")
    return out_xlsx, meta_list


# ---------------------------------------------------------------------------
# 3. Copy Figures 1-10 & Render Clean WP1-WP8 Graphical Abstract
# ---------------------------------------------------------------------------
def copy_figures_and_build_ga():
    fig_map = [
        ("Figure_1",  "Figure1_SamePlatform_Bulk_Decoupling_and_Controls"),
        ("Figure_2",  "Figure2_MultiPlatform_Homing_Falsification_and_Methylation_COO"),
        ("Figure_3",  "Figure3_FourLayer_Causal_Differentiation_Homing_Coupling"),
        ("Figure_4",  "Figure4_CrossSpecies_Pure_SingleCell_Decoupling_and_Robustness"),
        ("Figure_5",  "Figure5_MCD_DLBCL_Triad_and_Human_PRDM1_Loss"),
        ("Figure_6",  "Figure6_HomingIndependent_Classifier_Symmetry_and_Survival"),
        ("Figure_7",  "Figure7_Pharmacogenomic_Vulnerabilities_and_Causal_Drug_Decoupling"),
        ("Figure_8",  "Figure8_WP8_Factorial_MYD88_MALT_Subarms_and_CLL_Anchor"),
        ("Figure_9",  "Figure9_WP8_ZeroHoming_3Class_Classifier_and_CrossEntity_ExVivo_Pharma"),
        ("Figure_10", "Figure10_WP8_15Gene_Prognostic_Value_PanLymphoma"),
    ]
    for dst_stem, src_stem in fig_map:
        for ext in (".pdf", ".png"):
            src = FIG_PUB / f"{src_stem}{ext}"
            assert src.exists(), f"Missing figure: {src}"
            shutil.copy2(src, FIG_OUT / f"{dst_stem}{ext}")
    print(f"  Copied 10 publication figures (.pdf + .png) -> {FIG_OUT.relative_to(ROOT)}")

    # Build updated WP1-WP8 Clean Graphical Abstract (zero white text!)
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans"],
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })
    fig = plt.figure(figsize=(15.0, 8.6), dpi=300, facecolor="#FFFFFF")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.axis("off")

    DARK, SLATE, MUTED = "#111827", "#334155", "#475569"
    NAVY_LN, HDR_BG = "#1E3A5F", "#E8EEF5"
    TEAL, TEAL_BG = "#0F766E", "#E6F4F1"
    PURPLE, PURPLE_BG, PURPLE_HL = "#6B21A8", "#F3E8FF", "#E9D5FF"
    BLUE, BLUE_BG, BLUE_HL = "#1D4ED8", "#EFF6FF", "#DBEAFE"
    CRIMSON, CRIM_BG, CRIM_HL = "#991B1B", "#FEF2F2", "#FEE2E2"
    AMBER, AMBER_BG, AMBER_HL = "#92400E", "#FFFBEB", "#FEF3C7"
    GREEN, GREEN_BG, GREEN_HL = "#166534", "#F0FDF4", "#DCFCE7"
    GRAY_BG, GRAY_LN = "#F8FAFC", "#CBD5E1"

    def rbox(x, y, w, h, fc, ec, lw=1.6, r=1.3, zorder=2, ls="-"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0.2,rounding_size={r}",
                                    facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=zorder))

    def arrow(x1, y1, x2, y2, color=SLATE, lw=2.0, ms=12, zorder=5):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=ms,
                                     color=color, linewidth=lw, zorder=zorder))

    # Banner
    rbox(1.5, 89.2, 97.0, 9.2, fc=HDR_BG, ec=NAVY_LN, lw=1.8, r=1.2)
    ax.text(50, 95.2, "Master Differentiation Switches — Not Homing Receptors — Govern Wiring, Drug Response & Prognosis",
            ha="center", va="center", color=DARK, fontsize=13.8, fontweight="bold", zorder=3)
    ax.text(50, 91.5, "11-Layer Cross-Species Integration in MYD88-Driven WM, MZL, CLL & MCD-DLBCL  |  n=1,033 GPL570 • 42,623 Clonal B Cells • 64-Drug Ex Vivo • n=1,283 Survival",
            ha="center", va="center", color=SLATE, fontsize=9.1, zorder=3)

    for cx, label, col, xl, xr in [
        (12.2, "1. CONSERVED TRUNK & FACTORIAL COO", NAVY_LN, 2.0, 22.8),
        (45.2, "2. DIFFERENTIATION–TRANSFORMATION AXES", SLATE, 25.0, 65.4),
        (82.8, "3. PHARMACOGENOMICS & 15-GENE PROGNOSIS", TEAL, 67.8, 98.0),
    ]:
        ax.text(cx, 86.2, label, ha="center", va="center", color=col, fontsize=9.2, fontweight="bold")
        ax.plot([xl, xr], [84.7, 84.7], color=col, lw=1.4)

    # Column 1
    rbox(2.0, 56.8, 20.6, 26.2, fc="#FFFFFF", ec=NAVY_LN, lw=1.8)
    rbox(3.2, 75.8, 18.2, 5.6, fc=CRIM_HL, ec=CRIMSON, lw=1.3, r=1.1, zorder=3)
    ax.text(12.3, 79.4, "MYD88 L265P", ha="center", va="center", color=CRIMSON, fontsize=12.0, fontweight="bold", style="italic", zorder=4)
    ax.text(12.3, 77.0, "Myddosome • BTK • HCK", ha="center", va="center", color=DARK, fontsize=8.2, zorder=4)
    arrow(12.3, 75.4, 12.3, 72.3, color=CRIMSON, lw=2.0, ms=11)

    rbox(3.1, 58.2, 18.4, 13.7, fc=TEAL_BG, ec=TEAL, lw=1.4, r=1.0, zorder=3)
    ax.text(12.3, 69.8, "CONSERVED TRUNK (TOST p<0.05)", ha="center", va="center", color=TEAL, fontsize=7.8, fontweight="bold", zorder=4)
    ax.text(12.3, 66.8, "• Canonical NF-κB (A2a)", ha="center", va="center", color=DARK, fontsize=8.3, fontweight="bold", zorder=4)
    ax.text(12.3, 64.7, "WM vs MZL-Hi & MALT1-Tx+", ha="center", va="center", color=MUTED, fontsize=7.5, zorder=4)
    ax.text(12.3, 62.1, "• Survival (BCL2 / PIM1, A3)", ha="center", va="center", color=DARK, fontsize=8.3, fontweight="bold", zorder=4)
    ax.text(12.3, 60.0, "Sole MYD88 cross-entity effect", ha="center", va="center", color=MUTED, fontsize=7.5, zorder=4)

    rbox(2.0, 11.8, 20.6, 42.2, fc=CRIM_BG, ec=CRIMSON, lw=1.8, ls="--")
    rbox(3.2, 48.2, 18.2, 4.4, fc=CRIM_HL, ec=CRIMSON, lw=1.1, r=0.9, zorder=3)
    ax.text(12.3, 50.4, "COO DOMINATES HOMING & GENOTYPE", ha="center", va="center", color=CRIMSON, fontsize=7.4, fontweight="bold", zorder=4)
    yy = 44.6
    for t1, t2, t3 in [
        ("2×2 Factorial Entity × MYD88", "Lineage 6.2–21× > MYD88", "450K Methylome: IGHV 24× > MYD88"),
        ("Unique Homing Variance", "< 1.5%–3.3% across all layers", "Shared = 92–99%; Perm all p>0.14"),
        ("Homing Ablation & Harmony", "RF CV AUC = 0.968–1.000", "4-Entity scRNA retains 98.4% R²"),
        ("Project Score2 CRISPR (32 lines)", "0 / 11 homing receptors essential", "PIK3CD & TF switches essential"),
        ("Primary CLL Ex Vivo (n=108)", "IGHV COO ΔR² = 10.26%", "vs Homing Mod B = 0.86% (12×)"),
    ]:
        ax.text(3.1, yy, f"• {t1}", ha="left", va="center", color=CRIMSON, fontsize=7.8, fontweight="bold", zorder=4)
        ax.text(3.9, yy - 2.1, t2, ha="left", va="center", color=DARK, fontsize=7.8, fontweight="bold", zorder=4)
        ax.text(3.9, yy - 3.9, t3, ha="left", va="center", color=MUTED, fontsize=7.2, zorder=4)
        yy -= 6.7

    # Column 2: 4 Branches (WM, MZL/MALT, CLL, MCD-DLBCL)
    cards_c2 = [
        (67.2, 15.8, PURPLE, PURPLE_BG, PURPLE_HL, "WM / LPL (BM)", "MCF1 Lock 14/14  •  p53 ↑  •  JAK-STAT ↑",
         "Switch: PRDM1 • IRF4 • XBP1 ON (ER-UPR Secretory)  |  PI3K/MAPK ↓",
         "Intra-clone (5/5 pts): PC-like loses Ibrutinib/Venetoclax → gains Lenalidomide & UPRi"),
        (48.8, 14.0, BLUE, BLUE_BG, BLUE_HL, "MZL / MALT (MYD88+ & WT 4a/4b)", "MCF2 13/14 NMZL  •  PIK3CD Essential",
         "Switch: PAX5 • EBF1 • BACH2 • KLF2 ON  |  MALT1-Tx+ hits A2a yet blocks C2 (−1.14)",
         "Spleen amplifies BCR-PI3K (p=0.044); BTKi/PROTAC induces A3/A2b escape → BTK+BCL2"),
        (31.8, 14.8, GREEN, GREEN_BG, GREEN_HL, "CLL Orthogonal Anchor (MYD88+ / WT)", "MCF1 + IGHV 12.1% vs MYD88 0.51%",
         "MYD88+ CLL activates NF-κB/JAK-STAT yet stays Mod C orthogonal (cos=−0.019, PAX5 ON)",
         "In vivo ibrutinib scRNA (n=4/4): suppresses A1/A2a/A3/D1, spares A2b, mobilizes CXCR4"),
        (11.8, 17.8, AMBER, AMBER_BG, AMBER_HL, "MCD / C5-DLBCL (Aggressive)", "Symmetry: WM↔MCD vs MZL↔BN2 (p=2.6e-5)",
         "Hits: Somatic PRDM1 Arrest (XBP1 ↓, p=0.0026) + CD79B + MYC/E2F (+3.58) + p53 Loss",
         "MHC-E1 collapse (−0.45); PRDM1-MUT blunts PI3Kδ → WEE1/CHK1/Navitoclax/ViPOR"),
    ]
    for y0, h, col, bg, hl, hdr, rtag, ln1, ln2 in cards_c2:
        rbox(26.0, y0, 39.2, h, fc=bg, ec=col, lw=1.7)
        rbox(26.9, y0 + h - 4.1, 20.4, 3.2, fc=hl, ec=col, lw=1.0, r=0.7, zorder=3)
        ax.text(37.1, y0 + h - 2.5, hdr, ha="center", va="center", color=col, fontsize=8.3, fontweight="bold", zorder=4)
        ax.text(48.0, y0 + h - 2.5, rtag, ha="left", va="center", color=col, fontsize=7.3, fontweight="bold", zorder=4)
        ax.text(27.2, y0 + h - 6.7, ln1, ha="left", va="center", color=DARK, fontsize=7.6, fontweight="bold", zorder=4)
        rbox(26.9, y0 + 1.1, 37.4, 3.8, fc="#FFFFFF", ec=col, lw=0.9, r=0.6, zorder=3)
        ax.text(45.6, y0 + 3.0, ln2, ha="center", va="center", color=col, fontsize=7.2, fontweight="bold", zorder=4)

    # Causal Prdm1-KO bridge pill between WM and MZL
    rbox(26.8, 63.4, 37.6, 3.0, fc=TEAL_BG, ec=TEAL, lw=1.3, r=0.8, zorder=7)
    ax.text(45.6, 64.9, "CAUSAL PROOF: Myd88-L252P Prdm1/Blimp1 KO Flips Homing & Reverses 13/20 Lymphoid Drugs",
            ha="center", va="center", color=TEAL, fontsize=7.3, fontweight="bold", zorder=8)

    # Bus lines Col 1 -> Col 2
    ax.plot([22.8, 24.3], [75.0, 75.0], color=NAVY_LN, lw=2.0, zorder=5)
    ax.plot([24.3, 24.3], [20.5, 75.0], color=SLATE, lw=1.9, zorder=5)
    for yy_b, col_b in [(75.0, PURPLE), (55.8, BLUE), (39.2, GREEN), (20.5, AMBER)]:
        arrow(24.2, yy_b, 25.8, yy_b, color=col_b, lw=2.1, ms=11)

    # Column 3: 3 Translational Output Cards (Drug Atlas, 15-Gene 3-Class, Pan-Lymphoma Survival)
    rbox(68.0, 60.8, 30.2, 22.2, fc="#FFFFFF", ec=PURPLE, lw=1.8)
    rbox(68.9, 78.6, 28.4, 3.5, fc=PURPLE_HL, ec=PURPLE, lw=1.0, r=0.8, zorder=3)
    ax.text(83.1, 80.35, "LINEAGE-COUPLED DRUG VULNERABILITIES", ha="center", va="center", color=PURPLE, fontsize=8.4, fontweight="bold", zorder=4)
    for yy_t, txt, c_t, b_t in [
        (75.8, "• WM (PACE Ex Vivo): ER-UPR, HSP90, BTK, MDM2", DARK, True),
        (73.4, "  PC-like subclone shifts to Lenalidomide & mTORi", SLATE, False),
        (70.6, "• MZL: PIK3CD CRISPR, Idelalisib & BTK + BCL2", DARK, True),
        (68.2, "• MYD88+ CLL: Gains CHK1/LYN, keeps Venetoclax", DARK, True),
        (65.6, "• MCD-DLBCL: WEE1/CHK1, Navitoclax & ViPOR", DARK, True),
        (63.1, "  Unique homing drug variance uB = 2.0–3.6%", TEAL, True),
    ]:
        ax.text(69.3, yy_t, txt, ha="left", va="center", color=c_t, fontsize=7.6, fontweight=("bold" if b_t else "normal"), zorder=4)

    rbox(68.0, 38.6, 30.2, 20.2, fc="#FFFFFF", ec=BLUE, lw=1.8)
    rbox(68.9, 54.4, 28.4, 3.5, fc=BLUE_HL, ec=BLUE, lw=1.0, r=0.8, zorder=3)
    ax.text(83.1, 56.15, "15-GENE ZERO-HOMING 3-CLASS MODEL", ha="center", va="center", color=BLUE, fontsize=8.4, fontweight="bold", zorder=4)
    for yy_t, txt, c_t, b_t in [
        (51.7, "Site-Agnostic WM vs MZL/MALT vs CLL (4 Platforms):", BLUE, True),
        (49.2, "• NanoString Zero-Batch CV (n=129): AUC = 1.000", DARK, True),
        (46.8, "• 7 Held-Out GPL570 Studies (n=598): AUC = 0.985", DARK, True),
        (44.4, "• 3 Bulk RNA-seq Cohorts (n=273): AUC = 0.978", DARK, True),
        (42.0, "  0/136 CLL→WM; 100% MYD88+ CLL & MALT 4a", TEAL, True),
        (39.9, "• 17 Single-Cell Pseudobulks: Macro-AUC = 0.883", SLATE, False),
    ]:
        ax.text(69.3, yy_t, txt, ha="left", va="center", color=c_t, fontsize=7.6, fontweight=("bold" if b_t else "normal"), zorder=4)

    rbox(68.0, 11.8, 30.2, 24.8, fc="#FFFFFF", ec=TEAL, lw=1.8)
    rbox(68.9, 32.2, 28.4, 3.5, fc=TEAL_BG, ec=TEAL, lw=1.0, r=0.8, zorder=3)
    ax.text(83.1, 33.95, "PAN-LYMPHOMA PROGNOSIS (n = 1,283)", ha="center", va="center", color=TEAL, fontsize=8.4, fontweight="bold", zorder=4)
    for yy_t, txt, c_t, b_t in [
        (29.5, "7 Survival Cohorts (n=1,167) + 2 WM Axis (n=116):", TEAL, True),
        (27.0, "• Locked Axis (0 surv fit): PACE CLL OS Adj HR=0.50", DARK, True),
        (24.7, "  (p=0.0074, ΔC=+0.044); GSE39671 Adj HR=0.76", SLATE, False),
        (22.2, "• Schmitz DLBCL P_MZL: Adj HR=0.76/0.75 (p≤0.025)", DARK, True),
        (19.8, "• EBF1 3-Cohort DLBCL Meta: HR=0.71 (I²=0%, p=7e-9)", DARK, True),
        (17.4, "• MALT PFS (+Stage/Fusion): PKM/TOP2A C→0.84–0.88", DARK, True),
        (14.9, "• CD19+ PACE PRS → GSE22762 OS Adj HR=1.76", DARK, True),
        (13.0, "  Resolves PBMC myeloid-dilution confounding", CRIMSON, True),
    ]:
        ax.text(69.3, yy_t, txt, ha="left", va="center", color=c_t, fontsize=7.4, fontweight=("bold" if b_t else "normal"), zorder=4)

    for yy_a, col_a in [(72.0, PURPLE), (49.0, BLUE), (24.0, TEAL)]:
        arrow(65.4, yy_a, 67.8, yy_a, color=col_a, lw=2.2, ms=12)

    # Bottom conclusion strip
    rbox(1.5, 2.0, 97.0, 7.6, fc=GRAY_BG, ec=GRAY_LN, lw=1.2, r=1.0)
    ax.text(3.0, 6.8, "TAKE-HOME:", ha="left", va="center", color=DARK, fontsize=9.0, fontweight="bold", zorder=3)
    ax.text(12.2, 6.8, "MYD88 L265P supplies a conserved canonical NF-κB/BCL2 trunk, while epigenetic COO & PAX5/BACH2–PRDM1/XBP1 differentiation switches",
            ha="left", va="center", color=DARK, fontsize=8.8, zorder=3)
    ax.text(12.2, 4.0, "control global signaling, downstream homing, drug vulnerabilities, and a 15-gene site-agnostic diagnostic-prognostic axis across B-NHL.",
            ha="left", va="center", color=SLATE, fontsize=8.6, zorder=3)
    ax.text(97.2, 3.6, "Graphical Abstract | Genome Medicine", ha="right", va="center", color=MUTED, fontsize=7.8, style="italic", zorder=3)

    for target_dir, stem in [(FIG_OUT, "Graphical_Abstract_WP1_WP8"), (FIG_PUB, "Graphical_Abstract")]:
        pdf_p = target_dir / f"{stem}.pdf"
        png_p = target_dir / f"{stem}.png"
        fig.savefig(pdf_p, dpi=300, facecolor="#FFFFFF")
        fig.savefig(png_p, dpi=300, facecolor="#FFFFFF")
    plt.close(fig)
    print(f"  Saved WP1-WP8 Clean Graphical Abstract -> {(FIG_OUT / 'Graphical_Abstract_WP1_WP8.png').relative_to(ROOT)} & figures_pub/Graphical_Abstract.*")


# ---------------------------------------------------------------------------
# 4. Automated Zero-Defect QC Audit Gate (submission-package-qc.md)
# ---------------------------------------------------------------------------
def run_full_qc_gate(md_path: Path, docx_paths: list[Path], xlsx_path: Path, expected_tids: list[str]):
    print("\n=== AUTOMATED ZERO-DEFECT QC AUDIT GATE (Genome Medicine Route B) ===")
    md = md_path.read_text(encoding="utf-8")

    # 1. Abstract word count <= 350
    abs_m = re.search(r"# Abstract(.*?)\*\*Keywords:\*\*", md, re.S)
    assert abs_m, "Abstract block not found"
    abs_clean = re.sub(r"##\s+(Background|Methods|Results|Conclusions)", "", abs_m.group(1))
    abs_words = len(re.findall(r"\S+", re.sub(r"[`*_#\[\]]", "", abs_clean)))
    print(f"  [1] Structured Abstract word count: {abs_words} words (Genome Medicine limit <= 350)")
    assert abs_words <= 350, f"Abstract too long: {abs_words}"

    # 2. Main text IMRaD word count (informational)
    body_m = re.search(r"(# Background.*?)# Declarations", md, re.S)
    body_words = len(re.findall(r"\S+", re.sub(r"[`*_#\[\]]", "", body_m.group(1)))) if body_m else 0
    print(f"  [2] Main Text (Background+Methods+Results+Discussion+Conclusions): {body_words} words")

    # 3. 52/52 references bidirectional match
    pre_refs = md.split("# References", 1)[0]
    refs_sec = md.split("# References", 1)[1].split("# Main Tables", 1)[0]
    ref_nums_listed = sorted(int(x) for x in re.findall(r"^(\d+)\.\s+", refs_sec, re.M))
    cited_nums = set()
    for grp in re.findall(r"\[(\d+(?:[–-]\d+)?(?:,\s*\d+(?:[–-]\d+)?)*)\]", pre_refs):
        for part in grp.split(","):
            part = part.strip()
            if "–" in part or "-" in part:
                a, b = re.split(r"[–-]", part)
                cited_nums.update(range(int(a), int(b) + 1))
            else:
                cited_nums.add(int(part))
    missing_refs = [n for n in ref_nums_listed if n not in cited_nums]
    extra_refs = sorted(n for n in cited_nums if n not in ref_nums_listed)
    print(f"  [3] References bidirectional match: listed={len(ref_nums_listed)}, cited={len(cited_nums & set(ref_nums_listed))}/{len(ref_nums_listed)} (missing={missing_refs}, extra={extra_refs})")
    assert not missing_refs and not extra_refs and ref_nums_listed == list(range(1, 53))

    # 4. Main Tables (1-3), Figures (1-10), Additional files (1-2), and ALL 45 Supplementary Tables (S1-S15I)
    missing_main = [x for x in ["Table 1", "Table 2", "Table 3", "Additional file 1", "Additional file 2"] + [f"Figure {i}" for i in range(1, 11)] if x not in pre_refs]
    print(f"  [4] Main Tables (1-3), Figures (1-10), Additional files (1-2) cited in body: missing={missing_main}")
    assert not missing_main

    # Expand compact ranges like "Table S13B–D" or check exact explicit mentions in body
    # Strict policy: verify EVERY individual Supplementary Table ID appears explicitly in body OR expand only after verifying!
    # We enforce STRICT explicit mention of every individual Table S1..S15I in body (no range hiding)!
    missing_st = []
    for tid in expected_tids:
        # e.g. "Table S13B" or "S13B" inside "Tables S13A–S13D" -> enforce exact "S..." code presence in body!
        code = tid.replace("Table ", "")
        if not re.search(rf"\b{re.escape(code)}\b", pre_refs):
            missing_st.append(tid)
    print(f"  [5] All 45 Supplementary Tables explicitly named in main text: {len(expected_tids)-len(missing_st)}/{len(expected_tids)} (missing={missing_st})")
    assert not missing_st, f"Not explicitly named in main text: {missing_st}"

    # 5. DOCX XML audit across ALL generated DOCX files (vanish=0, white=0)
    W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
    for dp in docx_paths:
        vanish, white = 0, 0
        with zipfile.ZipFile(dp) as z:
            for name in z.namelist():
                if not name.startswith("word/") or not name.endswith(".xml"):
                    continue
                try:
                    tree = etree.fromstring(z.read(name))
                except Exception:
                    continue
                for r in tree.iter(f"{W}r"):
                    rpr = r.find(f"{W}rPr")
                    if rpr is None:
                        continue
                    if rpr.find(f"{W}vanish") is not None:
                        vanish += 1
                    col = rpr.find(f"{W}color")
                    if col is not None and (col.get(f"{W}val") or "").upper() in ("FFFFFF", "FFF", "FEFEFE", "FDFDFD"):
                        white += 1
        print(f"  [6] DOCX {dp.name}: vanish={vanish}, white_text={white}")
        assert vanish == 0 and white == 0

    # 6. XLSX audit (hidden=0, white=0, all titles non-empty)
    wb = openpyxl.load_workbook(xlsx_path, data_only=False)
    hidden_sh = [ws.title for ws in wb.worksheets if ws.sheet_state != "visible"]
    hidden_rc = 0
    white_cells = 0
    untitled = []
    for ws in wb.worksheets:
        if not ws["A1"].value:
            untitled.append(ws.title)
        hidden_rc += sum(1 for rd in ws.row_dimensions.values() if rd.hidden)
        hidden_rc += sum(1 for cd in ws.column_dimensions.values() if cd.hidden)
        for row in ws.iter_rows():
            for c in row:
                if c.value is not None and c.font and c.font.color and c.font.color.type == "rgb":
                    if (c.font.color.rgb or "").upper().endswith("FFFFFF"):
                        white_cells += 1
    wb.close()
    print(f"  [7] XLSX {xlsx_path.name}: sheets=46, hidden_sheets={len(hidden_sh)}, hidden_rc={hidden_rc}, white_cells={white_cells}, untitled={untitled}")
    assert not hidden_sh and hidden_rc == 0 and white_cells == 0 and not untitled

    # 7. GA source check (zero white/light ax.text)
    ga_fn = Path(__file__).read_text(encoding="utf-8").split("def copy_figures_and_build_ga")[1].split("def run_full_qc_gate")[0]
    bad_ga = re.findall(r"ax\.text\([^)]*color\s*=\s*['\"]#(?:FFF|D6E|FAD)", ga_fn, re.I)
    print(f"  [8] WP1-WP8 Graphical Abstract white/light ax.text: {len(bad_ga)}")
    assert not bad_ga

    print("  >>> ALL GENOME MEDICINE ROUTE B ZERO-DEFECT QC CHECKS PASSED! <<<")


if __name__ == "__main__":
    print("=== Building Genome Medicine Route B (WP1-WP8) Submission Package ===")
    md_main = OUT_DIR / "Manuscript_Genome_Medicine.md"
    md_cov  = OUT_DIR / "Cover_Letter_Genome_Medicine.md"
    md_af1  = OUT_DIR / "Additional_File_1_Supplementary_Methods_and_Legends.md"

    docx_main = OUT_DIR / "Manuscript_Genome_Medicine.docx"
    docx_cov  = OUT_DIR / "Cover_Letter_Genome_Medicine.docx"
    docx_af1  = OUT_DIR / "Additional_File_1_Supplementary_Methods_and_Legends.docx"

    md_to_clean_docx(md_main, docx_main, page_break_sections=["Abstract", "Background", "Declarations", "References", "Main Tables", "Figure Legends", "Additional Files"])
    md_to_clean_docx(md_cov, docx_cov)
    md_to_clean_docx(md_af1, docx_af1, page_break_sections=["Supplementary Methods", "Legends for Supplementary Tables"])

    xlsx_path, meta_list = build_supplementary_xlsx()
    copy_figures_and_build_ga()

    run_full_qc_gate(md_main, [docx_main, docx_cov, docx_af1], xlsx_path, [m[0] for m in meta_list])
