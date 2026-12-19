# Master Differentiation Switches—Not Homing Receptors—Govern Signaling Wiring, Drug Vulnerabilities, and Pan-Lymphoma Prognosis Across *MYD88*-Driven and Related B-Cell Neoplasms

<!-- gh-zenodo-doi-badge:start -->
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25407939.svg)](https://doi.org/10.5281/zenodo.25407939)
<!-- gh-zenodo-doi-badge:end -->

Official reproducible 11-layer multi-omics analysis pipeline, curated 5-module gene ontology, summary statistical tables, and publication figure scripts accompanying the *Genome Medicine* Research manuscript (Release `v1.1.0`):

> **Master Differentiation Switches—Not Homing Receptors—Govern Signaling Wiring, Drug Vulnerabilities, and Pan-Lymphoma Prognosis Across *MYD88*-Driven and Related B-Cell Neoplasms**  
> **Authors:** Chao Guo\* (`guochao@cjfh.org.cn`, ORCID: [0000-0003-3729-4594](https://orcid.org/0000-0003-3729-4594)), Ya-yue Gao (`gaoyayue19@163.com`), Zhen-ling Li (`lizhenling03@163.com`)  
> **Affiliation:** Department of Hematology, China-Japan Friendship Hospital, Beijing, China  
> **Correspondence:** `guochao@cjfh.org.cn`

---

## Graphical Abstract

![Graphical Abstract](figures/Graphical_Abstract.png)

---

## What's New in Release `v1.1.0`
- **Full 11-Layer Integration (WP1–WP8, Figures 1–10):** Adds 2×2 factorial *Entity × MYD88* decoupling (`WM × M-CLL` and `CLL × DLBCL`), *MYD88*-WT MALT Sub-arm 4a/4b stratification (*BIRC3*::*MALT1* / *TNFAIP3*), CLL same-compartment orthogonal anchoring (including PACE 450K methylomes and `GSE111014` paired human *in vivo* ibrutinib scRNA-seq), the **15-gene zero-homing 3-class diagnostic classifier (WM vs MZL/MALT vs CLL)**, and **pan-lymphoma clinical survival validation across 7 survival + 2 WM progression cohorts (*n* = 1,283)** with PBMC myeloid-dilution purity auditing.
- **100% Portable Relative Paths:** Removed all host-specific absolute paths across every Python and R script (`Path(__file__).resolve().parent.parent`).
- **Complete Environment Specification:** Added `rdata`, `h5py`, `igraph`, `leidenalg`, `umap-learn`, and `pillow` to `requirements.txt`.
- **Expanded Machine-Readable Supplementary Tables:** Upgraded to 46-sheet `Additional_File_2_Supplementary_Tables_S1_to_S15.xlsx` (45 structured data tables `S1`–`S15I`).

---

## Key Biological & Translational Findings

1. **Conserved *MYD88* Survival Trunk vs Epigenetic Cell-of-Origin Dominance:** Formal TOST equivalence establishes conserved canonical NF-κB (`A2a`) and *BCL2*/*PIM1* (`A3`) survival across WM, *MYD88*-high MZL, *MALT1*-rearranged MALT, and MCD-DLBCL. In Type-III 2×2 factorial models, entity/cell-of-origin marginal variance exceeds *MYD88* genotype by **6.2–21-fold** (and **24-fold** in PACE 450K DNA methylomes: `IGHV` 12.14% vs *MYD88* 0.51%).
2. **Refutation of Independent Homing-Receptor Dominance & 4-Layer Causal Proof:** Across bulk, single-cell, Harmony-aligned, and same-compartment CLL cohorts, unique homing variance stays **<1.5%–3.3%**, homing ablation preserves classification (AUC 0.968–1.000), and all 11 homing receptors show zero 2D CRISPR essentiality. Deleting *Prdm1*/*Blimp1* in *Myd88* L252P mice (`GSE292177`) flips homing back to MZL and causally reverses **13/20 core lymphoid drugs**.
3. **Four-Tier Hematology Pharmacogenomics:** Anchored in primary human 64-drug *ex vivo* screens (`BloodCancerMultiOmics2017` PACE, *n* = 249), Project Score2 CRISPR dependencies, 4 *MYD88*+ drug perturbation cohorts, *in vivo* ibrutinib CLL scRNA-seq (`GSE111014`), and 194 pure hematopoietic/lymphoid GDSC lines. Within single *MYD88* L265P+ WM clones (5/5 patients), plasmacytic maturation reduces BTK/PI3Kδ/BCL2 sensitivity while opening vulnerability to ER-stress/HSP90/proteasome, mTOR, and lenalidomide targeting.
4. **Site-Agnostic 15-Gene Zero-Homing 3-Class Classifier & Pan-Lymphoma Prognosis (*n* = 1,283):** Achieves Macro-AUC **1.0000** (NanoString CV, *n* = 129), **0.9854** (7 held-out GPL570 studies, *n* = 598), **0.9784** (3 bulk RNA-seq cohorts, *n* = 273; 0/136 CLL miscalled as WM), and **0.8825** (17 single-cell pseudobulks). Without survival overfitting, its locked diagnostic axis independently predicts survival across CLL (PACE OS adjusted HR = 0.50, *p* = 0.0074) and DLBCL (Schmitz PFS/OS adjusted HR = 0.76/0.75, *p* ≤ 0.025), *EBF1* protects uniformly in 3-cohort DLBCL meta-analysis (HR = 0.71, *I*² = 0%, *p* = 6.9×10⁻⁹), *PKM*/*TOP2A* boost MALT PFS C-index from 0.717 to 0.844–0.875, and CD19+-purified PACE PRS resolves PBMC myeloid-dilution confounding (`GSE22762` OS adjusted HR = 1.76, *p* = 0.0091).

---

## Repository Structure

```text
├── config/
│   └── five_module_genes.json          # Curated 5-module, 16-submodule & 50 strict homing receptor ontology
├── scripts/
│   ├── 00_sra_myd88_cxcr4_genotyper_pipeline.py   # Zero-disk streaming SRA MYD88/CXCR4 genotyper
│   ├── 01_parse_geo_metadata.py ... 11b_*         # Layers 1–7: Bulk, Methylation, scRNA-seq, MCD-DLBCL & Sensitivity Checks
│   ├── 12_generate_publication_figures.py         # Publication Figures 1–6
│   ├── 13* / 14*                                  # Layer 8 (WP7): 4-tier hematology pharmacogenomics & Figure 7
│   ├── 15a_extract_pace_rnaseq_and_meth.R         # Layer 9: PACE RNA-seq & 450K methylome extraction
│   ├── 15b* ... 15g_generate_publication_figures_wp8.py  # Layer 10 (WP8): 2x2 factorial, MALT 4a/4b, CLL anchor, 15G 3-class & Figs 8–9
│   ├── 16a* / 16b_generate_figure10_prognostics.py       # Layer 11 (WP8): 7+2 cohort pan-lymphoma prognosis (n=1,283) & Figure 10
│   └── 18_build_genome_medicine_package.py        # Reproducible manuscript, Additional Files & zero-defect QC builder
├── results/
│   ├── Table1_Master_Cohort_CONSORT.csv
│   ├── sensitivity_checks/, wp2_drivers/, wp3_homing/, wp4_methylation/, wp4_singlecell/, wp6_mcd_dlbcl/, wp7_pharma/
│   ├── wp8_factorial_cll/                         # 2x2 factorial, MALT 4a/4b, CLL anchor, 15G 3-class & in vivo ibrutinib
│   └── wp8_prognosis/                             # 7+2 cohort survival, meta-Cox, bidirectional PRS & PBMC purity audit
├── supplementary/
│   └── Additional_File_2_Supplementary_Tables_S1_to_S15.xlsx  # 46-sheet workbook (Tables S1–S15I)
├── figures/
│   ├── Graphical_Abstract.png
│   └── Figure_1.png ... Figure_10.png             # 300 DPI publication main figures
├── requirements.txt
├── CITATION.cff
├── .zenodo.json
└── LICENSE
```

---

## Reproducibility Quick Start

```bash
python -m venv .venv
# Activate environment, then install dependencies:
pip install -r requirements.txt

# Regenerate all 10 publication figures directly from included summary results:
python scripts/12_generate_publication_figures.py
python scripts/14e_generate_figure7_pharmacogenomics.py
python scripts/15g_generate_publication_figures_wp8.py
python scripts/16b_generate_figure10_prognostics.py
```

---

## License & Citation

Released under the [MIT License](LICENSE). Please cite the accompanying *Genome Medicine* manuscript and Zenodo software archive (see `CITATION.cff`).
