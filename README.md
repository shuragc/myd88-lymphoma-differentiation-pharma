# Master Differentiation Switches—Not Homing Receptors—Decouple Driver Pathways and Drug Vulnerabilities Across *MYD88*-Driven WM, MZL, and MCD-DLBCL

<!-- gh-zenodo-doi-badge:start -->
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25154584.svg)](https://doi.org/10.5281/zenodo.25154584)
<!-- gh-zenodo-doi-badge:end -->


Official reproducible analysis pipeline, curated 5-module gene ontology, summary statistical tables, and publication figure scripts accompanying the *HemaSphere* manuscript:

> **Master Differentiation Switches—Not Homing Receptors—Decouple Driver Pathways and Drug Vulnerabilities Across *MYD88*-Driven Waldenström Macroglobulinemia, Marginal Zone Lymphoma, and MCD-DLBCL**  
> **Authors:** Chao Guo\*, Ya-yue Gao, Qian-qian Ju, Min Wang, Zi-xian Liu, Yuan Huang, Li-ling Huang, Yu Qiu, Jing-ya Wang, Yang Li, Chun-xia Zhang, Ming Gong, Zhen-ling Li  
> **Affiliation:** Department of Hematology, China-Japan Friendship Hospital, Beijing, China  
> **Correspondence:** `guochao@cjfh.org.cn` | **ORCID:** [0000-0003-3729-4594](https://orcid.org/0000-0003-3729-4594)

---

## Graphical Abstract

![Graphical Abstract](figures/Graphical_Abstract.png)

---

## Key Biological & Translational Findings

1. **Conserved *MYD88* Survival Core vs Divergent Upstream Wiring:** Formal Two One-Sided Tests (TOST) establish statistical equivalence on canonical NF-κB (`A2a`, *p*_TOST = 0.048) between sorted WM CD19+ and *MYD88*-high MZL, and on Myddosome (`A1`, *p*_TOST = 0.025) and anti-apoptotic survival (`A3`, *p*_TOST = 0.022) between WM and MCD-DLBCL—whereas WM maintains p53/JAK-STAT with suppressed PI3K/MAPK, MZL activates BCR–PI3Kδ/MAPK, and MCD-DLBCL unleashes *MYC*/*E2F* proliferation with p53 collapse and somatic *PRDM1* arrest.
2. **Falsification of Independent Homing-Receptor Dominance:** Across six multi-platform cohorts (NanoString, Affymetrix GPL570, *Myd88* L252P mice, human clonal scRNA-seq, Harmony 3′/5′-aligned scRNA-seq, and Affymetrix Triad), homing receptors explain **<1.5% unique variance** (0.14%–1.4%), fail all 7 expression-matched permutation nulls (*p* = 0.14–1.00), exhibit **zero cell-intrinsic CRISPR survival essentiality** (0/11 receptors in Project Score2), and show no PFS association.
3. **Four-Layer Causal Proof (`PAX5`/`BACH2` vs `PRDM1`/`XBP1` → Homing & Drug Response):** Direct genetic deletion of *Prdm1*/*Blimp1* on the identical *Myd88* L252P mutation and salivary gland organ (`GSE292177`) flips homing back to the MZL pole and causally reverses **13/20 core lymphoid drugs**.
4. **Cross-Lineage Symmetry & 9-Gene Homing-Independent Classifier:** Achieves external GPL570 **AUC = 0.957** and cross-platform RNA-seq **AUC = 0.799**, mapping **WM ↔ MCD** versus **MZL ↔ BN2** across 409 WES-genotyped DLBCLs (*p* = 2.56×10⁻⁵).
5. **Four-Tier Hematology Pharmacogenomics (WP7):** Anchored in real primary human 64-drug ex vivo screens (`BloodCancerMultiOmics2017` PACE), Project Score2 CRISPR dependencies, four *MYD88*-mutant perturbation/resistance cohorts (including zanubrutinib and BTK PROTAC `BGB-16673` in `Karpas-1718`), and strictly Hematopoietic/Lymphoid-trained (194 cell lines) Ridge transfer. Within single *MYD88* L265P+ WM clones (5/5 patients), plasmacytic maturation reduces ibrutinib/venetoclax sensitivity while shifting vulnerability toward lenalidomide (*p* = 0.033) and mTOR inhibition.

---

## Repository Structure

```text
├── config/
│   └── five_module_genes.json          # Curated 5-module, 16-submodule & 50 strict homing receptor ontology
├── scripts/
│   ├── 00_sra_myd88_cxcr4_genotyper_pipeline.py   # Zero-disk streaming SRA MYD88/CXCR4 genotyper
│   ├── 01_parse_geo_metadata.py ... 04_*          # Public metadata parsing & data acquisition
│   ├── 05_analyze_gse183030_nanostring.py         # Layer 1: Zero-batch NanoString DiD & homing ablation
│   ├── 06_analyze_bulk_wm_vs_malt.py              # Layer 2: Multi-organ bulk RNA-seq DiD & PROGENy
│   ├── 07_*                                       # Epigenetic methylation (GSE237299), CollecTRI TF & same-organ control
│   ├── 08_*                                       # Layer 3: GPL570 meta-cohort, TOST, 32 paired WM & 9-gene LASSO
│   ├── 09_*                                       # Layers 5–6: Human & mouse pure clonal scRNA-seq decoupling
│   ├── 10a_* / 10b_analyze_mcd_dlbcl_triad.py     # Layer 7: MCD-DLBCL triad, PRDM1-MUT natural KO & survival
│   ├── 11a_* / 11b_reviewer_sensitivity_analyses.py # n=4 LPL mouse replicates, pseudobulk, Harmony 3'/5', Blom Rank-Z
│   ├── 12_generate_publication_figures.py         # Publication Figures 1–6
│   ├── 13* / 14*                                  # Layer 8 (WP7): PACE ex vivo, CRISPR, GEO drug cohorts, Lymphoid Ridge & Figure 7
│   ├── 15*                                        # PubMed AMA reference audit & manuscript builder
│   └── 16a_* / 16b_generate_graphical_abstract.py # Supplementary Information & Graphical Abstract generator
├── results/
│   ├── Table1_Master_Cohort_CONSORT.csv           # Master cohort & genotype provenance table
│   ├── sensitivity_checks/                        # Patient-level pseudobulk, Harmony 3'/5', Blom Rank-Z invariance
│   ├── wp2_drivers/                               # Submodule TOST, PROGENy, CollecTRI results
│   ├── wp3_homing/                                # Ablation, residualization, 3-way VarPart, LASSO & PFS
│   ├── wp4_methylation/                           # GSE237299 EPIC methylation classification
│   ├── wp4_singlecell/                            # Pure human clonal & mouse n=4/Blimp1-KO single-cell statistics
│   ├── wp6_mcd_dlbcl/                             # MCD triad TOST, PRDM1-MUT KO, dual-axis projection
│   └── wp7_pharma/                                # 4-tier hematology pharmacogenomics statistics
├── supplementary/
│   └── Supplementary_Tables_S1_to_S10.xlsx        # Complete 22-sheet machine-readable Supplementary Tables S1–S10
├── figures/
│   ├── Graphical_Abstract.png
│   └── Figure_1.png ... Figure_7.png              # 300 DPI publication main figures
├── requirements.txt
├── CITATION.cff
├── .zenodo.json
└── LICENSE
```

---

## Public Datasets Analyzed (All Open-Access Accessions)

| Layer | Accessions / Sources | Platform |
| :--- | :--- | :--- |
| **1** | `GSE183030` | NanoString nCounter (*n* = 356) |
| **2** | `GSE232994`, Zenodo `19388891`, `GSE276421`, `GSE171059` | Full-Transcriptome Bulk RNA-seq (*n* = 221) |
| **3** | `GSE171739`, `GSE9656`, `GSE25638`, `GSE35348`, `GSE13314`, `GSE39577`, `GSE146814` | Affymetrix HG-U133 Plus 2.0 (*n* = 355) |
| **4** | `GSE237299` | Illumina EPIC DNA Methylation (*n* = 28) |
| **5** | `GSE292177` | Mouse *Myd88* L252P & *Blimp1*-KO 10x scRNA-seq (13,979 pure B cells) |
| **6** | `GSE235723` (*HemaSphere* 2024), `GSE227833` | Human WM & paired SMZL clonal scRNA-seq (28,644 pure B cells) |
| **7** | Schmitz (*NEJM* 2018; NCI GDC/Getz Lab), Chapuy `GSE98588` | WES-genotyped DLBCL RNA-seq (*n* = 409) & Affymetrix (*n* = 125) |
| **8** | Bioconductor `BloodCancerMultiOmics2017` (PACE), Sanger GDSC1/2 + Project Score2, `GSE312595`, `GSE63029`, `GSE173984`, `GSE93156` | Primary 64-drug ex vivo screen (*n* = 249), CRISPR (32 lymphoid lines), 194 GDSC heme lines, 4 *MYD88*+ drug cohorts |

---

## Reproducibility Quick Start

```bash
python -m venv .venv
# Activate environment, then install dependencies:
pip install -r requirements.txt

# 1. Regenerate all main figures directly from included summary results/tables:
python scripts/12_generate_publication_figures.py
python scripts/14e_generate_figure7_pharmacogenomics.py
python scripts/16b_generate_graphical_abstract.py

# 2. Full end-to-end pipeline from public GEO/GDSC/PACE downloads:
# Run scripts sequentially from 01_parse_geo_metadata.py through 14d_fix_mouse_4rep_drugshift.py.
```

---

## License & Citation

Released under the [MIT License](LICENSE). Please cite the accompanying *HemaSphere* manuscript and Zenodo software archive (see `CITATION.cff`).
