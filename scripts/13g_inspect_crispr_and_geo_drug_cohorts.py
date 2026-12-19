"""
Step 13g: Inspect contents of CMP_Project_Score2_fitness_scores.zip, BloodCancerMultiOmics2017 exprTreat,
and sample annotations of all 6 GEO drug-perturbation/resistance cohorts.
"""
from pathlib import Path
import gzip
import os
import zipfile
import warnings
import pandas as pd
import rdata

warnings.filterwarnings("ignore")
PROJ = str(Path(__file__).resolve().parent.parent)
DIR  = os.path.join(PROJ, "data", "wp7_pharma")

print("=== 1. CMP_Project_Score2_fitness_scores.zip contents ===")
with zipfile.ZipFile(os.path.join(DIR, "CMP_Project_Score2_fitness_scores.zip")) as zf:
    for info in zf.infolist():
        print(f"  {info.filename:65s} {info.file_size/1e6:7.2f} MB")

print("\n=== 2. BloodCancerMultiOmics2017 exprTreat phenoData & featureData ===")
et = rdata.read_rda(os.path.join(DIR, "BloodCancerMultiOmics2017", "data", "exprTreat.RData"))["exprTreat"]
pdat = et.phenoData.data
fdat = et.featureData.data
print("exprTreat phenoData shape:", pdat.shape, "cols:", list(pdat.columns))
print(pdat.head(15).to_string())
print("exprTreat featureData cols:", list(fdat.columns))
print(fdat.head(5).to_string())

print("\n=== 3. GEO Drug-Perturbation / Resistance Cohorts Metadata ===")
def parse_geo_meta(path):
    meta = {}
    with gzip.open(path, "rt", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if line.startswith("!Sample_title"):
                meta["title"] = [x.strip('"') for x in line.rstrip("\n").split("\t")[1:]]
            elif line.startswith("!Sample_geo_accession"):
                meta["gsm"] = [x.strip('"') for x in line.rstrip("\n").split("\t")[1:]]
            elif line.startswith("!Sample_platform_id"):
                meta["gpl"] = [x.strip('"') for x in line.rstrip("\n").split("\t")[1:]]
            elif line.startswith("!Sample_characteristics_ch1"):
                meta.setdefault("char", []).append([x.strip('"') for x in line.rstrip("\n").split("\t")[1:]])
            elif line.startswith("!series_matrix_table_begin"):
                break
    return meta

for gse in ["GSE312595", "GSE173984", "GSE93156", "GSE138126", "GSE93985", "GSE63029"]:
    p = os.path.join(DIR, f"{gse}_series_matrix.txt.gz")
    m = parse_geo_meta(p)
    gpl = list(set(m.get("gpl", [])))
    titles = m.get("title", [])
    print(f"\n--- {gse} (n={len(titles)}, GPL={gpl}) ---")
    for i, t in enumerate(titles[:20]):
        c0 = m["char"][0][i] if m.get("char") and len(m["char"][0]) > i else ""
        c1 = m["char"][1][i] if m.get("char") and len(m["char"]) > 1 and len(m["char"][1]) > i else ""
        print(f"  {m['gsm'][i]} | {t[:55]:55s} | {c0[:35]} | {c1[:35]}")

print("\n--- First lines of supplemental count/lcpm tables ---")
for fn in ["GSE312595_rsem.merged.gene_counts.tsv.gz", "GSE173984_K1718_Normalized_lcpm.txt.gz", "GSE93156_TMD8_Idela_RNASeq_log2CPM.txt.gz"]:
    with gzip.open(os.path.join(DIR, fn), "rt", encoding="utf-8", errors="ignore") as f:
        print(f"\n  {fn}:")
        for _ in range(3):
            print("   ", f.readline().rstrip()[:140])
