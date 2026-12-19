"""
Step 13c: Download verified hematologic pharmacogenomics & drug-perturbation datasets into data/wp7_pharma/:
  1. Primary Human Ex Vivo Drug Screen: Bioconductor BloodCancerMultiOmics2017 (Dietrich JCI 2018)
  2. Sanger GDSC1 & GDSC2 Release 8.5 + Cell Model Passports metadata, mutations, RNA-seq, Project Score2 CRISPR
  3. Real MYD88-mutant MZL / ABC-DLBCL GEO drug-perturbation & resistance cohorts:
     - GSE312595 (MZL dual BTK + BCL2 targeting)
     - GSE173984 (Karpas-1718 MYD88+ SMZL parental vs Idelalisib-resistant)
     - GSE93156  (TMD8 MYD88+CD79B+ ABC-DLBCL parental vs Idelalisib-resistant)
     - GSE138126 (ABC-DLBCL Ibrutinib resistance)
     - GSE93985  (TMD8 parental vs Ibrutinib-resistant)
     - GSE63029  (MYD88+ lymphoma IRAK4 inhibitor)
"""
from pathlib import Path
import os
import requests

PROJ = str(Path(__file__).resolve().parent.parent)
OUT  = os.path.join(PROJ, "data", "wp7_pharma")
os.makedirs(OUT, exist_ok=True)

s = requests.Session()
s.headers.update({"User-Agent": "Mozilla/5.0"})

FILES = [
    # 1. Primary Human Blood Cancer Ex Vivo Drug Screen (Dietrich JCI 2018)
    ("BloodCancerMultiOmics2017_1.34.0.tar.gz",
     "https://bioconductor.org/packages/3.24/data/experiment/src/contrib/BloodCancerMultiOmics2017_1.34.0.tar.gz"),

    # 2. Sanger GDSC1/2 + CMP metadata, driver mutations, RNA-seq, CRISPR
    ("GDSC2_fitted_dose_response_27Oct23.xlsx",
     "https://cog.sanger.ac.uk/cancerrxgene/GDSC_release8.5/GDSC2_fitted_dose_response_27Oct23.xlsx"),
    ("GDSC1_fitted_dose_response_27Oct23.xlsx",
     "https://cog.sanger.ac.uk/cancerrxgene/GDSC_release8.5/GDSC1_fitted_dose_response_27Oct23.xlsx"),
    ("screened_compounds_rel_8.5.csv",
     "https://cog.sanger.ac.uk/cancerrxgene/GDSC_release8.5/screened_compounds_rel_8.5.csv"),
    ("Cell_Lines_Details.xlsx",
     "https://cog.sanger.ac.uk/cancerrxgene/GDSC_release8.5/Cell_Lines_Details.xlsx"),
    ("CMP_model_list_latest.csv.gz",
     "https://cog.sanger.ac.uk/cmp/download/model_list_latest.csv.gz"),
    ("CMP_driver_mutations_latest.csv",
     "https://cog.sanger.ac.uk/cmp/download/driver_mutations_latest.csv"),
    ("CMP_mutations_summary_latest.csv.gz",
     "https://cog.sanger.ac.uk/cmp/download/mutations_summary_latest.csv.gz"),
    ("CMP_rnaseq_merged_20260323.zip",
     "https://cog.sanger.ac.uk/cmp/download/rnaseq_merged_20260323.zip"),
    ("CMP_Project_Score2_fitness_scores.zip",
     "https://cog.sanger.ac.uk/cmp/download/Project_Score2_fitness_scores_Sanger_v2_Broad_21Q2_20250624.zip"),

    # 3. GEO Real MYD88+ MZL / ABC-DLBCL Drug-Perturbation & Acquired Resistance Cohorts
    ("GSE312595_series_matrix.txt.gz",
     "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE312nnn/GSE312595/matrix/GSE312595_series_matrix.txt.gz"),
    ("GSE312595_rsem.merged.gene_counts.tsv.gz",
     "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE312nnn/GSE312595/suppl/GSE312595_rsem.merged.gene_counts.tsv.gz"),

    ("GSE173984_series_matrix.txt.gz",
     "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE173nnn/GSE173984/matrix/GSE173984_series_matrix.txt.gz"),
    ("GSE173984_K1718_Normalized_lcpm.txt.gz",
     "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE173nnn/GSE173984/suppl/GSE173984_K1718_Normalized_lcpm.txt.gz"),

    ("GSE93156_series_matrix.txt.gz",
     "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE93nnn/GSE93156/matrix/GSE93156_series_matrix.txt.gz"),
    ("GSE93156_TMD8_Idela_RNASeq_log2CPM.txt.gz",
     "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE93nnn/GSE93156/suppl/GSE93156_TMD8_Idela_RNASeq_log2CPM.txt.gz"),

    ("GSE138126_series_matrix.txt.gz",
     "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE138nnn/GSE138126/matrix/GSE138126_series_matrix.txt.gz"),

    ("GSE93985_series_matrix.txt.gz",
     "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE93nnn/GSE93985/matrix/GSE93985_series_matrix.txt.gz"),

    ("GSE63029_series_matrix.txt.gz",
     "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE63nnn/GSE63029/matrix/GSE63029_series_matrix.txt.gz"),
]

# First check sizes so we see exact total MB
print("=== Checking file sizes ===", flush=True)
total_bytes = 0
valid = []
for fn, url in FILES:
    try:
        r = s.head(url, allow_redirects=True, timeout=20)
        sz = int(r.headers.get("Content-Length", "0")) if r.headers.get("Content-Length", "").isdigit() else 0
        print(f"  [{r.status_code}] {fn:45s} {sz/1e6:7.2f} MB", flush=True)
        if r.status_code == 200:
            total_bytes += sz
            valid.append((fn, url, sz))
    except Exception as e:
        print(f"  [ERR] {fn:45s} {e}", flush=True)

print(f"\nTotal to download: {total_bytes/1e6:.1f} MB across {len(valid)} files\n", flush=True)

for fn, url, sz in valid:
    dest = os.path.join(OUT, fn)
    if os.path.exists(dest) and sz > 0 and os.path.getsize(dest) == sz:
        print(f"  [SKIP] {fn} already complete ({sz/1e6:.2f} MB)", flush=True)
        continue
    if sz > 350_000_000:
        print(f"  [DEFER] {fn} is {sz/1e6:.1f} MB (>350 MB) — skipping oversized file", flush=True)
        continue
    print(f"  [GET]  {fn} ({sz/1e6:.2f} MB)...", end=" ", flush=True)
    try:
        with s.get(url, stream=True, timeout=180) as r:
            r.raise_for_status()
            tmp = dest + ".part"
            got = 0
            with open(tmp, "wb") as f:
                for chunk in r.iter_content(chunk_size=1024*512):
                    if chunk:
                        f.write(chunk)
                        got += len(chunk)
            os.replace(tmp, dest)
        print(f"OK ({got/1e6:.2f} MB)", flush=True)
    except Exception as e:
        print(f"FAIL: {e}", flush=True)

print("\nWP7 DOWNLOAD COMPLETE!", flush=True)
