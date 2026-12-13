"""
Step 13b: Extract exact download URLs for:
1. Bioconductor BloodCancerMultiOmics2017 tarball
2. Sanger Cell Model Passports RNA-seq expression & CRISPR dependency files
3. GEO drug-perturbation / resistance processed expression matrices
"""
import re
import requests

s = requests.Session()
s.headers.update({"User-Agent": "Mozilla/5.0"})

print("=== 1. Bioconductor BloodCancerMultiOmics2017 ===")
r = s.get("https://bioconductor.org/packages/release/data/experiment/html/BloodCancerMultiOmics2017.html", timeout=20)
for m in re.findall(r'href="([^"]*BloodCancerMultiOmics2017[^"]*)"', r.text):
    print("  href:", m)

print("\n=== 2. Sanger Cell Model Passports download links ===")
r2 = s.get("https://cellmodelpassports.sanger.ac.uk/downloads", timeout=20)
for m in sorted(set(re.findall(r'https://cog\.sanger\.ac\.uk/[^"\'\s<>]+', r2.text))):
    if any(k in m.lower() for k in ["rnaseq", "crispr", "expression", "gene_effect", "score", "drug", "gdsc", "model", "mutation"]):
        print("  CMP:", m)

# Also probe standard Sanger CMP & GDSC expression URLs directly
probe_cmp = [
    "https://cog.sanger.ac.uk/cmp/download/rnaseq_all_20220624.zip",
    "https://cog.sanger.ac.uk/cmp/download/rnaseq_merged_rsem_tpm_20220624.zip",
    "https://cog.sanger.ac.uk/cmp/download/rnaseq_latest.csv.gz",
    "https://cog.sanger.ac.uk/cmp/download/rnaseq_tpm_latest.csv.gz",
    "https://cog.sanger.ac.uk/cmp/download/Project_Score_combined_Sanger_v1_Broad_20Q2_20210311.zip",
    "https://cog.sanger.ac.uk/cmp/download/gene_identifiers_latest.csv.gz",
    "https://cog.sanger.ac.uk/cancerrxgene/GDSC_release8.5/GDSC_RNAseq_TPM.csv.gz",
    "https://cog.sanger.ac.uk/cancerrxgene/GDSC_release8.4/GDSC2_fitted_dose_response_24Jul22.xlsx",
]
print("\n--- Probing CMP API ---")
try:
    api = s.get("https://api.cellmodelpassports.sanger.ac.uk/downloads", timeout=20)
    print("  CMP API status:", api.status_code, "len:", len(api.text))
    if api.status_code == 200:
        for item in api.json():
            fn = item.get("file_name") or item.get("name") or str(item)[:80]
            url = item.get("url") or item.get("download_url") or ""
            if any(k in (str(fn)+str(url)).lower() for k in ["rnaseq", "crispr", "expression", "gdsc", "drug", "score", "mut"]):
                print(f"    {str(fn)[:45]:45s} | {url}")
except Exception as e:
    print("  CMP API err:", e)

print("\n=== 3. GEO Drug-Perturbation / Resistance Cohorts (Matrix & Supps) ===")
gses = ["GSE312595", "GSE138126", "GSE171763", "GSE93985", "GSE63029", "GSE93156", "GSE173984", "GSE92619", "GSE94670"]
for gse in gses:
    prefix = gse[:-3] + "nnn"
    m_url = f"https://ftp.ncbi.nlm.nih.gov/geo/series/{prefix}/{gse}/matrix/{gse}_series_matrix.txt.gz"
    s_url = f"https://ftp.ncbi.nlm.nih.gov/geo/series/{prefix}/{gse}/suppl/"
    try:
        rm = s.head(m_url, timeout=15)
        msz = rm.headers.get("Content-Length", "?")
        msz_s = f"{int(msz)/1e6:.2f}MB" if msz.isdigit() else msz
        rs = s.get(s_url, timeout=15)
        supps = re.findall(r'href="([^"]+\.(?:txt|tsv|csv|xlsx|gz|tar))"', rs.text) if rs.status_code == 200 else []
        print(f"  {gse:10s} | matrix:[{rm.status_code}] {msz_s:8s} | supps({len(supps)}): {supps[:4]}")
    except Exception as e:
        print(f"  {gse:10s} | err: {e}")
