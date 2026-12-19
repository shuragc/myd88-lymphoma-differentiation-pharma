"""Download open-access genotyped MCD-DLBCL & C1-C5 DLBCL cohorts:
  1. Schmitz NEJM 2018 (NCI-DLBCL, n=562 Bulk RNA-seq + Supplementary Appendix 2 with MCD/BN2/N1/EZB + MYD88 L265P/CD79B/PRDM1 genotypes) via official NIH GDC API
  2. Chapuy Nat Med 2018 (GSE98588, n=137 on EXACT SAME GPL570 platform!) + PMC6126999 C1-C5 cluster table
  3. Wright Cancer Cell 2020 (PMC8459709) LymphGen 2.0 subtype assignments (MCD, BN2, N1, EZB, ST2, A53)
"""
from pathlib import Path
import os
import re
import subprocess
import requests
from concurrent.futures import ThreadPoolExecutor, as_completed

PROJ = str(Path(__file__).resolve().parent.parent)
DLBCL_DIR = os.path.join(PROJ, "data", "raw", "mcd_dlbcl")
os.makedirs(DLBCL_DIR, exist_ok=True)

jobs = [
    ("GDC_Schmitz_RNAseq562", os.path.join(DLBCL_DIR, "Schmitz2018_RNAseq_gene_expression_562.txt"),
     "https://api.gdc.cancer.gov/data/894155a9-b039-4d50-966c-997b0e2efbc2"),
    ("GDC_Schmitz_SupplApp2", os.path.join(DLBCL_DIR, "Schmitz2018_Supplementary_Appendix_2.xlsx"),
     "https://api.gdc.cancer.gov/data/529be438-e42c-4725-a3f3-66f6fd42ffae"),
    ("GEO_Chapuy_GPL570", os.path.join(DLBCL_DIR, "GSE98588_series_matrix.txt.gz"),
     "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE98nnn/GSE98588/matrix/GSE98588_series_matrix.txt.gz"),
]

# Also discover PMC supplementary Excel/zip archives for PMC6126999 (Chapuy 2018 C1-C5) & PMC8459709 (Wright 2020 LymphGen 2.0)
for pmcid, tag in [("PMC6126999", "Chapuy2018"), ("PMC8459709", "Wright2020")]:
    try:
        # Check EuropePMC supplementaryFiles API!
        r = requests.head(f"https://www.ebi.ac.uk/europepmc/webservices/rest/{pmcid}/supplementaryFiles", timeout=20, allow_redirects=True)
        print(f"[EuropePMC] {pmcid} supplementaryFiles status={r.status_code}, size={r.headers.get('Content-Length','?')}", flush=True)
        if r.status_code == 200:
            jobs.append((f"EPMC_{tag}_SupplZip", os.path.join(DLBCL_DIR, f"{tag}_{pmcid}_suppl.zip"),
                         f"https://www.ebi.ac.uk/europepmc/webservices/rest/{pmcid}/supplementaryFiles"))
    except Exception as e:
        print(f"[EuropePMC] {pmcid} ERR: {e}", flush=True)

def fetch(job):
    tag, out, url = job
    remote_sz = None
    try:
        h = requests.head(url, timeout=20, allow_redirects=True)
        if "Content-Length" in h.headers:
            remote_sz = int(h.headers["Content-Length"])
    except Exception:
        pass
    print(f"START [{tag}] {os.path.basename(out)} (remote={(remote_sz or 0)/1e6:.2f} MB)", flush=True)
    if os.path.exists(out) and remote_sz and os.path.getsize(out) == remote_sz:
        return f"[{tag}] CACHED: {os.path.basename(out)} ({remote_sz/1e6:.2f} MB)"
    for attempt in range(8):
        cmd = [
            "curl.exe", "-L", "-s", "-C", "-",
            "--connect-timeout", "20",
            "--speed-limit", "2000", "--speed-time", "25",
            "-o", out, url
        ]
        res = subprocess.run(cmd, capture_output=True)
        if os.path.exists(out):
            cur = os.path.getsize(out)
            if res.returncode == 0 and (remote_sz is None or cur == remote_sz) and cur > 1000:
                return f"[{tag}] OK: {os.path.basename(out)} ({cur/1e6:.2f} MB)"
    cur = os.path.getsize(out) if os.path.exists(out) else 0
    return f"[{tag}] PARTIAL: {os.path.basename(out)} ({cur/1e6:.2f}/{(remote_sz or 0)/1e6:.2f} MB)"

with ThreadPoolExecutor(max_workers=4) as ex:
    futs = [ex.submit(fetch, j) for j in jobs]
    for fut in as_completed(futs):
        print(fut.result(), flush=True)
