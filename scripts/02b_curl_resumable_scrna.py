"""Resumable curl-based downloader for GSE296167 (13 MYD88+ WM scRNA), GSE235723 (MYD88 L265P vs WT WM), and GSE227833 (SMZL 5' paired spleen/blood)."""
from pathlib import Path
import os
import re
import subprocess
import requests
import pandas as pd
from concurrent.futures import ThreadPoolExecutor

PROJ = str(Path(__file__).resolve().parent.parent)
SC_DIR = os.path.join(PROJ, "data", "raw", "scrna")
df = pd.read_csv(os.path.join(PROJ, "data", "metadata", "geo_samples_parsed.tsv"), sep="\t")

jobs = []

# Priority 1: GSE296167 (13 MYD88+ WM scRNA-seq GSMs, MBC-like vs PC-like)
g296_dir = os.path.join(SC_DIR, "GSE296167_scRNA")
os.makedirs(g296_dir, exist_ok=True)
g296 = df[(df["gse"] == "GSE296167") & (df["title"].str.contains("scRNA", case=False, na=False))]
for _, r in g296.iterrows():
    gsm = r["gsm"]
    prefix = gsm[:-3] + "nnn"
    dir_url = f"https://ftp.ncbi.nlm.nih.gov/geo/samples/{prefix}/{gsm}/suppl/"
    try:
        html = requests.get(dir_url, timeout=20).text
        for fn in re.findall(r'href="([^"]+\.(?:tsv|mtx|h5)\.gz)"', html):
            if "atac" not in fn.lower():
                jobs.append((os.path.join(g296_dir, fn), dir_url + fn))
    except Exception as e:
        print(f"WARN {gsm}: {e}", flush=True)

# Priority 2: GSE235723 (9 CD19+ sorted BM scRNA-seq: 5 MYD88 L265P WM, 2 MYD88 WT WM, 2 HD) - individual h5 files!
g235_dir = os.path.join(SC_DIR, "GSE235723_scRNA")
os.makedirs(g235_dir, exist_ok=True)
g235 = df[df["gse"] == "GSE235723"]
for _, r in g235.iterrows():
    gsm = r["gsm"]
    prefix = gsm[:-3] + "nnn"
    dir_url = f"https://ftp.ncbi.nlm.nih.gov/geo/samples/{prefix}/{gsm}/suppl/"
    try:
        html = requests.get(dir_url, timeout=20).text
        for fn in re.findall(r'href="([^"]+\.h5)"', html):
            jobs.append((os.path.join(g235_dir, fn), dir_url + fn))
    except Exception as e:
        print(f"WARN {gsm}: {e}", flush=True)

# Priority 3: GSE227833 SMZL 5' scRNA-seq GEX matrix (120 MB)
jobs.append((
    os.path.join(SC_DIR, "GSE227833_Matrix_SMZL_GEX.tsv.gz"),
    "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE227nnn/GSE227833/suppl/GSE227833_Matrix_SMZL_GEX.tsv.gz"
))

# Priority 4: GSE218861 4 Gastric MALT GSMs (barcodes/features/matrix)
g218_dir = os.path.join(SC_DIR, "GSE218861_MALT")
os.makedirs(g218_dir, exist_ok=True)
g218 = df[(df["gse"] == "GSE218861") & (df["title"].str.contains("MALT", case=False, na=False))]
for _, r in g218.iterrows():
    gsm = r["gsm"]
    prefix = gsm[:-3] + "nnn"
    dir_url = f"https://ftp.ncbi.nlm.nih.gov/geo/samples/{prefix}/{gsm}/suppl/"
    try:
        html = requests.get(dir_url, timeout=20).text
        for fn in re.findall(r'href="([^"]+\.(?:tsv|mtx|h5|csv)\.gz)"', html):
            jobs.append((os.path.join(g218_dir, fn), dir_url + fn))
    except Exception as e:
        print(f"WARN {gsm}: {e}", flush=True)

print(f"Total resumable curl jobs: {len(jobs)}", flush=True)

def fetch_curl(job):
    out, url = job
    # Get remote content-length via HEAD
    remote_sz = None
    try:
        h = requests.head(url, timeout=15, allow_redirects=True)
        if "Content-Length" in h.headers:
            remote_sz = int(h.headers["Content-Length"])
    except Exception:
        pass
    if os.path.exists(out) and remote_sz and os.path.getsize(out) == remote_sz:
        return f"DONE(cached): {os.path.basename(out)} ({remote_sz/1e6:.2f} MB)"
    # Use curl -C - with stall protection
    for attempt in range(8):
        cmd = [
            "curl.exe", "-L", "-s", "-C", "-",
            "--connect-timeout", "20",
            "--speed-limit", "3000", "--speed-time", "25",
            "-o", out, url
        ]
        res = subprocess.run(cmd, capture_output=True)
        if os.path.exists(out):
            cur_sz = os.path.getsize(out)
            if res.returncode == 0 and (remote_sz is None or cur_sz == remote_sz):
                return f"OK: {os.path.basename(out)} ({cur_sz/1e6:.2f} MB)"
    cur_sz = os.path.getsize(out) if os.path.exists(out) else 0
    return f"PARTIAL/FAIL: {os.path.basename(out)} ({cur_sz/1e6:.2f}/{ (remote_sz or 0)/1e6:.2f} MB)"

with ThreadPoolExecutor(max_workers=4) as ex:
    for msg in ex.map(fetch_curl, jobs):
        print(msg, flush=True)
