"""Focused high-priority resumable curl downloader for:
  1. GSE235723: Human CD19+ sorted BM scRNA-seq (5 MYD88 L265P WM, 2 MYD88 WT WM, 2 HD) [~215 MB total]
  2. GSE227833: Human SMZL 5' scRNA-seq paired Spleen + Blood + HD Spleen + HD Blood [120 MB]
  3. GSE292177: Genetically matched Myd88 L252P (=L265P) Salivary Gland MALT vs BM LPL/WM + Blimp1-KO + Healthy SG/BM [~450 MB]
"""
from pathlib import Path
import os
import re
import subprocess
import requests
import pandas as pd
from concurrent.futures import ThreadPoolExecutor, as_completed

PROJ = str(Path(__file__).resolve().parent.parent)
SC_DIR = os.path.join(PROJ, "data", "raw", "scrna")
df = pd.read_csv(os.path.join(PROJ, "data", "metadata", "geo_samples_parsed.tsv"), sep="\t")

jobs = []

# --- Priority 1: GSE235723 (Human MYD88 L265P vs WT WM + HD, 9 individual h5 files) ---
g235_dir = os.path.join(SC_DIR, "GSE235723_scRNA")
os.makedirs(g235_dir, exist_ok=True)
for _, r in df[df["gse"] == "GSE235723"].iterrows():
    gsm = r["gsm"]
    dir_url = f"https://ftp.ncbi.nlm.nih.gov/geo/samples/{gsm[:-3]}nnn/{gsm}/suppl/"
    try:
        html = requests.get(dir_url, timeout=20).text
        for fn in re.findall(r'href="([^"]+\.h5)"', html):
            jobs.append(("P1_GSE235723", os.path.join(g235_dir, fn), dir_url + fn))
    except Exception as e:
        print(f"WARN {gsm}: {e}", flush=True)

# --- Priority 2: GSE227833 SMZL 5' paired Spleen + Blood + HD GEX (120 MB) ---
jobs.append((
    "P2_GSE227833",
    os.path.join(SC_DIR, "GSE227833_Matrix_SMZL_GEX.tsv.gz"),
    "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE227nnn/GSE227833/suppl/GSE227833_Matrix_SMZL_GEX.tsv.gz"
))

# --- Priority 3: GSE292177 Genetically Matched Myd88-L252P MALT vs LPL/WM + Healthy SG/BM ---
g292_dir = os.path.join(SC_DIR, "GSE292177_Myd88_Mouse")
os.makedirs(g292_dir, exist_ok=True)
target_gsms_292 = [
    "GSM8851614",  # YM_SG_GEX (Healthy Salivary Gland)
    "GSM8851617",  # BcrM88m_Premalignant_GEX (Salivary Gland premalig)
    "GSM8851620",  # BcrM88m_Lymphoma_GEX (Salivary Gland MALT-like, Myd88 L252P)
    "GSM8851625",  # Blimp1M88c_GEX (Salivary Gland Blimp1-KO + Myd88 L252P)
    "GSM8851635",  # YM_BM_GEX (Healthy Bone Marrow)
    "GSM8851644",  # B2M88m_LPL_1690_GEX (BM LPL/WM, Myd88 L252P)
    "GSM8851647",  # B2M88m_LPL_1693_GEX (BM LPL/WM, Myd88 L252P)
    "GSM8851650",  # B2M88m_LPL_1696_GEX (BM LPL/WM, Myd88 L252P)
    "GSM8851653",  # B2M88m_LPL_2173_GEX (BM LPL/WM, Myd88 L252P)
]
for gsm in target_gsms_292:
    dir_url = f"https://ftp.ncbi.nlm.nih.gov/geo/samples/{gsm[:-3]}nnn/{gsm}/suppl/"
    try:
        html = requests.get(dir_url, timeout=20).text
        for fn in re.findall(r'href="([^"]+\.(?:tsv|mtx)\.gz)"', html):
            jobs.append(("P3_GSE292177", os.path.join(g292_dir, fn), dir_url + fn))
    except Exception as e:
        print(f"WARN {gsm}: {e}", flush=True)

print(f"Queued {len(jobs)} priority single-cell files!", flush=True)

def fetch(job):
    tag, out, url = job
    remote_sz = None
    try:
        h = requests.head(url, timeout=15, allow_redirects=True)
        if "Content-Length" in h.headers:
            remote_sz = int(h.headers["Content-Length"])
    except Exception:
        pass
    if os.path.exists(out) and remote_sz and os.path.getsize(out) == remote_sz:
        return f"[{tag}] CACHED: {os.path.basename(out)} ({remote_sz/1e6:.2f} MB)"
    # If local file exceeds remote size (corrupted), wipe it
    if os.path.exists(out) and remote_sz and os.path.getsize(out) > remote_sz:
        os.remove(out)
    for attempt in range(10):
        cmd = [
            "curl.exe", "-L", "-s", "-C", "-",
            "--connect-timeout", "20",
            "--speed-limit", "3000", "--speed-time", "25",
            "-o", out, url
        ]
        res = subprocess.run(cmd, capture_output=True)
        if os.path.exists(out):
            cur = os.path.getsize(out)
            if res.returncode == 0 and (remote_sz is None or cur == remote_sz):
                return f"[{tag}] OK: {os.path.basename(out)} ({cur/1e6:.2f} MB)"
    cur = os.path.getsize(out) if os.path.exists(out) else 0
    return f"[{tag}] PARTIAL: {os.path.basename(out)} ({cur/1e6:.2f}/{(remote_sz or 0)/1e6:.2f} MB)"

# Print immediately as each file completes!
with ThreadPoolExecutor(max_workers=5) as ex:
    futs = [ex.submit(fetch, j) for j in jobs]
    for fut in as_completed(futs):
        print(fut.result(), flush=True)
