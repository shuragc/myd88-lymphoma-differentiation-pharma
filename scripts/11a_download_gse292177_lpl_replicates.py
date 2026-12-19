"""Download the remaining 3 biological replicates of B2M88m_LPL_BM (Myd88 L252P Bone Marrow LPL/WM)
from GSE292177 so the genetically matched mouse single-cell arm has n=4 independent LPL mice:
  - GSM8851647 (B2M88m_LPL_1693_BM, ~69.9 MB)
  - GSM8851650 (B2M88m_LPL_1696_BM, ~79.3 MB)
  - GSM8851653 (B2M88m_LPL_2173_BM, ~76.0 MB)
"""
from pathlib import Path
import os
import re
import subprocess
import requests
from concurrent.futures import ThreadPoolExecutor, as_completed

PROJ = str(Path(__file__).resolve().parent.parent)
M_DIR = os.path.join(PROJ, "data", "raw", "scrna", "GSE292177_Myd88_Mouse")
os.makedirs(M_DIR, exist_ok=True)

target_gsms = ["GSM8851647", "GSM8851650", "GSM8851653"]
jobs = []
for gsm in target_gsms:
    url = f"https://ftp.ncbi.nlm.nih.gov/geo/samples/{gsm[:-3]}nnn/{gsm}/suppl/"
    for _ in range(3):
        try:
            html = requests.get(url, timeout=20).text
            fns = re.findall(r'href="([^"]+\.(?:tsv|mtx)\.gz)"', html)
            if fns:
                for fn in fns:
                    jobs.append((gsm, os.path.join(M_DIR, fn), url + fn))
                break
        except Exception as e:
            print(f"WARN {gsm}: {e}", flush=True)

print(f"Queued {len(jobs)} GSE292177 remaining LPL_BM replicate files!", flush=True)

def fetch(job):
    gsm, out, url = job
    remote_sz = None
    for _ in range(3):
        try:
            h = requests.head(url, timeout=15, allow_redirects=True)
            if "Content-Length" in h.headers:
                remote_sz = int(h.headers["Content-Length"])
                break
        except Exception:
            pass
    if os.path.exists(out) and remote_sz and os.path.getsize(out) == remote_sz:
        return f"[{gsm}] CACHED: {os.path.basename(out)} ({remote_sz/1e6:.2f} MB)"
    if os.path.exists(out) and remote_sz and os.path.getsize(out) > remote_sz:
        os.remove(out)
    for attempt in range(15):
        cmd = [
            "curl.exe", "-L", "-s", "-C", "-",
            "--connect-timeout", "20",
            "--speed-limit", "2500", "--speed-time", "25",
            "-o", out, url
        ]
        res = subprocess.run(cmd, capture_output=True)
        if os.path.exists(out):
            cur = os.path.getsize(out)
            if res.returncode == 0 and (remote_sz is None or cur == remote_sz):
                return f"[{gsm}] OK: {os.path.basename(out)} ({cur/1e6:.2f} MB)"
    cur = os.path.getsize(out) if os.path.exists(out) else 0
    return f"[{gsm}] PARTIAL: {os.path.basename(out)} ({cur/1e6:.2f}/{(remote_sz or 0)/1e6:.2f} MB)"

with ThreadPoolExecutor(max_workers=3) as ex:
    futs = [ex.submit(fetch, j) for j in jobs]
    for fut in as_completed(futs):
        print(fut.result(), flush=True)
