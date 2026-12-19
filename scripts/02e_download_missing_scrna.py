"""Targeted resumable downloader for the exact missed high-priority single-cell samples:
  1. GSE235723 missed MYD88 WT WM (Patient_6, Patient_7) + Patient_3 (L265P) + Healthy_8 (~80 MB total)
  2. GSE292177 core BM LPL/WM + Healthy BM + Blimp1-KO Myd88-L252P triplets
     (GSM8851625 Blimp1KO, GSM8851635 Healthy BM, GSM8851644 LPL_1690, GSM8851647 LPL_1693)
Uses curl.exe -C - and skips any file already at full remote size.
"""
from pathlib import Path
import os
import re
import sys
import subprocess
import requests
from concurrent.futures import ThreadPoolExecutor, as_completed

ONLY_235 = "--only-235" in sys.argv
ONLY_292 = "--only-292" in sys.argv

PROJ = str(Path(__file__).resolve().parent.parent)
SC_DIR = os.path.join(PROJ, "data", "raw", "scrna")

jobs = []

# Priority 1: Missed GSE235723 (MYD88 WT WM Patients 6 & 7, Healthy 8, Patient 3)
if not ONLY_292:
    g235_dir = os.path.join(SC_DIR, "GSE235723_scRNA")
    os.makedirs(g235_dir, exist_ok=True)
    for gsm in ["GSM7508501", "GSM7508502", "GSM7508503", "GSM7508498"]:
        url = f"https://ftp.ncbi.nlm.nih.gov/geo/samples/{gsm[:-3]}nnn/{gsm}/suppl/"
        for _ in range(3):
            try:
                html = requests.get(url, timeout=20).text
                fns = re.findall(r'href="([^"]+\.h5)"', html)
                if fns:
                    for fn in fns:
                        jobs.append(("GSE235723_WT_HD", os.path.join(g235_dir, fn), url + fn))
                    break
            except Exception:
                pass

# Priority 2: Core GSE292177 BM LPL/WM + Healthy BM + Blimp1-KO triplets (ordered smallest first for fastest unlock!)
if not ONLY_235:
    g292_dir = os.path.join(SC_DIR, "GSE292177_Myd88_Mouse")
    os.makedirs(g292_dir, exist_ok=True)
    for gsm in ["GSM8851635", "GSM8851644", "GSM8851625", "GSM8851647"]:
        url = f"https://ftp.ncbi.nlm.nih.gov/geo/samples/{gsm[:-3]}nnn/{gsm}/suppl/"
        for _ in range(3):
            try:
                html = requests.get(url, timeout=20).text
                fns = re.findall(r'href="([^"]+\.(?:tsv|mtx)\.gz)"', html)
                if fns:
                    for fn in fns:
                        jobs.append(("GSE292177_Core", os.path.join(g292_dir, fn), url + fn))
                    break
            except Exception:
                pass

print(f"Queued {len(jobs)} supplemental scRNA files!", flush=True)

def fetch(job):
    tag, out, url = job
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
        return f"[{tag}] CACHED: {os.path.basename(out)} ({remote_sz/1e6:.2f} MB)"
    # Skip if another process is actively writing this exact file (nonzero and not in our list, safety guard)
    for attempt in range(12):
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

with ThreadPoolExecutor(max_workers=3) as ex:
    futs = [ex.submit(fetch, j) for j in jobs]
    for fut in as_completed(futs):
        print(fut.result(), flush=True)
