"""Download compact same-platform GPL570 microarray series matrices for WM, SMZL, MALT, and Normal B/PC controls."""
from pathlib import Path
import os
import re
import subprocess
import requests
from concurrent.futures import ThreadPoolExecutor, as_completed

META = str(Path(__file__).resolve().parent.parent.joinpath('data', 'metadata'))
RAW_MA = str(Path(__file__).resolve().parent.parent.joinpath('data', 'raw', 'microarray_gpl570'))
os.makedirs(RAW_MA, exist_ok=True)

gses = ["GSE171739", "GSE9656", "GSE25638", "GSE13314", "GSE39577", "GSE146814", "GSE35348"]
jobs = []
for gse in gses:
    pref = gse[:-3] + "nnn"
    dir_url = f"https://ftp.ncbi.nlm.nih.gov/geo/series/{pref}/{gse}/matrix/"
    try:
        html = requests.get(dir_url, timeout=20).text
        for fn in re.findall(r'href="([^"]+series_matrix\.txt\.gz)"', html):
            # For GSE9656 skip tiny old GPL8300 if GPL570 exists
            if gse == "GSE9656" and "GPL8300" in fn:
                continue
            jobs.append((os.path.join(RAW_MA, fn), dir_url + fn))
    except Exception as e:
        print(f"WARN {gse}: {e}", flush=True)

print(f"Queued {len(jobs)} GPL570 microarray series matrices:", [os.path.basename(j[0]) for j in jobs], flush=True)

def dl(job):
    out, url = job
    remote_sz = None
    try:
        h = requests.head(url, timeout=15, allow_redirects=True)
        if "Content-Length" in h.headers:
            remote_sz = int(h.headers["Content-Length"])
    except Exception:
        pass
    if os.path.exists(out) and remote_sz and os.path.getsize(out) == remote_sz:
        return f"CACHED: {os.path.basename(out)} ({remote_sz/1e6:.2f} MB)"
    if os.path.exists(out) and remote_sz and os.path.getsize(out) > remote_sz:
        os.remove(out)
    for _ in range(8):
        res = subprocess.run([
            "curl.exe", "-L", "-s", "-C", "-", "--connect-timeout", "20",
            "--speed-limit", "3000", "--speed-time", "25", "-o", out, url
        ], capture_output=True)
        if os.path.exists(out) and res.returncode == 0 and (remote_sz is None or os.path.getsize(out) == remote_sz):
            return f"OK: {os.path.basename(out)} ({os.path.getsize(out)/1e6:.2f} MB)"
    cur = os.path.getsize(out) if os.path.exists(out) else 0
    return f"PARTIAL: {os.path.basename(out)} ({cur/1e6:.2f}/{(remote_sz or 0)/1e6:.2f} MB)"

with ThreadPoolExecutor(max_workers=4) as ex:
    for f in as_completed([ex.submit(dl, j) for j in jobs]):
        print(f.result(), flush=True)
