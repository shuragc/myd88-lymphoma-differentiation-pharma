"""Parallel downloader for open WM and MZL single-cell and remaining bulk matrices."""
from pathlib import Path
import os
import re
import time
import requests
import pandas as pd
from concurrent.futures import ThreadPoolExecutor

PROJ = str(Path(__file__).resolve().parent.parent)
RAW = os.path.join(PROJ, "data", "raw")
SC_DIR = os.path.join(RAW, "scrna")
os.makedirs(SC_DIR, exist_ok=True)

df = pd.read_csv(os.path.join(PROJ, "data", "metadata", "geo_samples_parsed.tsv"), sep="\t")

targets = [
    # Ensure bulk files are complete
    (os.path.join(RAW, "GSE171059_20210323_rawcount.xlsx"),
     "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE171nnn/GSE171059/suppl/GSE171059_20210323_rawcount.xlsx"),
    (os.path.join(RAW, "GSE216340_genes.rawcount.anno.xlsx"),
     "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE216nnn/GSE216340/suppl/GSE216340_genes.rawcount.anno.xlsx"),
    (os.path.join(RAW, "GSE276421_ALL_sample_Log2_TPMplus1.txt.gz"),
     "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE276nnn/GSE276421/suppl/GSE276421_ALL_sample_Log2_TPMplus1.txt.gz"),
    # Single-cell core archives
    (os.path.join(SC_DIR, "GSE235723_RAW.tar"),
     "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE235nnn/GSE235723/suppl/GSE235723_RAW.tar"),
    (os.path.join(SC_DIR, "GSE227833_Matrix_SMZL_GEX.tsv.gz"),
     "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE227nnn/GSE227833/suppl/GSE227833_Matrix_SMZL_GEX.tsv.gz"),
]

# Collect 13 scRNA-seq GSM files from GSE296167 (ALL 13 MYD88-mutated WM, MBC-like vs PC-like)
g296_dir = os.path.join(SC_DIR, "GSE296167_scRNA")
os.makedirs(g296_dir, exist_ok=True)
g296 = df[(df["gse"] == "GSE296167") & (df["title"].str.contains("scRNA", case=False, na=False))]
print(f"Discovering files for {len(g296)} GSE296167 scRNA-seq GSMs...", flush=True)
for _, r in g296.iterrows():
    gsm = r["gsm"]
    prefix = gsm[:-3] + "nnn"
    dir_url = f"https://ftp.ncbi.nlm.nih.gov/geo/samples/{prefix}/{gsm}/suppl/"
    try:
        html = requests.get(dir_url, timeout=20).text
        fnames = re.findall(r'href="([^"]+\.(?:tsv|mtx|h5|csv)\.gz)"', html)
        for fn in fnames:
            if "atac" not in fn.lower():
                targets.append((os.path.join(g296_dir, fn), dir_url + fn))
    except Exception as e:
        print(f"  WARN listing {gsm}: {e}", flush=True)

# Also collect gastric MALT (n=4) + reactive rB-LP (n=5) from GSE218861
g218_dir = os.path.join(SC_DIR, "GSE218861_MALT")
os.makedirs(g218_dir, exist_ok=True)
g218 = df[(df["gse"] == "GSE218861") & (df["title"].str.contains("MALT|rB-LP|pcMZL", case=False, na=False))]
print(f"Discovering files for {len(g218)} GSE218861 MALT/pcMZL/rB-LP GSMs...", flush=True)
for _, r in g218.iterrows():
    gsm = r["gsm"]
    prefix = gsm[:-3] + "nnn"
    dir_url = f"https://ftp.ncbi.nlm.nih.gov/geo/samples/{prefix}/{gsm}/suppl/"
    try:
        html = requests.get(dir_url, timeout=20).text
        fnames = re.findall(r'href="([^"]+\.(?:tsv|mtx|h5|csv)\.gz)"', html)
        for fn in fnames:
            targets.append((os.path.join(g218_dir, fn), dir_url + fn))
    except Exception as e:
        print(f"  WARN listing {gsm}: {e}", flush=True)

print(f"Total queued downloads: {len(targets)}", flush=True)

def dl(item):
    out, url = item
    if os.path.exists(out) and os.path.getsize(out) > 10000:
        return f"SKIP: {os.path.basename(out)} ({os.path.getsize(out)/1e6:.2f} MB)"
    tmp = out + ".part"
    err = ""
    for attempt in range(3):
        try:
            with requests.get(url, stream=True, timeout=(20, 120)) as r:
                r.raise_for_status()
                with open(tmp, "wb") as f:
                    for ch in r.iter_content(chunk_size=262144):
                        if ch:
                            f.write(ch)
            os.replace(tmp, out)
            return f"OK: {os.path.basename(out)} ({os.path.getsize(out)/1e6:.2f} MB)"
        except Exception as e:
            err = str(e)
            time.sleep(2)
    return f"FAIL: {os.path.basename(out)} ({err})"

with ThreadPoolExecutor(max_workers=6) as ex:
    for res in ex.map(dl, targets):
        print(res, flush=True)
