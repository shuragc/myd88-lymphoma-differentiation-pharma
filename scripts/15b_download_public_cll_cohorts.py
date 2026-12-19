"""
WP8 Step 15b: Probe and download open-access GPL570 CLL (same-platform microarray)
and treatment-naive CLL scRNA-seq datasets from NCBI GEO FTP.
"""
from pathlib import Path
import gzip
import os
import urllib.request
import ssl
import pandas as pd

PROJ = str(Path(__file__).resolve().parent.parent)
ODIR = os.path.join(PROJ, "data", "wp8_extended", "geo_cll")
os.makedirs(ODIR, exist_ok=True)

ctx = ssl.create_default_context()

def download(url, outpath, timeout=60):
    if os.path.exists(outpath) and os.path.getsize(outpath) > 1000:
        print(f"[SKIP] Exists: {os.path.basename(outpath)} ({os.path.getsize(outpath)/1e6:.2f} MB)", flush=True)
        return True
    print(f"[GET]  {url}", flush=True)
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    try:
        with urllib.request.urlopen(req, context=ctx, timeout=timeout) as r, open(outpath, "wb") as f:
            while True:
                chunk = r.read(1024 * 256)
                if not chunk:
                    break
                f.write(chunk)
        print(f"  -> OK ({os.path.getsize(outpath)/1e6:.2f} MB)", flush=True)
        return True
    except Exception as e:
        print(f"  -> FAIL: {e}", flush=True)
        if os.path.exists(outpath):
            os.remove(outpath)
        return False

def geo_prefix(gse):
    num = gse.replace("GSE", "")
    return f"GSE{num[:-3]}nnn" if len(num) > 3 else "GSEnnn"

# Candidate GPL570 CLL cohorts (with IGHV / normal B controls) + CLL scRNA-seq series_matrix
gse_targets = [
    ("GSE50006", "GPL570"),   # 188 CLL + 32 normal CD19+ B cells on GPL570!
    ("GSE22762", "GPL570"),   # 107 CLL PBMCs on GPL570 (with OS)
    ("GSE39671", "GPL570"),   # 130 untreated CLL PBMCs on GPL570 (with TTFT)
    ("GSE22529", "GPL570"),   # 41 CLL + 11 normal B on GPL570 (check IGHV)
    ("GSE31048", "GPL570"),   # CLL on GPL570 (check IGHV)
    ("GSE111014", None),      # CLL PBMC scRNA-seq (Rendeiro et al., pre-treatment Day 0 + ibrutinib)
]

for gse, gpl in gse_targets:
    pref = geo_prefix(gse)
    if gpl:
        urls = [
            f"https://ftp.ncbi.nlm.nih.gov/geo/series/{pref}/{gse}/matrix/{gse}-{gpl}_series_matrix.txt.gz",
            f"https://ftp.ncbi.nlm.nih.gov/geo/series/{pref}/{gse}/matrix/{gse}_series_matrix.txt.gz",
        ]
    else:
        urls = [
            f"https://ftp.ncbi.nlm.nih.gov/geo/series/{pref}/{gse}/matrix/{gse}_series_matrix.txt.gz",
        ]
    ok = False
    outp = None
    for u in urls:
        fn = os.path.basename(u)
        outp = os.path.join(ODIR, fn)
        if download(u, outp):
            ok = True
            break
    if ok and outp:
        # Quick header audit
        try:
            plat = ""
            n_samp = 0
            chars_summary = []
            supp_urls = []
            with gzip.open(outp, "rt", encoding="latin1") as f:
                for line in f:
                    if line.startswith("!Series_platform_id"):
                        plat = line.strip().split("\t", 1)[1]
                    elif line.startswith("!Series_supplementary_file"):
                        supp_urls.append(line.strip().split("\t", 1)[1].strip('"'))
                    elif line.startswith("!Sample_geo_accession"):
                        n_samp = len(line.strip().split("\t")) - 1
                    elif line.startswith("!Sample_characteristics_ch1"):
                        vals = [x.strip().strip('"') for x in line.strip().split("\t")[1:]]
                        s = pd.Series(vals).value_counts()
                        chars_summary.append(dict(s.head(6)))
                    elif line.startswith("!series_matrix_table_begin"):
                        # check next 2 lines
                        h = f.readline()
                        r1 = f.readline()
                        has_expr = len(r1.strip()) > 0 and not r1.startswith("!series_matrix_table_end")
                        print(f"  [AUDIT {gse}] plat={plat} n={n_samp} has_expr={has_expr}", flush=True)
                        for cs in chars_summary[:6]:
                            print(f"    char: {cs}", flush=True)
                        for su in supp_urls[:4]:
                            print(f"    supp: {su}", flush=True)
                        break
        except Exception as e:
            print(f"  [AUDIT ERR {gse}] {e}", flush=True)
