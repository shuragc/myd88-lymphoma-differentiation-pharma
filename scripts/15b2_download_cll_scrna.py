"""
WP8 Step 15b2: Download GSE111014 CLL PBMC scRNA-seq (pre-treatment Day 0 + ibrutinib longitudinal)
and check IGHV / metadata details in downloaded GPL570 CLL cohorts (GSE50006, GSE22762, GSE39671, GSE31048).
"""
from pathlib import Path
import gzip, os, ssl, urllib.request, pandas as pd

PROJ = str(Path(__file__).resolve().parent.parent)
ODIR = os.path.join(PROJ, "data", "wp8_extended", "geo_cll")
SC_CLL = os.path.join(PROJ, "data", "wp8_extended", "gse111014_scrna")
os.makedirs(SC_CLL, exist_ok=True)
ctx = ssl.create_default_context()

def download(url, outpath, timeout=120):
    if os.path.exists(outpath) and os.path.getsize(outpath) > 500:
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
        if os.path.exists(outpath): os.remove(outpath)
        return False

# 1. Audit downloaded GPL570 CLL series matrices for all characteristics & overlap
for fn in ["GSE50006_series_matrix.txt.gz", "GSE22762-GPL570_series_matrix.txt.gz", "GSE39671_series_matrix.txt.gz", "GSE31048_series_matrix.txt.gz"]:
    fp = os.path.join(ODIR, fn)
    if not os.path.exists(fp): continue
    print(f"\n=== AUDIT {fn} ===", flush=True)
    with gzip.open(fp, "rt", encoding="latin1") as f:
        titles, sources = [], []
        for line in f:
            if line.startswith("!Sample_title"):
                titles = [x.strip().strip('"') for x in line.strip().split("\t")[1:]]
                print(f"  n={len(titles)} titles[:5]={titles[:5]}")
            elif line.startswith("!Sample_source_name_ch1"):
                sources = [x.strip().strip('"') for x in line.strip().split("\t")[1:]]
                print(f"  sources: {pd.Series(sources).value_counts().head(5).to_dict()}")
            elif line.startswith("!Sample_characteristics_ch1"):
                vals = [x.strip().strip('"') for x in line.strip().split("\t")[1:]]
                s = pd.Series(vals).value_counts()
                print(f"  char (uniq={len(s)}): {s.head(4).to_dict()}")
            elif line.startswith("!series_matrix_table_begin"):
                break

# 2. Download GSE111014 CLL scRNA-seq supplementary files
print("\n=== Downloading GSE111014 CLL scRNA-seq ===", flush=True)
base = "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE111nnn/GSE111014/suppl"
for fn in ["GSE111014_barcodes.tsv.gz", "GSE111014_genes.tsv.gz", "GSE111014_matrix.mtx.gz"]:
    download(f"{base}/{fn}", os.path.join(SC_CLL, fn))
# Also check GSM supplementary metadata/annotation if any inside series_matrix
with gzip.open(os.path.join(ODIR, "GSE111014_series_matrix.txt.gz"), "rt", encoding="latin1") as f:
    for line in f:
        if "suppl" in line.lower() or line.startswith("!Sample_title") or line.startswith("!Sample_characteristics"):
            print("  111014:", line.strip()[:240])
print("\n[DONE 15b2]", flush=True)
