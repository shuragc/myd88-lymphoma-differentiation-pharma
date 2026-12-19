"""Fetch canonical Ensembl CDS sequences for Magic-BLAST genotyping & audit local matrices."""
from pathlib import Path
import os
import gzip
import tarfile
import requests
import pandas as pd

PROJ = str(Path(__file__).resolve().parent.parent)
META = os.path.join(PROJ, "data", "metadata")
RAW = os.path.join(PROJ, "data", "raw")

# 1. Fetch canonical cDNA sequences for MYD88, CXCR4, CD79B, KLF2, NOTCH2, TNFAIP3
genes = ["MYD88", "CXCR4", "CD79B", "KLF2", "NOTCH2", "TNFAIP3"]
fa_lines = []
# Also include exact MYD88 Exon5 genomic/spliced anchor centered on L265P (pos 19 = T, 1-based)
fa_lines.append(">MYD88_L265P_Exon5_anchor chr3:38141132-38141231_L265P_at_pos19_T>C")
r_myd = requests.get("https://rest.ensembl.org/sequence/region/human/3:38141132..38141231:1?content-type=application/json", timeout=20).json()
fa_lines.append(r_myd["seq"])

for g in genes:
    try:
        info = requests.get(f"https://rest.ensembl.org/lookup/symbol/homo_sapiens/{g}?content-type=application/json", timeout=20).json()
        tid = info["canonical_transcript"].split(".")[0]
        cds = requests.get(f"https://rest.ensembl.org/sequence/id/{tid}?type=cds&content-type=application/json", timeout=20).json()
        fa_lines.append(f">{g}_{tid}_CDS len={len(cds['seq'])}")
        fa_lines.append(cds["seq"])
        print(f"Fetched {g} ({tid}): CDS len={len(cds['seq'])}")
    except Exception as e:
        print(f"WARN {g}: {e}")

fa_path = os.path.join(META, "driver_targets.fa")
with open(fa_path, "w", encoding="utf-8") as f:
    f.write("\n".join(fa_lines) + "\n")
print(f"Saved {fa_path}")

# 2. Audit GSE237299 (63 WM/LPL/MZL/MALT methylation samples)
print("\n=== GSE237299 WM/LPL/MZL/MALT Sample Breakdown ===")
df_m = pd.read_csv(os.path.join(RAW, "GSE237299_sample_descriptions.txt.gz"), sep="\t", low_memory=False)
print("Columns:", list(df_m.columns))
mask = df_m.apply(lambda row: any(k in str(row.values).upper() for k in ["LPL", "WALDEN", "LYMPHOPLASMACYT", "MARGINAL", "MALT", "MZL"]), axis=1)
sub_m = df_m[mask]
print(f"Matched rows: {len(sub_m)}")
if "title" in sub_m.columns:
    print(sub_m["title"].value_counts().head(20))
# Check MCF / methylation class column
for col in sub_m.columns:
    if sub_m[col].astype(str).str.contains("MCF|LPL|MZL", case=False, na=False).any():
        if col not in ("Sample name", "title", "idat file 1", "idat file 2"):
            print(f"  Col '{col}' value counts (top 15):")
            print(sub_m[col].value_counts().head(15).to_dict())

# 3. Audit GSE183030_RAW.tar (NanoString 356 small B-cell lymphomas)
print("\n=== GSE183030_RAW.tar Contents ===")
with tarfile.open(os.path.join(RAW, "GSE183030_RAW.tar"), "r") as tf:
    names = tf.getnames()
    print(f"Total files in GSE183030_RAW.tar: {len(names)} | First 10: {names[:10]}")

# 4. Audit local Bulk matrices dimensions
print("\n=== Local Bulk Matrices Audit ===")
z_mat = pd.read_csv(os.path.join(RAW, "zenodo_malt_bulk", "bulk_rnaseq", "bulk_expression_matrix.txt"), sep=r"\s+")
print(f"Zenodo MALT bulk matrix: shape={z_mat.shape} | min={z_mat.values.min():.2f}, max={z_mat.values.max():.2f}")

g232 = pd.read_csv(os.path.join(RAW, "GSE232994_Processed-Counts.txt.gz"), sep="\t", index_col=0)
print(f"GSE232994 WM bulk counts: shape={g232.shape} | cols={list(g232.columns)}")

g276 = pd.read_csv(os.path.join(RAW, "GSE276421_ALL_sample_Log2_TPMplus1.txt.gz"), sep="\t", index_col=0)
print(f"GSE276421 Orbital MALT log2(TPM+1): shape={g276.shape} | cols={list(g276.columns)}")
