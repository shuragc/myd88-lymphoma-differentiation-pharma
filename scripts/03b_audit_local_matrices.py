"""Audit local Bulk, NanoString, and DNA Methylation metadata & dimensions."""
from pathlib import Path
import os
import gzip
import tarfile
import pandas as pd

PROJ = str(Path(__file__).resolve().parent.parent)
RAW = os.path.join(PROJ, "data", "raw")

# 1. GSE237299 methylation sample breakdown
print("=== GSE237299 WM/LPL/MZL/MALT Sample Breakdown ===")
df_m = pd.read_csv(os.path.join(RAW, "GSE237299_sample_descriptions.txt.gz"), sep="\t", encoding="latin1", low_memory=False)
print("Total rows:", len(df_m), "Cols:", list(df_m.columns))
mask = df_m.apply(lambda row: any(k in str(row.values).upper() for k in ["LPL", "WALDEN", "LYMPHOPLASMACYT", "MARGINAL", "MALT", "MZL"]), axis=1)
sub_m = df_m[mask]
print(f"Matched WM/LPL/MZL/MALT rows: {len(sub_m)}")
if "title" in sub_m.columns:
    print(sub_m["title"].value_counts().head(25))
if "alternative_id" in sub_m.columns:
    pass
for col in ["Group", "Primary_study", "Unnamed: 16", "label", "description", "platform"]:
    if col in sub_m.columns:
        print(f"  {col}:", sub_m[col].value_counts().head(15).to_dict())

# Also print cross-tab of title/label vs MCF cluster column (unnamed or label)!
mcf_cols = [c for c in sub_m.columns if sub_m[c].astype(str).str.contains("MCF", na=False).any()]
print("MCF columns:", mcf_cols)
if mcf_cols:
    mc = mcf_cols[0]
    print("\n--- Cross-tab: Diagnosis (title) x Methylation Class Family ---")
    sub_m2 = sub_m.copy()
    def simplify(t):
        tu = str(t).upper()
        if "WALDEN" in tu or "LYMPHOPLASMACYT" in tu or "LPL" in tu: return "LPL/WM"
        if "NODAL MARGINAL" in tu or "NMZL" in tu: return "NMZL"
        if "SPLENIC MARGINAL" in tu or "SMZL" in tu: return "SMZL"
        if "MALT" in tu or "EXTRANODAL" in tu: return "EMZL/MALT"
        if "MARGINAL" in tu or "MZL" in tu: return "MZL_other"
        return str(t)[:45]
    sub_m2["entity"] = sub_m2["title"].apply(simplify)
    print(pd.crosstab(sub_m2["entity"], sub_m2[mc].fillna("Test/Unassigned")))

# 2. GSE183030 NanoString
print("\n=== GSE183030 NanoString Matrix ===")
with tarfile.open(os.path.join(RAW, "GSE183030_RAW.tar"), "r") as tf:
    names = tf.getnames()
    print(f"Total RCC files: {len(names)} | First 5: {names[:5]}")
    # Parse 1 RCC file to see gene count & panel genes!
    f0 = tf.extractfile(names[0])
    txt = gzip.decompress(f0.read()).decode("utf-8", errors="replace") if names[0].endswith(".gz") else f0.read().decode("utf-8", errors="replace")
    genes = []
    in_cs = False
    for line in txt.splitlines():
        if "<Code_Summary>" in line:
            in_cs = True; continue
        if "</Code_Summary>" in line:
            break
        if in_cs and "," in line and not line.startswith("CodeClass"):
            parts = line.split(",")
            if parts[0] in ("Endogenous", "Housekeeping"):
                genes.append((parts[0], parts[1]))
    print(f"NanoString panel: {len(genes)} endogenous+HK genes | sample: {[g[1] for g in genes[:25]]}")

# 3. Local Bulk RNA-seq matrices
print("\n=== Local Bulk RNA-seq Matrices ===")
z_mat = pd.read_csv(os.path.join(RAW, "zenodo_malt_bulk", "bulk_rnaseq", "bulk_expression_matrix.txt"), sep=r"\s+")
print(f"Zenodo MALT bulk: shape={z_mat.shape} | range=[{z_mat.values.min():.2f}, {z_mat.values.max():.2f}]")

g232 = pd.read_csv(os.path.join(RAW, "GSE232994_Processed-Counts.txt.gz"), sep="\t", index_col=0)
print(f"GSE232994 WM bulk counts: shape={g232.shape}")

g276 = pd.read_csv(os.path.join(RAW, "GSE276421_ALL_sample_Log2_TPMplus1.txt.gz"), sep="\t", index_col=0)
print(f"GSE276421 Orbital MALT log2(TPM+1): shape={g276.shape}")

g171_path = os.path.join(RAW, "GSE171059_20210323_rawcount.xlsx")
if os.path.exists(g171_path) and os.path.getsize(g171_path) > 1000000:
    g171 = pd.read_excel(g171_path, nrows=5)
    print(f"GSE171059 rawcount xlsx cols ({len(g171.columns)}): {list(g171.columns)[:12]}")

g216_path = os.path.join(RAW, "GSE216340_genes.rawcount.anno.xlsx")
if os.path.exists(g216_path) and os.path.getsize(g216_path) > 5000000:
    g216 = pd.read_excel(g216_path, nrows=5)
    print(f"GSE216340 rawcount xlsx cols ({len(g216.columns)}): {list(g216.columns)[:12]}")
