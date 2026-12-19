"""
Step 13e:
1. Query OSF c6tfx (oncoPredict official training matrices) for compact GDSC2_Expr / GDSC1_Expr .rds URLs
2. Inspect BloodCancerMultiOmics2017 lpdAll / drpar / mutCOM / drugs (all 91 drugs & primary LPL/MZL/CLL/MCL!)
3. Inspect Sanger CMP MYD88 / CD79B / PRDM1 mutant lymphoid cell lines & GDSC1/GDSC2 drug coverage
"""
from pathlib import Path
import os
import warnings
import requests
import pandas as pd
import numpy as np
import rdata

warnings.filterwarnings("ignore")

PROJ = str(Path(__file__).resolve().parent.parent)
DIR  = os.path.join(PROJ, "data", "wp7_pharma")
s = requests.Session()

print("=== 1. OSF c6tfx (oncoPredict) file listing ===")
def list_osf(url, depth=0):
    try:
        r = s.get(url, timeout=20)
        if r.status_code != 200:
            print("  OSF status:", r.status_code, url)
            return
        js = r.json()
        for item in js.get("data", []):
            attr = item.get("attributes", {})
            kind = attr.get("kind")
            name = attr.get("name", "")
            sz = attr.get("size") or 0
            if kind == "folder" and depth < 3:
                print("  " * depth + f"[DIR] {name}")
                nxt = item.get("relationships", {}).get("files", {}).get("links", {}).get("related", {}).get("href")
                if nxt:
                    list_osf(nxt, depth + 1)
            elif kind == "file":
                dl = item.get("links", {}).get("download", "")
                print("  " * depth + f"[FILE] {name:45s} {sz/1e6:7.2f} MB | {dl}")
    except Exception as e:
        print("  OSF err:", e)

list_osf("https://api.osf.io/v2/nodes/c6tfx/files/osfstorage/")
# Also check child nodes of c6tfx
try:
    ch = s.get("https://api.osf.io/v2/nodes/c6tfx/children/", timeout=20).json()
    for c in ch.get("data", []):
        print("  [CHILD NODE]", c["id"], c["attributes"].get("title"))
        list_osf(f"https://api.osf.io/v2/nodes/{c['id']}/files/osfstorage/", depth=1)
except Exception as e:
    print("  OSF children err:", e)

print("\n=== 2. BloodCancerMultiOmics2017 exact structures ===")
bdir = os.path.join(DIR, "BloodCancerMultiOmics2017", "data")
mut_obj = rdata.read_rda(os.path.join(bdir, "mutCOM.RData"))["mutCOM"]
print("mutCOM attrs:", [a for a in dir(mut_obj) if not a.startswith("_")])
print("mutCOM assayData keys:", list(mut_obj.assayData.keys()))
first_k = list(mut_obj.assayData.keys())[0]
mut_ex = mut_obj.assayData[first_k]
mut_df = pd.DataFrame(mut_ex.values, index=mut_ex.coords["dim_0"].values, columns=mut_ex.coords["dim_1"].values)
print(f"mutCOM[{first_k}] shape:", mut_df.shape, "rows[:10]:", list(mut_df.index[:10]), "cols[:15]:", list(mut_df.columns[:15]))
if mut_df.shape[0] < mut_df.shape[1] and any(g in mut_df.index for g in ["MYD88", "TP53", "SF3B1"]):
    mut_df = mut_df.T
for g in ["MYD88", "TP53", "NOTCH1", "NOTCH2", "SF3B1", "BRAF", "KRAS", "NRAS", "BIRC3", "ATM", "KLHL6", "CXCR4"]:
    if g in mut_df.columns:
        vc = mut_df[g].value_counts(dropna=False).to_dict()
        print(f"  mutCOM[{g}]: {vc}")

pm = rdata.read_rda(os.path.join(bdir, "patmeta.RData"))["patmeta"]
m_pm = pm.join(mut_df[[c for c in ["MYD88","TP53","NOTCH1","SF3B1","BRAF","KRAS","NRAS","BIRC3"] if c in mut_df.columns]], how="left")
print("\nLPL & MZL & MCL & FL patients in BloodCancerMultiOmics2017:")
print(m_pm[m_pm["Diagnosis"].isin(["LPL", "MZL", "MCL", "FL"])].to_string())
print("\nALL MYD88-mutant patients across ALL diagnoses in BloodCancerMultiOmics2017:")
if "MYD88" in m_pm.columns:
    print(m_pm[m_pm["MYD88"].astype(str).isin(["1", "1.0", "True"])].to_string())

lpd = rdata.read_rda(os.path.join(bdir, "lpdAll.RData"))["lpdAll"]
print("\nlpdAll assayData keys:", list(lpd.assayData.keys()))
lk = list(lpd.assayData.keys())[0]
ex = lpd.assayData[lk]
print("lpdAll shape:", ex.shape)
print("  first 20 rows:", list(ex.coords["dim_0"].values[:20]))
print("  first 10 cols:", list(ex.coords["dim_1"].values[:10]))

# Also check drpar.RData!
drp = rdata.read_rda(os.path.join(bdir, "drpar.RData"))["drpar"]
print("\ndrpar assayData keys:", list(drp.assayData.keys()))
for ak, av in drp.assayData.items():
    print(f"  drpar[{ak}]: shape={getattr(av, 'shape', '?')}")

# Also check exprTreat.RData!
et = rdata.read_rda(os.path.join(bdir, "exprTreat.RData"))
print("\nexprTreat keys:", list(et.keys()))
for k, v in et.items():
    if hasattr(v, "assayData"):
        print(f"  exprTreat.{k}.assayData keys:", list(v.assayData.keys()))
        for ak, av in v.assayData.items():
            print(f"    [{ak}]: shape={getattr(av, 'shape', '?')}")

print("\n=== 3. Sanger CMP MYD88 / CD79B / PRDM1 / NOTCH2 Lymphoid Models ===")
ml = pd.read_csv(os.path.join(DIR, "CMP_model_list_latest.csv.gz"), low_memory=False)
ms = pd.read_csv(os.path.join(DIR, "CMP_mutations_summary_latest.csv.gz"), low_memory=False)
hem_ids = set(ml[ml["tissue"].astype(str).str.contains("Haematopoietic|Lymphoid", case=False, na=False)]["model_id"])
for gene in ["MYD88", "CD79B", "PRDM1", "NOTCH2", "CXCR4"]:
    sub = ms[(ms["gene_symbol"] == gene) & (ms["model_id"].isin(hem_ids))].merge(
        ml[["model_id", "model_name", "cancer_type", "cancer_type_detail", "COSMIC_ID"]], on="model_id", how="left", suffixes=("_mut", "")
    )
    print(f"\n  Hematologic {gene} mutants (n={sub['model_id'].nunique()}):")
    cols = [c for c in ["model_id", "model_name", "cancer_type", "protein_mutation", "COSMIC_ID"] if c in sub.columns]
    print(sub[cols].drop_duplicates().head(25).to_string(index=False))
