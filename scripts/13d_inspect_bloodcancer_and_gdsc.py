"""
Step 13d: Inspect downloaded BloodCancerMultiOmics2017 (Dietrich JCI 2018 primary human ex vivo drug screen)
and Sanger GDSC1/GDSC2 + CMP driver mutations for lymphoid/B-cell malignancies & MYD88 L265P lines.
"""
from pathlib import Path
import os
import tarfile
import pandas as pd
import numpy as np
import rdata

PROJ = str(Path(__file__).resolve().parent.parent)
DIR  = os.path.join(PROJ, "data", "wp7_pharma")

# 1. Extract & inspect BloodCancerMultiOmics2017
tgz = os.path.join(DIR, "BloodCancerMultiOmics2017_1.34.0.tar.gz")
ext_dir = os.path.join(DIR, "BloodCancerMultiOmics2017")
if not os.path.exists(ext_dir):
    with tarfile.open(tgz, "r:gz") as tf:
        tf.extractall(DIR)

data_dir = os.path.join(ext_dir, "data")
print("=== 1. BloodCancerMultiOmics2017 data/ files ===")
rfiles = sorted(os.listdir(data_dir))
for f in rfiles:
    sz = os.path.getsize(os.path.join(data_dir, f)) / 1e6
    print(f"  {f:30s} ({sz:.2f} MB)")

# Load key RData objects via rdata
for fn in ["patmeta.RData", "drugs.RData", "drpar.RData", "lpdAll.RData", "dds.RData"]:
    fp = os.path.join(data_dir, fn)
    if not os.path.exists(fp):
        continue
    try:
        parsed = rdata.parser.parse_file(fp)
        conv = rdata.conversion.convert(parsed)
        print(f"\n--- {fn} keys: {list(conv.keys())} ---")
        for k, v in conv.items():
            print(f"  {k}: type={type(v).__name__}", end="")
            if isinstance(v, pd.DataFrame):
                print(f" shape={v.shape} cols={list(v.columns)[:12]}")
            elif hasattr(v, "shape"):
                print(f" shape={v.shape}")
            elif isinstance(v, dict):
                print(f" dict keys={list(v.keys())[:10]}")
            else:
                print(f" attrs={[a for a in dir(v) if not a.startswith('_')][:10]}")
    except Exception as e:
        print(f"  ERR reading {fn}: {e}")

# Specifically print patmeta diagnosis counts & MYD88 counts!
try:
    pm = rdata.read_rda(os.path.join(data_dir, "patmeta.RData"))["patmeta"]
    print("\n--- patmeta Diagnosis counts ---")
    for col in pm.columns:
        if any(k in col.lower() for k in ["diag", "myd88", "ighv", "tp53", "sf3b1", "notch"]):
            print(f"  {col}: {pm[col].value_counts(dropna=False).to_dict()}")
except Exception as e:
    print("  patmeta detail err:", e)

try:
    dr = rdata.read_rda(os.path.join(data_dir, "drugs.RData"))["drugs"]
    print(f"\n--- drugs table ({dr.shape}) ---")
    print(dr.head(20).to_string())
except Exception as e:
    print("  drugs detail err:", e)

# 2. Inspect Sanger CMP lymphoid cell lines & MYD88 / CD79B / PRDM1 / NOTCH2 mutations
print("\n=== 2. Sanger CMP Lymphoid / Hematologic Cell Lines & MYD88 Mutations ===")
ml = pd.read_csv(os.path.join(DIR, "CMP_model_list_latest.csv.gz"), low_memory=False)
dm = pd.read_csv(os.path.join(DIR, "CMP_driver_mutations_latest.csv"), low_memory=False)
ms = pd.read_csv(os.path.join(DIR, "CMP_mutations_summary_latest.csv.gz"), low_memory=False)
print("CMP model_list shape:", ml.shape)
print("Tissue counts (top 15):", ml["tissue"].value_counts().head(15).to_dict())
hem = ml[ml["tissue"].astype(str).str.contains("Haematopoietic|Lymphoid|Blood|Bone", case=False, na=False)]
print(f"Hematologic/Lymphoid models: {len(hem)}")
print("Cancer types in hem:", hem["cancer_type"].value_counts().head(15).to_dict())

print("\nMYD88 mutations in CMP mutations_summary:")
m88 = ms[ms["gene_symbol"] == "MYD88"].merge(ml[["model_id","model_name","cancer_type","cancer_type_detail","COSMIC_ID"]], on="model_id", how="left")
print(m88[["model_id","model_name","cancer_type","protein_mutation","COSMIC_ID"]].drop_duplicates().to_string())

print("\nCD79B mutations in CMP mutations_summary:")
c79 = ms[ms["gene_symbol"] == "CD79B"].merge(ml[["model_id","model_name","cancer_type","COSMIC_ID"]], on="model_id", how="left")
print(c79[["model_id","model_name","cancer_type","protein_mutation","COSMIC_ID"]].drop_duplicates().head(20).to_string())

# 3. Inspect GDSC screened compounds relevant to hematologic oncology
sc = pd.read_csv(os.path.join(DIR, "screened_compounds_rel_8.5.csv"))
print(f"\n=== 3. GDSC Screened Compounds ({len(sc)}) — Key Hematology Drugs ===")
kw = "ibrutinib|venetoclax|navitoclax|bortezomib|carfilzomib|mg-132|idelalisib|alpelisib|taselisib|pictilisib|copanlisib|buparlisib|dactolisib|nutlin|jq1|otx015|lenalidomide|trametinib|selumetinib|palbociclib|dinaciclib|vorinostat|panobinostat|entinostat|ruxolitinib|fludarabine|doxorubicin|cyclophosphamide|bendamustine|dasatinib|fostamatinib|mk-2206|ipatasertib|azd5363|bcl2|btk|pi3k|syk|irak|proteasome|mdm2|bet|brd"
hits = sc[sc["DRUG_NAME"].astype(str).str.contains(kw, case=False, na=False) | sc["TARGET"].astype(str).str.contains(kw, case=False, na=False)]
print(hits[["DRUG_ID","SCREENING_SITE","DRUG_NAME","TARGET","TARGET_PATHWAY"]].drop_duplicates("DRUG_NAME").head(45).to_string())
