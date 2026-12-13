"""
Step 13a: Audit public hematologic pharmacogenomics & drug-perturbation datasets:
1. Bioconductor BloodCancerMultiOmics2017 (Dietrich JCI 2018 primary human LPL/MZL/DLBCL/CLL/MCL ex vivo 63 drugs + RNA-seq + MYD88!)
2. Sanger GDSC1/GDSC2 Release 8.5 + GDSC1000 RMA expression + Cell Model Passports metadata/mutations/CRISPR
3. NCBI GEO real drug-treatment & drug-resistance cohorts in WM / MZL / MYD88+ ABC-DLBCL
"""
import importlib.util
import re
import requests

print("=== 1. Local Python package availability ===")
for m in ["rdata", "pyreadr", "openpyxl", "scipy", "sklearn", "statsmodels", "requests"]:
    print(f"  {m:15s}: {importlib.util.find_spec(m) is not None}")

session = requests.Session()
session.headers.update({"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"})

def check_url(name, url):
    try:
        r = session.head(url, allow_redirects=True, timeout=20)
        sz = r.headers.get("Content-Length", "?")
        sz_mb = f"{int(sz)/1e6:.2f} MB" if sz.isdigit() else sz
        print(f"  [{r.status_code}] {name:42s} | {sz_mb:12s} | {r.url}")
        return r.status_code == 200, r.url
    except Exception as e:
        print(f"  [ERR] {name:42s} | {e}")
        return False, url

print("\n=== 2. Bioconductor BloodCancerMultiOmics2017 (Primary Human Ex Vivo Drug Screen) ===")
try:
    r = session.get("https://bioconductor.org/packages/release/data/experiment/html/BloodCancerMultiOmics2017.html", timeout=20)
    m = re.search(r'href="\.\./(src/contrib/BloodCancerMultiOmics2017_[^"]+\.tar\.gz)"', r.text)
    if m:
        bioc_url = "https://bioconductor.org/packages/release/data/experiment/" + m.group(1)
        check_url("BloodCancerMultiOmics2017 tarball", bioc_url)
    else:
        print("  Could not parse tarball link from Bioconductor page; status=", r.status_code)
except Exception as e:
    print("  Bioconductor probe error:", e)

print("\n=== 3. Sanger GDSC1 / GDSC2 / Expression / Cell Model Passports ===")
urls = [
    ("GDSC2 fitted dose response (8.5)", "https://cog.sanger.ac.uk/cancerrxgene/GDSC_release8.5/GDSC2_fitted_dose_response_27Oct23.xlsx"),
    ("GDSC1 fitted dose response (8.5)", "https://cog.sanger.ac.uk/cancerrxgene/GDSC_release8.5/GDSC1_fitted_dose_response_27Oct23.xlsx"),
    ("GDSC screened compounds", "https://cog.sanger.ac.uk/cancerrxgene/GDSC_release8.5/screened_compounds_rel_8.5.csv"),
    ("GDSC Cell_Lines_Details", "https://cog.sanger.ac.uk/cancerrxgene/GDSC_release8.5/Cell_Lines_Details.xlsx"),
    ("GDSC1000 RMA basal expression", "https://www.cancerrxgene.org/gdsc1000/GDSC1000_WebResources/Data/preprocessed/Cell_line_RMA_proc_basalExp.txt.zip"),
    ("CMP model_list latest", "https://cog.sanger.ac.uk/cmp/download/model_list_latest.csv.gz"),
    ("CMP mutations_summary latest", "https://cog.sanger.ac.uk/cmp/download/mutations_summary_latest.csv.gz"),
    ("CMP CRISPR gene_score (Project Score)", "https://cog.sanger.ac.uk/cmp/download/Project_Score_combined_Sanger_v1_Broad_20Q2_20210311.zip"),
    ("CMP CRISPR binary/scaled latest", "https://cog.sanger.ac.uk/cmp/download/CRISPR_gene_effect.csv.gz"),
]
for name, url in urls:
    check_url(name, url)

print("\n=== 4. NCBI GEO Real Drug-Perturbation / Resistance Cohorts ===")
queries = [
    '(ibrutinib OR zanubrutinib OR acalabrutinib) AND (Waldenstrom OR lymphoplasmacytic OR "marginal zone" OR MALT OR SMZL) AND gse[ETYP]',
    '(ibrutinib OR venetoclax OR bortezomib OR idelalisib OR copanlisib) AND (MYD88 OR TMD8 OR HBL1 OR "OCI-Ly10" OR "OCI-Ly3" OR BCWM OR MWCL OR "Karpas-1718") AND gse[ETYP]',
    '(bortezomib OR venetoclax OR idelalisib OR copanlisib OR lenalidomide) AND (Waldenstrom OR "marginal zone" OR SMZL OR MALT) AND gse[ETYP]',
]
seen = set(["GSE93985", "GSE83150", "GSE73756"])
for q in queries:
    try:
        r = session.get("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi",
                        params={"db": "gds", "term": q, "retmax": 25, "retmode": "json"}, timeout=20).json()
        ids = r.get("esearchresult", {}).get("idlist", [])
        if ids:
            s = session.get("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi",
                            params={"db": "gds", "id": ",".join(ids), "retmode": "json"}, timeout=20).json()
            for uid in ids:
                rec = s.get("result", {}).get(uid, {})
                acc = rec.get("accession", "")
                if acc.startswith("GSE") and acc not in seen:
                    seen.add(acc)
                    print(f"  {acc:10s} | n={str(rec.get('n_samples','?')):4s} | {rec.get('gdsType','')[:22]:22s} | {rec.get('title','')[:110]}")
    except Exception as e:
        print("  GEO query error:", e)

print("\n--- Direct check of GSE93985, GSE83150, GSE73756 ---")
for gse in ["GSE93985", "GSE83150", "GSE73756"]:
    try:
        r = session.get("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi",
                        params={"db": "gds", "term": f"{gse}[ACCN] AND gse[ETYP]", "retmode": "json"}, timeout=20).json()
        ids = r.get("esearchresult", {}).get("idlist", [])
        if ids:
            s = session.get("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi",
                            params={"db": "gds", "id": ids[0], "retmode": "json"}, timeout=20).json()
            rec = s["result"][ids[0]]
            print(f"  {gse:10s} | n={str(rec.get('n_samples','?')):4s} | {rec.get('gdsType','')[:26]:26s} | {rec.get('title','')[:115]}")
    except Exception as e:
        print(f"  {gse} err:", e)
