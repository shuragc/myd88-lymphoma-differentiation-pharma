"""
Step 15b: Fast PubMed E-utilities batch verification (unquoted keyword queries + single esummary call).
"""
from pathlib import Path
import json
import os
import time
import requests

PROJ = str(Path(__file__).resolve().parent.parent)
OUT  = os.path.join(PROJ, "manuscript_hemasphere")
ref_path = os.path.join(OUT, "verified_pubmed_references.json")
with open(ref_path, "r", encoding="utf-8") as f:
    results = json.load(f)

s = requests.Session()
QUERIES = {
    "Treon2012_MYD88_WM":          "Treon[AU] AND MYD88[TI] AND L265P[TI] AND 2012[DP]",
    "Hunter2014_WGS_WM":           "Hunter[AU] AND genomic[TI] AND landscape[TI] AND CXCR4[TI] AND 2014[DP]",
    "Ngo2011_MYD88_DLBCL":         "Ngo[AU] AND Oncogenically[TI] AND MYD88[TI] AND 2011[DP]",
    "Phelan2018_MyTBCR":           "Phelan[AU] AND multiprotein[TI] AND supercomplex[TI] AND 2018[DP]",
    "Yang2016_HCK_WM":             "Yang[AU] AND HCK[TI] AND MYD88[TI] AND 2016[DP]",
    "Treon2015_Ibrutinib_WM":      "Treon[AU] AND Ibrutinib[TI] AND previously[TI] AND 2015[DP]",
    "Tam2020_ASPEN_Zanu":          "Tam[AU] AND zanubrutinib[TI] AND ibrutinib[TI] AND 2020[DP]",
    "Castillo2022_Venetoclax_WM":  "Castillo[AU] AND Venetoclax[TI] AND Previously[TI] AND 2022[DP]",
    "Hunter2016_Transcriptome_WM": "Hunter[AU] AND Transcriptome[TI] AND sequencing[TI] AND 2016[DP]",
    "Alaggio2022_WHO5":            "Alaggio[AU] AND 5th[TI] AND World[TI] AND Health[TI] AND 2022[DP]",
    "Bonfiglio2022_SMZL":          "Bonfiglio[AU] AND Genetic[TI] AND splenic[TI] AND marginal[TI] AND 2022[DP]",
    "Zucca2020_MZL_ESMO":          "Zucca[AU] AND Marginal[TI] AND ESMO[TI] AND 2020[DP]",
    "Schmitz2018_DLBCL":           "Schmitz[AU] AND Genetics[TI] AND Pathogenesis[TI] AND Diffuse[TI] AND 2018[DP]",
    "Chapuy2018_DLBCL":            "Chapuy[AU] AND Molecular[TI] AND subtypes[TI] AND diffuse[TI] AND 2018[DP]",
    "Wright2020_LymphGen":         "Wright[AU] AND Probabilistic[TI] AND Classification[TI] AND Diffuse[TI] AND 2020[DP]",
    "Chohan2024_GSE232994":        "Chohan[AU] AND IgM[TI] AND methylation[TI] AND (2024[DP] OR 2023[DP])",
    "Gutierrez2007_GSE9656":       "Gutierrez[AU] AND Gene[TI] AND expression[TI] AND plasma[TI] AND 2007[DP]",
    "Chng2009_GSE13314":           "Chng[AU] AND pulmonary[TI] AND MALT[TI]",
    "Dietrich2018_PACE":           "Dietrich[AU] AND stratification[TI] AND blood[TI] AND cancer[TI] AND 2018[DP]",
    "Schubert2018_PROGENy":        "Schubert[AU] AND Perturbation-response[TI] AND signaling[TI] AND 2018[DP]",
    "MullerDott2023_CollecTRI":    "regulons[TI] AND high-confidence[TI] AND transcription[TI] AND 2023[DP]",
    "Badia2022_decoupleR":         "decoupleR[TI] AND computational[TI] AND 2022[DP]",
    "Korsunsky2019_Harmony":       "Korsunsky[AU] AND Harmony[TI] AND single-cell[TI] AND 2019[DP]",
    "Lakens2017_TOST":             "Lakens[AU] AND Equivalence[TI] AND Primer[TI] AND 2017[DP]",
    "Yang2013_GDSC":               "Yang[AU] AND Genomics[TI] AND Sensitivity[TI] AND Cancer[TI] AND 2013[DP]",
    "Maeser2021_oncoPredict":      "Maeser[AU] AND oncoPredict[TI] AND 2021[DP]",
    "Behan2019_ProjectScore":      "Behan[AU] AND Prioritization[TI] AND CRISPR-Cas9[TI] AND 2019[DP]",
    "Pacini2024_ProjectScore2":    "Pacini[AU] AND comprehensive[TI] AND dependencies[TI] AND 2024[DP]",
    "Mandelbaum2010_PRDM1_DLBCL":  "Mandelbaum[AU] AND BLIMP1[TI] AND tumor[TI] AND 2010[DP]",
    "Calado2010_PRDM1_DLBCL":      "Calado[AU] AND BLIMP1[TI] AND NF-kappaB[TI] AND 2010[DP]",
    "Nutt2015_PlasmaCell":         "Nutt[AU] AND generation[TI] AND plasma[TI] AND cells[TI] AND 2015[DP]",
    "Gopal2014_Idelalisib":        "Gopal[AU] AND Idelalisib[TI] AND Indolent[TI] AND 2014[DP]",
    "Mondello2023_WM_Subtypes":    "Mondello[AU] AND multiomics[TI] OR (Ansell[AU] AND memory[TI] AND Waldenstrom[TI])",
    "Rinaldi2011_GSE25638":        "Rinaldi[AU] AND splenic[TI] AND marginal[TI] AND (2011[DP] OR 2010[DP])",
}

key2pmid = {}
for key, q in QUERIES.items():
    if key in results:
        continue
    for att in range(3):
        try:
            r = s.get("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi",
                      params={"db": "pubmed", "term": q, "retmax": 1, "retmode": "json"}, timeout=15).json()
            ids = r.get("esearchresult", {}).get("idlist", [])
            if ids:
                key2pmid[key] = ids[0]
            else:
                print(f"[MISS] {key}", flush=True)
            break
        except Exception as e:
            time.sleep(1.0)
    time.sleep(0.36)

if key2pmid:
    pmids = list(set(key2pmid.values()))
    sm = s.get("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi",
               params={"db": "pubmed", "id": ",".join(pmids), "retmode": "json"}, timeout=25).json()
    for key, pmid in key2pmid.items():
        rec = sm.get("result", {}).get(pmid, {})
        if not rec:
            continue
        authors = [a["name"] for a in rec.get("authors", [])]
        auth_str = (", ".join(authors[:3]) + ", et al") if len(authors) > 6 else ", ".join(authors)
        title = rec.get("title", "").rstrip(".")
        journal = rec.get("source", "")
        year = rec.get("pubdate", "").split(" ")[0]
        vol = rec.get("volume", "")
        iss = rec.get("issue", "")
        pages = rec.get("pages", "")
        doi = ""
        for aid in rec.get("articleids", []):
            if aid.get("idtype") == "doi":
                doi = aid.get("value", "")
        vp = f"{vol}({iss}):{pages}" if (vol and iss and pages) else (f"{vol}:{pages}" if (vol and pages) else vol)
        ama = f"{auth_str}. {title}. {journal}. {year};{vp}. doi:{doi}" if doi else f"{auth_str}. {title}. {journal}. {year};{vp}. PMID:{pmid}"
        results[key] = {"pmid": pmid, "doi": doi, "ama": ama}
        print(f"[OK]   {key:28s} | PMID:{pmid} | {ama[:105]}", flush=True)

with open(ref_path, "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2, ensure_ascii=False)
print(f"\nTOTAL VERIFIED PUBMED REFERENCES: {len(results)}", flush=True)
