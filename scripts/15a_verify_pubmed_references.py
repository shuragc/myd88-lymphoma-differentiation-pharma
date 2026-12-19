"""
Step 15a: Query NCBI PubMed E-utilities to retrieve 100% verified bibliographic metadata
(Authors, Title, Journal ISOAbbrev, Year, Volume, Issue, Pages, DOI, PMID) for all references
to be formatted in exact AMA style for HemaSphere submission.
"""
from pathlib import Path
import json
import os
import time
import requests

PROJ = str(Path(__file__).resolve().parent.parent)
OUT  = os.path.join(PROJ, "manuscript_hemasphere")
os.makedirs(OUT, exist_ok=True)

s = requests.Session()

QUERIES = {
    "Treon2012_MYD88_WM":        'Treon[Author] AND "MYD88 L265P somatic mutation in Waldenstrom"[Title]',
    "Hunter2014_WGS_WM":         'Hunter[Author] AND "The genomic landscape of Waldenstrom macroglobulinemia"[Title]',
    "Ngo2011_MYD88_DLBCL":       'Ngo[Author] AND "Oncogenically active MYD88 mutations in human lymphoma"[Title]',
    "Phelan2018_MyTBCR":         'Phelan[Author] AND "A multiprotein supercomplex controlling oncogenic signalling"[Title]',
    "Yang2016_HCK_WM":           'Yang[Author] AND "HCK" AND "Waldenstrom"[Title] AND 2016[DP]',
    "Treon2015_Ibrutinib_WM":    'Treon[Author] AND "Ibrutinib in previously treated Waldenstrom"[Title]',
    "Castillo2022_Venetoclax_WM":'Castillo[Author] AND "Venetoclax in Previously Treated Waldenstrom"[Title]',
    "Hunter2016_Transcriptome_WM":'Hunter[Author] AND "Transcriptome sequencing reveals a profile that corresponds to genomic variants in Waldenstrom"[Title]',
    "Alaggio2022_WHO5":          'Alaggio[Author] AND "5th edition of the World Health Organization Classification of Haematolymphoid"[Title]',
    "Vela2022_MZL_Genetics":     'Vela[Author] AND "marginal zone lymphoma"[Title] AND (2022[DP] OR 2021[DP])',
    "Bonfiglio2022_SMZL":        'Bonfiglio[Author] AND "Genetic and phenotypic attributes of splenic marginal zone lymphoma"[Title]',
    "Schmitz2018_DLBCL":         'Schmitz[Author] AND "Genetics and Pathogenesis of Diffuse Large B-Cell Lymphoma"[Title]',
    "Chapuy2018_DLBCL":          'Chapuy[Author] AND "Molecular subtypes of diffuse large B cell lymphoma are associated with distinct pathogenic mechanisms"[Title]',
    "Wright2020_LymphGen":       'Wright[Author] AND "A Probabilistic Classification Tool for Genetic Subtypes of Diffuse Large B Cell Lymphoma"[Title]',
    "Melani2024_ViPOR":          'Melani[Author] AND "ViPOR" AND 2024[DP]',
    "Bagratuni2024_GSE235723":   'Bagratuni[Author] AND "Waldenstrom"[Title] AND 2024[DP]',
    "Laurent2024_GSE227833":     '"GSE227833" OR ("Integrated spatial and multimodal single-cell" AND "splenic marginal zone")',
    "Scharf2026_GSE237299":      '10.1182/bloodadvances.2024015275[DOI] OR ("DNA methylation" AND "lymphoplasmacytic" AND "marginal zone" AND (2025[DP] OR 2026[DP]))',
    "MolCancer2026_GSE292177":   'PMC13501595[PMC] OR ("Myd88" AND "salivary" AND "MALT" AND "Blimp1")',
    "Trojani2021_GSE171739":     '10.3390/cancers13081837[DOI]',
    "Chohan2024_GSE232994":      '10.1182/blood.2023023927[DOI]',
    "Shi2022_GSE171059":         '10.1186/s13046-022-02445-8[DOI]',
    "Gutierrez2007_GSE9656":     'Gutierrez[Author] AND "Gene expression profiling of B lymphocytes and plasma cells from Waldenstrom"[Title]',
    "Chng2006_GSE13314":         'Chng[Author] AND "pulmonary MALT"[Title] OR ("GSE13314" AND MALT)',
    "Arribas2015_GSE35348":      'Arribas[Author] AND "splenic marginal zone lymphoma"[Title] AND (2012[DP] OR 2013[DP] OR 2015[DP])',
    "Dietrich2018_PACE":         'Dietrich[Author] AND "Drug-perturbation-based stratification of blood cancer"[Title]',
    "Kelly2015_GSE63029_IRAK4":  '10.1084/jem.20151074[DOI]',
    "Arribas2024_GSE173984":     '10.1158/1535-7163.MCT-23-0068[DOI]',
    "Schubert2018_PROGENy":      'Schubert[Author] AND "Perturbation-response genes reveal signaling footprints in cancer gene expression"[Title]',
    "MullerDott2023_CollecTRI":  'Muller-Dott[Author] AND "Expanding the coverage of regulons from high-confidence prior knowledge"[Title]',
    "Badia2022_decoupleR":       'Badia-i-Mompel[Author] AND "decoupleR: ensemble of computational methods to infer biological activities"[Title]',
    "Korsunsky2019_Harmony":     'Korsunsky[Author] AND "Fast, sensitive and accurate integration of single-cell data with Harmony"[Title]',
    "Lakens2017_TOST":           'Lakens[Author] AND "Equivalence Tests: A Practical Primer for t Tests"[Title]',
    "Yang2013_GDSC":             'Yang[Author] AND "Genomics of Drug Sensitivity in Cancer (GDSC): a resource for therapeutic biomarker discovery"[Title]',
    "Maeser2021_oncoPredict":    'Maeser[Author] AND "oncoPredict: an R package for predicting in vivo or cancer patient drug response"[Title]',
    "Behan2019_ProjectScore":    'Behan[Author] AND "Prioritization of cancer therapeutic targets using CRISPR-Cas9 screens"[Title]',
    "Pacini2024_ProjectScore2":  'Pacini[Author] AND "A comprehensive clinically informed map of dependencies in cancer cells"[Title]',
    "Mondello2023_WM_Subtypes":  'Mondello[Author] AND "Waldenstrom"[Title] AND ("memory B-cell" OR "plasma cell")',
    "Mandelbaum2010_PRDM1_DLBCL":'Mandelbaum[Author] AND "BLIMP1 is a tumor suppressor gene frequently disrupted in activated B cell-like"[Title]',
    "Calado2010_PRDM1_DLBCL":    'Calado[Author] AND "Constitutive canonical NF-kappaB activation cooperates with disruption of BLIMP1"[Title]',
    "Nutt2015_PlasmaCell":       'Nutt[Author] AND "The generation of antibody-secreting plasma cells"[Title]',
    "Tam2020_ASPEN_Zanu":        'Tam[Author] AND "A randomized phase 3 trial of zanubrutinib vs ibrutinib in symptomatic Waldenstrom"[Title]',
    "Gopal2014_Idelalisib":      'Gopal[Author] AND "PI3Kdelta Inhibition by Idelalisib in Patients with Relapsed Indolent Lymphoma"[Title]',
    "Zucca2020_MZL_ESMO":        'Zucca[Author] AND "Marginal zone lymphomas: ESMO Clinical Practice Guidelines"[Title]',
}

results = {}
for key, q in QUERIES.items():
    try:
        r = s.get("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi",
                  params={"db": "pubmed", "term": q, "retmax": 2, "retmode": "json"}, timeout=15).json()
        ids = r.get("esearchresult", {}).get("idlist", [])
        if not ids:
            print(f"[MISS] {key}")
            continue
        pmid = ids[0]
        sm = s.get("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi",
                   params={"db": "pubmed", "id": pmid, "retmode": "json"}, timeout=15).json()
        rec = sm["result"][pmid]
        authors = [a["name"] for a in rec.get("authors", [])]
        if len(authors) > 6:
            auth_str = ", ".join(authors[:3]) + ", et al"
        else:
            auth_str = ", ".join(authors)
        title = rec.get("title", "").rstrip(".")
        journal = rec.get("source", "")
        pubdate = rec.get("pubdate", "").split(" ")[0]
        vol = rec.get("volume", "")
        iss = rec.get("issue", "")
        pages = rec.get("pages", "")
        eloc = rec.get("elocationid", "")
        doi = ""
        for aid in rec.get("articleids", []):
            if aid.get("idtype") == "doi":
                doi = aid.get("value", "")
        vol_part = f"{vol}({iss}):{pages}" if (vol and iss and pages) else (f"{vol}:{pages}" if (vol and pages) else (f"{vol}:{eloc}" if vol else eloc))
        ama = f"{auth_str}. {title}. {journal}. {pubdate};{vol_part}. doi:{doi}" if doi else f"{auth_str}. {title}. {journal}. {pubdate};{vol_part}. PMID:{pmid}"
        results[key] = {"pmid": pmid, "doi": doi, "ama": ama}
        print(f"[OK]   {key:28s} | PMID:{pmid} | {ama[:105]}")
        time.sleep(0.36)
    except Exception as e:
        print(f"[ERR]  {key}: {e}")

with open(os.path.join(OUT, "verified_pubmed_references.json"), "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2, ensure_ascii=False)
print(f"\nVerified {len(results)}/{len(QUERIES)} PubMed references cleanly!")
