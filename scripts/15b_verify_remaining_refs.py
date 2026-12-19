"""
Step 15b: Verify ALL remaining foundational, dataset, and methodological references via
Europe PMC REST API (fast, reliable, returns exact PMID, DOI, authors, journal, vol, issue, pages).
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
    "Treon2012_MYD88_WM":          'AUTH:"Treon" AND TITLE:"MYD88 L265P somatic mutation" AND PUB_YEAR:2012',
    "Hunter2014_WGS_WM":           'AUTH:"Hunter" AND TITLE:"genomic landscape of Waldenstrom" AND PUB_YEAR:2014',
    "Ngo2011_MYD88_DLBCL":         'AUTH:"Ngo" AND TITLE:"Oncogenically active MYD88 mutations" AND PUB_YEAR:2011',
    "Phelan2018_MyTBCR":           'AUTH:"Phelan" AND TITLE:"multiprotein supercomplex" AND PUB_YEAR:2018',
    "Yang2016_HCK_WM":             'AUTH:"Yang" AND TITLE:"HCK" AND TITLE:"MYD88" AND PUB_YEAR:2016',
    "Treon2015_Ibrutinib_WM":      'AUTH:"Treon" AND TITLE:"Ibrutinib in previously treated" AND PUB_YEAR:2015',
    "Tam2020_ASPEN_Zanu":          'AUTH:"Tam" AND TITLE:"zanubrutinib vs ibrutinib" AND PUB_YEAR:2020',
    "Castillo2022_Venetoclax_WM":  'AUTH:"Castillo" AND TITLE:"Venetoclax in Previously Treated" AND PUB_YEAR:2022',
    "Hunter2016_Transcriptome_WM": 'AUTH:"Hunter" AND TITLE:"Transcriptome sequencing" AND TITLE:"Waldenstrom" AND PUB_YEAR:2016',
    "Mondello2023_WM_Subtypes":    'AUTH:"Mondello" AND TITLE:"Waldenstrom" AND (PUB_YEAR:2023 OR PUB_YEAR:2024)',
    "Alaggio2022_WHO5":            'AUTH:"Alaggio" AND TITLE:"5th edition of the World Health Organization" AND PUB_YEAR:2022',
    "Bonfiglio2022_SMZL":          'AUTH:"Bonfiglio" AND TITLE:"Genetic and phenotypic attributes of splenic marginal zone" AND PUB_YEAR:2022',
    "Zucca2020_MZL_ESMO":          'AUTH:"Zucca" AND TITLE:"Marginal zone lymphomas" AND TITLE:"ESMO" AND PUB_YEAR:2020',
    "Schmitz2018_DLBCL":           'AUTH:"Schmitz" AND TITLE:"Genetics and Pathogenesis of Diffuse Large" AND PUB_YEAR:2018',
    "Chapuy2018_DLBCL":            'AUTH:"Chapuy" AND TITLE:"Molecular subtypes of diffuse large" AND PUB_YEAR:2018',
    "Wright2020_LymphGen":         'AUTH:"Wright" AND TITLE:"Probabilistic Classification Tool for Genetic Subtypes" AND PUB_YEAR:2020',
    "Chohan2024_GSE232994":        'AUTH:"Chohan" AND TITLE:"IgM" AND (PUB_YEAR:2024 OR PUB_YEAR:2023)',
    "Gutierrez2007_GSE9656":       'AUTH:"Gutierrez" AND TITLE:"Gene expression profiling" AND TITLE:"Waldenstrom" AND PUB_YEAR:2007',
    "Chng2009_GSE13314":           'AUTH:"Chng" AND TITLE:"MALT" AND TITLE:"pulmonary" AND (PUB_YEAR:2009 OR PUB_YEAR:2008 OR PUB_YEAR:2006)',
    "Dietrich2018_PACE":           'AUTH:"Dietrich" AND TITLE:"Drug-perturbation-based stratification of blood cancer" AND PUB_YEAR:2018',
    "Schubert2018_PROGENy":        'AUTH:"Schubert" AND TITLE:"Perturbation-response genes reveal signaling footprints" AND PUB_YEAR:2018',
    "MullerDott2023_CollecTRI":    'AUTH:"Muller-Dott" AND TITLE:"Expanding the coverage of regulons" AND PUB_YEAR:2023',
    "Badia2022_decoupleR":         'AUTH:"Badia-i-Mompel" AND TITLE:"decoupleR" AND PUB_YEAR:2022',
    "Korsunsky2019_Harmony":       'AUTH:"Korsunsky" AND TITLE:"Fast, sensitive and accurate integration" AND PUB_YEAR:2019',
    "Lakens2017_TOST":             'AUTH:"Lakens" AND TITLE:"Equivalence Tests" AND PUB_YEAR:2017',
    "Yang2013_GDSC":               'AUTH:"Yang" AND TITLE:"Genomics of Drug Sensitivity in Cancer" AND PUB_YEAR:2013',
    "Maeser2021_oncoPredict":      'AUTH:"Maeser" AND TITLE:"oncoPredict" AND PUB_YEAR:2021',
    "Behan2019_ProjectScore":      'AUTH:"Behan" AND TITLE:"Prioritization of cancer therapeutic targets" AND PUB_YEAR:2019',
    "Pacini2024_ProjectScore2":    'AUTH:"Pacini" AND TITLE:"comprehensive clinically informed map of dependencies" AND PUB_YEAR:2024',
    "Mandelbaum2010_PRDM1_DLBCL":  'AUTH:"Mandelbaum" AND TITLE:"BLIMP1 is a tumor suppressor gene" AND PUB_YEAR:2010',
    "Calado2010_PRDM1_DLBCL":      'AUTH:"Calado" AND TITLE:"Constitutive canonical NF-kappaB" AND PUB_YEAR:2010',
    "Nutt2015_PlasmaCell":         'AUTH:"Nutt" AND TITLE:"generation of antibody-secreting plasma cells" AND PUB_YEAR:2015',
    "Gopal2014_Idelalisib":        'AUTH:"Gopal" AND TITLE:"PI3Kdelta Inhibition by Idelalisib" AND PUB_YEAR:2014',
    "GSE183030_NanoString":        'TITLE:"small B-cell" AND TITLE:"NanoString" AND (PUB_YEAR:2021 OR PUB_YEAR:2022 OR PUB_YEAR:2023)',
    "GSE25638_SMZL":               'AUTH:"Rinaldi" AND TITLE:"splenic marginal zone" AND (PUB_YEAR:2011 OR PUB_YEAR:2012)',
    "GSE146814_NMZL":              'AUTH:"Spina" OR (TITLE:"nodal marginal zone" AND TITLE:"expression" AND (PUB_YEAR:2020 OR PUB_YEAR:2021))',
    "GSE93156_TMD8_Idela":         'AUTH:"Iyengar" OR (TITLE:"TMD8" AND TITLE:"idelalisib") OR (TITLE:"Acquired Resistance" AND TITLE:"Idelalisib" AND TITLE:"Lymphoma")',
}

for key, q in QUERIES.items():
    if key in results:
        continue
    try:
        r = s.get("https://www.ebi.ac.uk/europepmc/webservices/rest/search",
                  params={"query": q, "format": "json", "pageSize": 2, "resultType": "core"}, timeout=20).json()
        hits = r.get("resultList", {}).get("result", [])
        if not hits:
            print(f"[MISS] {key}")
            continue
        rec = hits[0]
        pmid = rec.get("pmid", "")
        doi  = rec.get("doi", "")
        title = rec.get("title", "").rstrip(".")
        ji = rec.get("journalInfo", {})
        j_abbrev = ji.get("journal", {}).get("medlineAbbreviation") or ji.get("journal", {}).get("title", "")
        year = str(ji.get("yearOfPublication", rec.get("pubYear", "")))
        vol  = str(ji.get("volume", "") or "")
        iss  = str(ji.get("issue", "") or "")
        pages = str(rec.get("pageInfo", "") or "")
        alist = rec.get("authorList", {}).get("author", [])
        anames = []
        for a in alist:
            ln = a.get("lastName", "")
            ini = a.get("initials", "")
            if ln:
                anames.append(f"{ln} {ini}".strip())
        if len(anames) > 6:
            auth_str = ", ".join(anames[:3]) + ", et al"
        else:
            auth_str = ", ".join(anames) if anames else rec.get("authorString", "").rstrip(".")
        vp = f"{vol}({iss}):{pages}" if (vol and iss and pages) else (f"{vol}:{pages}" if (vol and pages) else vol)
        ama = f"{auth_str}. {title}. {j_abbrev}. {year};{vp}. doi:{doi}" if doi else f"{auth_str}. {title}. {j_abbrev}. {year};{vp}. PMID:{pmid}"
        results[key] = {"pmid": pmid, "doi": doi, "ama": ama}
        print(f"[OK]   {key:28s} | PMID:{pmid:9s} | {ama[:105]}")
        time.sleep(0.15)
    except Exception as e:
        print(f"[ERR]  {key}: {e}")

with open(ref_path, "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2, ensure_ascii=False)
print(f"\nTotal verified PubMed/EuropePMC references: {len(results)}")
