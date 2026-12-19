from pathlib import Path
import json, requests
p = str(Path(__file__).resolve().parent.parent.joinpath('manuscript_hemasphere', 'verified_pubmed_references.json'))
d = json.load(open(p, encoding="utf-8"))

# Search exact PMIDs for Chapuy 2018 Nat Med, Alaggio 2022 WHO5 Lymphoid, Chng 2009 pulmonary MALT, Mondello 2023 Blood WM
queries = {
    "Chapuy2018_DLBCL": "Chapuy[AU] AND Molecular[TI] AND subtypes[TI] AND 2018[DP] NOT Correction[TI]",
    "Alaggio2022_WHO5": "Alaggio[AU] AND Lymphoid[TI] AND 2022[DP]",
    "Chng2009_GSE13314": "Chng[AU] AND MALT[TI] AND (2009[DP] OR 2008[DP] OR 2007[DP] OR 2010[DP])",
    "Mondello2023_WM_Subtypes": "Mondello[AU] AND Waldenstrom[TI] AND (2023[DP] OR 2022[DP] OR 2024[DP])",
}
pmids = {}
for k, q in queries.items():
    ids = requests.get("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi",
                       params={"db": "pubmed", "term": q, "retmax": 1, "retmode": "json"}, timeout=15).json()["esearchresult"]["idlist"]
    if ids:
        pmids[k] = ids[0]

sm = requests.get("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi",
                  params={"db": "pubmed", "id": ",".join(pmids.values()), "retmode": "json"}, timeout=20).json()["result"]
for k, pid in pmids.items():
    rec = sm[pid]
    auths = [a["name"] for a in rec.get("authors", [])]
    astr = (", ".join(auths[:3]) + ", et al") if len(auths) > 6 else ", ".join(auths)
    doi = next((a["value"] for a in rec.get("articleids", []) if a.get("idtype") == "doi"), "")
    vol, iss, pg = rec.get("volume", ""), rec.get("issue", ""), rec.get("pages", "")
    vp = f"{vol}({iss}):{pg}" if (vol and iss and pg) else (f"{vol}:{pg}" if (vol and pg) else vol)
    ama = f"{astr}. {rec['title'].rstrip('.')}. {rec['source']}. {rec['pubdate'].split()[0]};{vp}. doi:{doi}"
    d[k] = {"pmid": pid, "doi": doi, "ama": ama}
    print(f"[OK] {k:26s} | PMID:{pid} | {ama[:115]}")

json.dump(d, open(p, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
