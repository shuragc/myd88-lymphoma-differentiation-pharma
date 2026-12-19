"""Fetch PMC open-access XML for key cohort papers and extract MYD88/CXCR4/genotype details."""
from pathlib import Path
import os
import re
import time
import requests

OUT_DIR = str(Path(__file__).resolve().parent.parent.joinpath('data', 'metadata', 'pmc_texts'))
os.makedirs(OUT_DIR, exist_ok=True)

pmcids = {
    "PMC9042706": "GSE183030_NanoString_SBCLN",
    "PMC9338531": "GSE171059_OAML_Shi2022",
    "PMC13704341": "GSE296167_WM_Multiome_Gagler2025",
    "PMC13501595": "GSE292177_MYD88_Celay2026",
    "PMC7225304": "GSE146814_SMZL_2020",
    "PMC9855408": "GSE218618_ConjMALT_Wolf2023",
}

for pmc, tag in pmcids.items():
    print(f"\n================ {pmc} ({tag}) ================", flush=True)
    url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
    try:
        r = requests.get(url, params={"db": "pmc", "id": pmc, "retmode": "xml"}, timeout=45)
        r.raise_for_status()
        xml = r.text
        with open(os.path.join(OUT_DIR, f"{pmc}_{tag}.xml"), "w", encoding="utf-8") as f:
            f.write(xml)
        # Strip XML tags for quick text scanning
        txt = re.sub(r"<[^>]+>", " ", xml)
        txt = re.sub(r"\s+", " ", txt)
        print(f"XML len={len(xml):,} | text len={len(txt):,}")
        for kw in ["MYD88", "L265P", "CXCR4", "NOTCH2", "KLF2", "homing", "ITGB7", "S1PR1", "Salivary", "MALT", "MZL"]:
            matches = [m.start() for m in re.finditer(kw, txt, re.I)]
            if matches:
                print(f"  [{kw}] count={len(matches)}")
                if kw in ("MYD88", "L265P", "CXCR4", "Salivary"):
                    for pos in matches[:3]:
                        snip = txt[max(0, pos-100):min(len(txt), pos+180)]
                        print(f"    -> ...{snip}...")
    except Exception as e:
        print(f"  ERROR: {e}")
    time.sleep(0.5)
