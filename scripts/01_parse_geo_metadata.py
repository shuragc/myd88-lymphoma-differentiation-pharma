"""Parse downloaded GEO series_matrix.txt.gz files and summarize sample metadata + supplementary URLs."""
from pathlib import Path
import gzip
import glob
import os
import re
import json
from collections import Counter

META_DIR = str(Path(__file__).resolve().parent.parent.joinpath('data', 'metadata'))
OUT_SUMMARY = os.path.join(META_DIR, "geo_metadata_audit.txt")
OUT_SAMPLES = os.path.join(META_DIR, "geo_samples_parsed.tsv")

def parse_series_matrix(path):
    series_info = {"file": os.path.basename(path), "supp_files": [], "title": "", "gse": ""}
    sample_cols = {}
    char_rows = []
    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.rstrip("\r\n")
            if line.startswith("!series_matrix_table_begin"):
                break
            if line.startswith("!Series_title"):
                series_info["title"] = line.split("\t", 1)[1].strip('"')
            elif line.startswith("!Series_geo_accession"):
                series_info["gse"] = line.split("\t", 1)[1].strip('"')
            elif line.startswith("!Series_supplementary_file"):
                series_info["supp_files"].append(line.split("\t", 1)[1].strip('"'))
            elif line.startswith("!Sample_"):
                parts = line.split("\t")
                key = parts[0]
                vals = [v.strip('"') for v in parts[1:]]
                if key == "!Sample_characteristics_ch1":
                    char_rows.append(vals)
                elif key in ("!Sample_geo_accession", "!Sample_title", "!Sample_source_name_ch1",
                             "!Sample_organism_ch1", "!Sample_library_strategy", "!Sample_supplementary_file_1",
                             "!Sample_supplementary_file_2", "!Sample_supplementary_file_3"):
                    sample_cols[key] = vals
    n = len(sample_cols.get("!Sample_geo_accession", []))
    samples = []
    for i in range(n):
        rec = {
            "gse": series_info["gse"],
            "file": series_info["file"],
            "gsm": sample_cols.get("!Sample_geo_accession", [""]*n)[i],
            "title": sample_cols.get("!Sample_title", [""]*n)[i],
            "source": sample_cols.get("!Sample_source_name_ch1", [""]*n)[i],
            "organism": sample_cols.get("!Sample_organism_ch1", [""]*n)[i],
            "strategy": sample_cols.get("!Sample_library_strategy", [""]*n)[i],
            "supp1": sample_cols.get("!Sample_supplementary_file_1", [""]*n)[i] if "!Sample_supplementary_file_1" in sample_cols else "",
        }
        chars = []
        for row in char_rows:
            if i < len(row) and row[i]:
                chars.append(row[i])
        rec["characteristics"] = " | ".join(chars)
        samples.append(rec)
    return series_info, samples

files = sorted(glob.glob(os.path.join(META_DIR, "*series_matrix.txt.gz")))
all_samples = []
report_lines = []

for fp in files:
    try:
        info, samples = parse_series_matrix(fp)
    except Exception as e:
        report_lines.append(f"ERROR parsing {os.path.basename(fp)}: {e}")
        continue
    all_samples.extend(samples)
    report_lines.append(f"============================================================")
    report_lines.append(f"{info['gse']} ({info['file']}) | n_samples={len(samples)}")
    report_lines.append(f"Title: {info['title']}")
    report_lines.append(f"Series Supp Files ({len(info['supp_files'])}):")
    for sf in info["supp_files"]:
        report_lines.append(f"  - {sf}")
    # Check keywords in characteristics/titles
    myd_hits = [s for s in samples if re.search(r"myd88|l265p|cxcr4|mbc|pc-like|notch2|klf2", s["title"] + " " + s["characteristics"], re.I)]
    report_lines.append(f"Genotype/Subtype mentions in GEO metadata: {len(myd_hits)}/{len(samples)}")
    # Show unique organism / strategy counts
    orgs = Counter(s["organism"] for s in samples)
    report_lines.append(f"Organisms: {dict(orgs)}")
    # Print up to 12 example samples
    for s in samples[:15]:
        report_lines.append(f"  [{s['gsm']}] {s['title']} || src={s['source']} || chars={s['characteristics'][:180]}")
    if len(samples) > 15:
        report_lines.append(f"  ... ({len(samples)-15} more samples)")

with open(OUT_SUMMARY, "w", encoding="utf-8") as f:
    f.write("\n".join(report_lines))

with open(OUT_SAMPLES, "w", encoding="utf-8") as f:
    cols = ["gse", "file", "gsm", "title", "source", "organism", "strategy", "characteristics", "supp1"]
    f.write("\t".join(cols) + "\n")
    for s in all_samples:
        f.write("\t".join(str(s[c]).replace("\t", " ").replace("\n", " ") for c in cols) + "\n")

print(f"Parsed {len(files)} matrix files, {len(all_samples)} total samples.")
print("\n".join(report_lines[:120]))
