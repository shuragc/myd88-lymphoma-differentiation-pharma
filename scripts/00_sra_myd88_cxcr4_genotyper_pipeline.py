"""
Phase 0 Zero-Disk Streaming SRA/FASTQ Targeted Genotyper for MYD88 L265P & CXCR4 WHIM Mutations.
Verified GRCh38 coordinates (Ensembl REST API, rs387907272, ENST00000650905):
  - MYD88 L265P: chr3:38141150 T>C (+ strand), Exon 5 (18 bp downstream of intron4/exon5 splice site,
    1,872 bp upstream of 3' poly(A) tail -> requires full-length paired-end Bulk RNA-seq or DNA/5'-GoT;
    standard 10x 3' scRNA-seq has near-zero coverage at this locus).
  - 31-bp Exon-5-only probe (chr3:38141136-38141166, zero splice-junction crossing):
      WT   (Leu, CTG): CCATCAGAAGCGACTGATCCCCATCAAGTAC
      L265P (Pro, CCG): CCATCAGAAGCGACCGATCCCCATCAAGTAC
  - CXCR4 C-terminal WHIM region (ENST00000241393, aa 300-352, including p.S338X c.1013C>G / c.1013C>A):
      Anchor probes spanning aa 315-350 to capture nonsense/frameshift WHIM mutations.

Usage:
  1. Unit self-test (no network): python 00_sra_myd88_cxcr4_genotyper_pipeline.py --selftest
  2. Scan local FASTQ/FASTQ.GZ:   python 00_sra_myd88_cxcr4_genotyper_pipeline.py --fastq sample_1.fastq.gz sample_2.fastq.gz --sample SAMPLE1
  3. Stream ENA HTTPS batch:      python 00_sra_myd88_cxcr4_genotyper_pipeline.py --ena-tsv data/metadata/ena_runs.tsv --bioprojects PRJNA718265 PRJNA893010 PRJNA1157331 PRJNA974694 --workers 6
"""
import os
import sys
import gzip
import zlib
import argparse
import requests
import pandas as pd
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed

# Ensembl-verified GRCh38 chr3:38141136-38141166 (31 bp strictly inside Exon 5; index 14 = chr3:38141150)
MYD88_LEFT14 = "CCATCAGAAGCGAC"    # chr3:38141136-38141149
MYD88_RIGHT14 = "GATCCCCATCAAGT"   # chr3:38141151-38141164
MYD88_REF_BASE = "T"
MYD88_MUT_BASE = "C"

# Ensembl-verified CXCR4 S338X locus (ENST00000241393 c.1000-1028: ACATTCATCTGTTTCCACTGAGTCTGAGT; c.1013C is at 'TCC' -> TGA/TAA)
# Note: c.1013 is 'C' in TCC (Ser338, aa338 in 352-aa isoform) -> C>G (TGA stop) or C>A (TAA stop)
CXCR4_S338_LEFT12 = "CATTCATCTGTT"
CXCR4_S338_RIGHT12 = "CACTGAGTCTGA"
CXCR4_CTERM_ANCHORS = ["GAGCAGAGGGTCCAGC", "AAAGCGAGGTGGACAT", "TTCCACTGAGTCTGAG"]

COMP = str.maketrans("ACGTNacgtn", "TGCANtgcan")
def revcomp(s):
    return s.translate(COMP)[::-1]

MYD88_LEFT14_RC = revcomp(MYD88_LEFT14)
MYD88_RIGHT14_RC = revcomp(MYD88_RIGHT14)
CXCR4_L_RC = revcomp(CXCR4_S338_LEFT12)
CXCR4_R_RC = revcomp(CXCR4_S338_RIGHT12)


def inspect_read(seq, qual, min_bq=20):
    """Inspect a single FASTQ read for MYD88 L265P and CXCR4 S338X alleles with base-quality check."""
    myd_hit = None
    # Forward strand check for MYD88 L265P
    pos = seq.find(MYD88_LEFT14)
    if pos != -1:
        snp_idx = pos + len(MYD88_LEFT14)
        if snp_idx < len(seq):
            # Verify right flanking match (>= 4/6 bases if available)
            rflank = seq[snp_idx + 1 : snp_idx + 7]
            if len(rflank) < 4 or sum(a == b for a, b in zip(rflank, MYD88_RIGHT14)) >= min(4, len(rflank)):
                bq = ord(qual[snp_idx]) - 33 if snp_idx < len(qual) else 30
                if bq >= min_bq:
                    myd_hit = (seq[snp_idx], "+", bq)
    if myd_hit is None:
        pos = seq.find(MYD88_RIGHT14)
        if pos != -1 and pos >= 1:
            snp_idx = pos - 1
            lflank = seq[max(0, snp_idx - 6) : snp_idx]
            exp_l = MYD88_LEFT14[-len(lflank):] if lflank else ""
            if len(lflank) < 4 or sum(a == b for a, b in zip(lflank, exp_l)) >= min(4, len(lflank)):
                bq = ord(qual[snp_idx]) - 33 if snp_idx < len(qual) else 30
                if bq >= min_bq:
                    myd_hit = (seq[snp_idx], "+", bq)
    # Reverse strand check for MYD88 L265P
    if myd_hit is None:
        pos = seq.find(MYD88_RIGHT14_RC)
        if pos != -1:
            snp_idx = pos + len(MYD88_RIGHT14_RC)
            if snp_idx < len(seq):
                rflank = seq[snp_idx + 1 : snp_idx + 7]
                if len(rflank) < 4 or sum(a == b for a, b in zip(rflank, MYD88_LEFT14_RC)) >= min(4, len(rflank)):
                    bq = ord(qual[snp_idx]) - 33 if snp_idx < len(qual) else 30
                    if bq >= min_bq:
                        myd_hit = (revcomp(seq[snp_idx]), "-", bq)
    if myd_hit is None:
        pos = seq.find(MYD88_LEFT14_RC)
        if pos != -1 and pos >= 1:
            snp_idx = pos - 1
            lflank = seq[max(0, snp_idx - 6) : snp_idx]
            exp_l = MYD88_RIGHT14_RC[-len(lflank):] if lflank else ""
            if len(lflank) < 4 or sum(a == b for a, b in zip(lflank, exp_l)) >= min(4, len(lflank)):
                bq = ord(qual[snp_idx]) - 33 if snp_idx < len(qual) else 30
                if bq >= min_bq:
                    myd_hit = (revcomp(seq[snp_idx]), "-", bq)

    # CXCR4 S338X quick check (c.1013C>G/A: TCC -> TGA/TAA, pos = left12 + 1 -> 'T[C]C')
    cx_hit = None
    p2 = seq.find(CXCR4_S338_LEFT12)
    if p2 != -1 and p2 + len(CXCR4_S338_LEFT12) + 2 < len(seq):
        codon = seq[p2 + len(CXCR4_S338_LEFT12) : p2 + len(CXCR4_S338_LEFT12) + 3]
        bq = ord(qual[p2 + len(CXCR4_S338_LEFT12) + 1]) - 33
        if bq >= min_bq:
            cx_hit = (codon, "+", bq)
    else:
        p2 = seq.find(CXCR4_R_RC)
        if p2 != -1 and p2 + len(CXCR4_R_RC) + 2 < len(seq):
            rc_cod = revcomp(seq[p2 + len(CXCR4_R_RC) : p2 + len(CXCR4_R_RC) + 3])
            bq = ord(qual[p2 + len(CXCR4_R_RC) + 1]) - 33
            if bq >= min_bq:
                cx_hit = (rc_cod, "-", bq)

    return myd_hit, cx_hit


def scan_fastq_lines(line_iter, min_bq=20):
    myd_alleles = Counter()
    myd_strands = Counter()
    cx_codons = Counter()
    n_reads = 0
    while True:
        try:
            _hdr = next(line_iter)
            seq = next(line_iter).strip()
            _plus = next(line_iter)
            qual = next(line_iter).strip()
        except StopIteration:
            break
        n_reads += 1
        # Ultra-fast pre-filter on short 10bp core substring before full inspection
        if ("GAAGCGAC" in seq or "GTCGCTTC" in seq or "GATCCCCATC" in seq or "GATGGGGATC" in seq or
                "CATCTGTT" in seq or "AACAGATG" in seq or "ACTCAGTG" in seq):
            mh, ch = inspect_read(seq, qual, min_bq=min_bq)
            if mh:
                myd_alleles[mh[0]] += 1
                myd_strands[(mh[0], mh[1])] += 1
            if ch:
                cx_codons[ch[0]] += 1
    return n_reads, myd_alleles, myd_strands, cx_codons


def stream_url_fastq_gz(url, min_bq=20, max_mb=None):
    """Stream gzipped FASTQ directly over HTTPS without writing FASTQ to disk."""
    decomp = zlib.decompressobj(16 + zlib.MAX_WBITS)
    buf = ""
    bytes_read = 0
    def line_gen():
        nonlocal buf, bytes_read
        with requests.get(url, stream=True, timeout=(20, 60)) as r:
            r.raise_for_status()
            for chunk in r.iter_content(chunk_size=131072):
                if not chunk:
                    continue
                bytes_read += len(chunk)
                text = decomp.decompress(chunk).decode("ascii", errors="ignore")
                buf += text
                lines = buf.split("\n")
                buf = lines.pop()
                for l in lines:
                    yield l
                if max_mb and (bytes_read / 1e6) >= max_mb:
                    break
        if buf:
            yield buf
    return scan_fastq_lines(line_gen(), min_bq=min_bq)


def summarize_call(sample_id, n_reads, myd_a, myd_s, cx_c):
    ref_n = myd_a.get("T", 0)
    mut_n = myd_a.get("C", 0)
    dp = sum(myd_a.values())
    vaf = (mut_n / dp) if dp > 0 else 0.0
    pos_mut = myd_s.get(("C", "+"), 0)
    neg_mut = myd_s.get(("C", "-"), 0)
    if dp < 15:
        call = "LOW_DEPTH_NA"
    elif mut_n >= 3 and vaf >= 0.05 and (pos_mut > 0 and neg_mut > 0 or mut_n >= 5):
        call = "MYD88_L265P_POS"
    else:
        call = "MYD88_WT"
    cx_dp = sum(cx_c.values())
    cx_stop = cx_c.get("TGA", 0) + cx_c.get("TAA", 0)
    cx_call = "CXCR4_S338X_POS" if (cx_dp >= 10 and cx_stop >= 3 and cx_stop / cx_dp >= 0.05) else ("LOW_DEPTH" if cx_dp < 10 else "CXCR4_S338_WT")
    return {
        "sample": sample_id, "reads_scanned": n_reads,
        "MYD88_DP": dp, "MYD88_WT_T": ref_n, "MYD88_L265P_C": mut_n,
        "MYD88_C_fwd": pos_mut, "MYD88_C_rev": neg_mut, "MYD88_VAF": round(vaf, 4),
        "MYD88_Call": call,
        "CXCR4_S338_DP": cx_dp, "CXCR4_S338X_Stop": cx_stop, "CXCR4_Call": cx_call
    }


def run_selftest():
    print("=== Running Zero-Network Unit Self-Test on Synthetic WT + L265P + CXCR4-S338X Reads ===")
    wt_read = "AGGTGCCCATCAGAAGCGACTGATCCCCATCAAGTACAAGGCAATGAAGAAAGAGTTCCCC"
    mut_read = "AGGTGCCCATCAGAAGCGACCGATCCCCATCAAGTACAAGGCAATGAAGAAAGAGTTCCCC"
    cx_wt = "GGACATTCATCTGTTTCCACTGAGTCTGAGTCTTCAAGTTTTCACTCCAG"
    cx_mut = "GGACATTCATCTGTTTGACTGAGTCTGAGTCTTCAAGTTTTCACTCCAG"
    cx_s338x = "GGACATTCATCTGTTTCACTGAGTCTGAGT".replace("TTCA", "TTGA")  # wait exact codon TCC->TGA: CATTCATCTGTT + TGA + CACTGAGTCTGA
    cx_s338x_exact = "GGACATTCATCTGTTTGACACTGAGTCTGAGTCTTCAAGTTTTCACTCCAG"
    q_hi = "I" * 80
    q_lo = "#" * 80
    synthetic = []
    for i in range(20):
        s = wt_read if i % 2 == 0 else revcomp(wt_read)
        synthetic.extend([f"@wt_{i}", s, "+", q_hi[:len(s)]])
    for i in range(10):
        s = mut_read if i % 2 == 0 else revcomp(mut_read)
        synthetic.extend([f"@mut_{i}", s, "+", q_hi[:len(s)]])
    # Low quality artifact read (must be rejected!)
    synthetic.extend(["@lowq", mut_read, "+", q_lo[:len(mut_read)]])
    # CXCR4 WT + S338X (TCC -> TGA)
    for i in range(12):
        s = cx_wt if i % 2 == 0 else revcomp(cx_wt)
        synthetic.extend([f"@cxwt_{i}", s, "+", q_hi[:len(s)]])
    for i in range(6):
        s = cx_s338x_exact if i % 2 == 0 else revcomp(cx_s338x_exact)
        synthetic.extend([f"@cxmut_{i}", s, "+", q_hi[:len(s)]])

    nr, ma, ms, cc = scan_fastq_lines(iter(synthetic), min_bq=20)
    res = summarize_call("SYNTHETIC_WM_L265P_CXCR4S338X", nr, ma, ms, cc)
    print(pd.Series(res).to_string())
    assert res["MYD88_WT_T"] == 20 and res["MYD88_L265P_C"] == 10 and res["MYD88_Call"] == "MYD88_L265P_POS", "MYD88 self-test failed!"
    assert res["MYD88_C_fwd"] == 5 and res["MYD88_C_rev"] == 5, "Strand balance check failed!"
    assert res["CXCR4_S338X_Stop"] == 6 and res["CXCR4_Call"] == "CXCR4_S338X_POS", "CXCR4 S338X self-test failed!"
    print("SELF-TEST PASSED 100%! (Exact WT/Mut allele counts, strand balance, low-Q rejection, CXCR4 S338X verified)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--fastq", nargs="+", default=None)
    ap.add_argument("--sample", default="SAMPLE")
    ap.add_argument("--ena-tsv", default=None)
    ap.add_argument("--bioprojects", nargs="+", default=None)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default="myd88_cxcr4_calls.tsv")
    args = ap.parse_args()

    if args.selftest:
        run_selftest()
    elif args.fastq:
        tot_r, tot_ma, tot_ms, tot_cc = 0, Counter(), Counter(), Counter()
        for fp in args.fastq:
            opener = gzip.open if fp.endswith(".gz") else open
            with opener(fp, "rt", encoding="ascii", errors="ignore") as fh:
                nr, ma, ms, cc = scan_fastq_lines(fh)
            tot_r += nr; tot_ma += ma; tot_ms += ms; tot_cc += cc
        res = summarize_call(args.sample, tot_r, tot_ma, tot_ms, tot_cc)
        print(pd.Series(res).to_string())
    elif args.ena_tsv:
        df = pd.read_csv(args.ena_tsv, sep="\t")
        if args.bioprojects:
            df = df[df["bioproject"].isin(args.bioprojects)]
        def proc_row(row):
            urls = ["https://" + u.strip() for u in str(row["fastq_ftp"]).split(";") if u.strip()]
            tot_r, tot_ma, tot_ms, tot_cc = 0, Counter(), Counter(), Counter()
            for u in urls:
                nr, ma, ms, cc = stream_url_fastq_gz(u)
                tot_r += nr; tot_ma += ma; tot_ms += ms; tot_cc += cc
            r = summarize_call(f"{row['run_accession']}_{row['sample_title']}", tot_r, tot_ma, tot_ms, tot_cc)
            r["bioproject"] = row["bioproject"]
            r["run_accession"] = row["run_accession"]
            return r
        out_rows = []
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(proc_row, r) for _, r in df.iterrows()]
            for f in as_completed(futs):
                rec = f.result()
                out_rows.append(rec)
                print(rec, flush=True)
        pd.DataFrame(out_rows).to_csv(args.out, sep="\t", index=False)
        print(f"Saved {len(out_rows)} calls -> {args.out}")
