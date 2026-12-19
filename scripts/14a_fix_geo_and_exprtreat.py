"""
Step 14a-fix: Complete PACE Primary Human Ex Vivo Drug-Treated Expression (exprTreat, n=72)
and ALL 5 Real MYD88+ SMZL / ABC-DLBCL Drug-Perturbation & Acquired-Resistance GEO Cohorts:
  - GSE312595: Karpas-1718 (MYD88 L265P+ SMZL) Zanubrutinib (BTKi) & BGB-16673 (BTK Degrader) vs DMSO
  - GSE173984: Karpas-1718 (MYD88 L265P+ SMZL) Idelalisib (PI3Kδ)-Resistant vs Parental
  - GSE93156:  TMD8 (MYD88 L265P + CD79B MCD) Idelalisib (PI3Kδ)-Resistant (n=8) vs DMSO (n=3)
  - GSE138126: HBL-1 & OCI-Ly10 (MYD88 L265P+ ABC-DLBCL) Ibrutinib-Resistant vs Parental (GPL13497)
  - GSE63029:  TMD8, OCI-Ly10, HBL1, OCI-Ly3 (4 MYD88 L265P+ ABC-DLBCL lines) IRAK4i ND-2158 vs ND-1659 (GPL4133)
"""
from pathlib import Path
import gzip
import json
import os
import warnings
import requests
import numpy as np
import pandas as pd
from scipy import stats
import rdata

warnings.filterwarnings("ignore")

PROJ = str(Path(__file__).resolve().parent.parent)
DDIR = os.path.join(PROJ, "data", "wp7_pharma")
OUT  = os.path.join(PROJ, "results", "wp7_pharma")

# Load 5-module dictionary properly from FM["modules"]
with open(os.path.join(PROJ, "data", "metadata", "five_module_genes.json")) as f:
    FM = json.load(f)
SUBMODS = {}
for mod_k, mod_v in FM["modules"].items():
    for sk, sv in mod_v["submodules"].items():
        SUBMODS[sk] = [g.upper() for g in sv]
print(f"Loaded {len(SUBMODS)} submodules ({sum(len(v) for v in SUBMODS.values())} gene slots)", flush=True)

def hedges_g(x, y):
    x = np.asarray(x, dtype=float); x = x[np.isfinite(x)]
    y = np.asarray(y, dtype=float); y = y[np.isfinite(y)]
    if len(x) < 2 or len(y) < 2: return np.nan
    nx, ny = len(x), len(y)
    sp = np.sqrt(((nx - 1)*np.var(x, ddof=1) + (ny - 1)*np.var(y, ddof=1)) / (nx + ny - 2))
    if sp == 0: return 0.0
    J = 1 - 3 / (4*(nx + ny - 2) - 1)
    return float(J * (np.mean(x) - np.mean(y)) / sp)

def score_submods_z(expr_genes_by_samples):
    df = expr_genes_by_samples.copy()
    df.index = df.index.astype(str).str.upper()
    df = df.groupby(df.index).mean()
    mu = df.mean(axis=1)
    sd = df.std(axis=1).replace(0, np.nan)
    z = df.sub(mu, axis=0).div(sd, axis=0)
    out = {}
    for sm, genes in SUBMODS.items():
        g_in = [g for g in genes if g in z.index]
        if len(g_in) >= 2:
            out[sm] = z.loc[g_in].mean(axis=0)
    return pd.DataFrame(out)

# 1. Primary Human Ex Vivo Drug-Treated Expression (BloodCancerMultiOmics2017 exprTreat, n=72)
print("\n=== 1. PACE Primary Human Ex Vivo Drug-Treated Expression (exprTreat, n=72) ===", flush=True)
bdir = os.path.join(DDIR, "BloodCancerMultiOmics2017", "data")
drugs = rdata.read_rda(os.path.join(bdir, "drugs.RData"))["drugs"]
et = rdata.read_rda(os.path.join(bdir, "exprTreat.RData"))["exprTreat"]
et_x = et.assayData["exprs"]
et_pd = et.phenoData.data
et_fd = et.featureData.data
et_df = pd.DataFrame(et_x.values, index=et_fd["Symbol"].astype(str).values, columns=et_pd.index)
et_df = et_df[~et_df.index.isin(["nan", "NA", ""])]
et_mod = score_submods_z(et_df)
et_mod["PatientID"] = et_pd["PatientID"].astype(str).values
et_mod["DrugID"]    = et_pd["DrugID"].astype("object").fillna("DMSO").astype(str).replace({"<NA>": "DMSO", "nan": "DMSO", "None": "DMSO"}).values
drug_map_et = {d: str(drugs.loc[d, "name"]) for d in drugs.index}
drug_map_et["DMSO"] = "Untreated"
et_mod["DrugName"] = et_mod["DrugID"].map(lambda x: drug_map_et.get(x, x))
print("  DrugName counts in exprTreat:", et_mod["DrugName"].value_counts().to_dict())

rows_et = []
for drg in [d for d in et_mod["DrugName"].unique() if d != "Untreated"]:
    sub_d = et_mod[et_mod["DrugName"] == drg].set_index("PatientID")
    sub_u = et_mod[et_mod["DrugName"] == "Untreated"].set_index("PatientID")
    shared_p = [p for p in sub_d.index if p in sub_u.index]
    if len(shared_p) < 3: continue
    for sm in SUBMODS.keys():
        if sm not in sub_d.columns: continue
        diff = (sub_d.loc[shared_p, sm] - sub_u.loc[shared_p, sm]).values
        t_st, p_val = stats.ttest_1samp(diff, 0.0)
        rows_et.append({"drug": drg, "n_patients": len(shared_p), "submodule": sm,
                        "mean_paired_shift": float(np.mean(diff)), "t_stat": float(t_st), "p_val": float(p_val)})
df_et = pd.DataFrame(rows_et)
df_et.to_csv(os.path.join(OUT, "WP7_1A_PACE_PrimaryHuman_ExVivo_DrugTreated_5ModuleShift.csv"), index=False)
for drg in ["ibrutinib", "idelalisib", "selumetinib", "everolimus"]:
    sub = df_et[df_et["drug"] == drg].sort_values("mean_paired_shift")
    if len(sub):
        print(f"  [{drg} (n={sub['n_patients'].iloc[0]} paired primary pts)] Top suppressed & induced:")
        print(pd.concat([sub.head(4), sub.tail(3)])[["submodule","mean_paired_shift","t_stat","p_val"]].to_string(index=False))

# 2. Build comprehensive ENSG -> HGNC map (from cached map + mygene for any missing 5-module genes)
ensg_map = {}
map_p = os.path.join(PROJ, "data", "metadata", "gse98588_ensg2symbol.tsv")
if os.path.exists(map_p):
    mdf = pd.read_csv(map_p, sep="\t")
    ensg_map = dict(zip(mdf.iloc[:, 0].astype(str), mdf.iloc[:, 1].astype(str).str.upper()))
# Also query mygene for all ~300 5-module genes -> Ensembl IDs so 100% of submodules map cleanly!
all_fm_genes = sorted(set(g for v in SUBMODS.values() for g in v))
try:
    r_mg = requests.post("https://mygene.info/v3/query",
                         json={"q": all_fm_genes, "scopes": "symbol", "fields": "symbol,ensembl.gene", "species": "human"},
                         timeout=30).json()
    for rec in r_mg:
        sym = str(rec.get("symbol", "")).upper()
        ens = rec.get("ensembl")
        if isinstance(ens, dict) and "gene" in ens:
            ensg_map[ens["gene"]] = sym
        elif isinstance(ens, list):
            for e in ens:
                if isinstance(e, dict) and "gene" in e:
                    ensg_map[e["gene"]] = sym
    print(f"\nExpanded ENSG->HGNC map size: {len(ensg_map)}", flush=True)
except Exception as e:
    print("  mygene warn:", e)

# 3. GEO Real MYD88+ SMZL & ABC-DLBCL Drug-Perturbation / Acquired-Resistance Cohorts
print("\n=== 2. GEO MYD88+ SMZL & MCD/ABC-DLBCL Perturbation & Acquired Resistance ===", flush=True)
geo_rows = []

# 3A. GSE93156: TMD8 (MYD88 L265P + CD79B) Idelalisib-Resistant (n=8) vs DMSO (n=3)
tmd_id = pd.read_csv(os.path.join(DDIR, "GSE93156_TMD8_Idela_RNASeq_log2CPM.txt.gz"), sep="\t", index_col=0)
tmd_id.index = tmd_id.index.astype(str).str.replace('"', '').str.upper()
tmd_mod = score_submods_z(tmd_id)
res_c  = [c for c in tmd_id.columns if "1uM_ID" in c or "ID_clone" in c]
dmso_c = [c for c in tmd_id.columns if "DMSO" in c]
for sm in tmd_mod.columns:
    x, y = tmd_mod.loc[res_c, sm].values, tmd_mod.loc[dmso_c, sm].values
    _, pv = stats.ttest_ind(x, y, equal_var=False)
    geo_rows.append({"cohort": "GSE93156_TMD8_IdelaRes", "model": "TMD8 (MYD88+CD79B+)", "perturbation": "Idelalisib_Resistant_vs_DMSO",
                     "submodule": sm, "diff": float(np.mean(x)-np.mean(y)), "hedges_g": hedges_g(x, y), "p_val": float(pv)})

# 3B. GSE173984: Karpas-1718 (MYD88 L265P+ SMZL!) Idelalisib-Resistant (n=2) vs Parental (n=2)
k17 = pd.read_csv(os.path.join(DDIR, "GSE173984_K1718_Normalized_lcpm.txt.gz"), sep="\t", index_col=0)
k17.index = [ensg_map.get(str(i).split(".")[0], str(i).split(".")[0]) for i in k17.index]
k17_mod = score_submods_z(k17)
kr = [c for c in k17.columns if "IDE-R" in c]
kp = [c for c in k17.columns if "-P-" in c]
for sm in k17_mod.columns:
    x, y = k17_mod.loc[kr, sm].values, k17_mod.loc[kp, sm].values
    _, pv = stats.ttest_ind(x, y, equal_var=False)
    geo_rows.append({"cohort": "GSE173984_K1718_IdelaRes", "model": "Karpas-1718 (MYD88+ SMZL)", "perturbation": "Idelalisib_Resistant_vs_Par",
                     "submodule": sm, "diff": float(np.mean(x)-np.mean(y)), "hedges_g": hedges_g(x, y), "p_val": float(pv)})

# 3C. GSE312595: Karpas-1718 (MYD88 L265P+ SMZL!) Zanubrutinib (BTKi) & BGB-16673 (BTK Degrader) vs DMSO
cnt312 = pd.read_csv(os.path.join(DDIR, "GSE312595_rsem.merged.gene_counts.tsv.gz"), sep="\t")
cnt312["sym"] = [ensg_map.get(str(g).split(".")[0], str(g).split(".")[0]) for g in cnt312["gene_id"]]
scols = [c for c in cnt312.columns if c not in ("gene_id", "transcript_id(s)", "sym")]
mat312 = cnt312.groupby("sym")[scols].sum()
cpm312 = np.log2(mat312.div(mat312.sum(axis=0), axis=1) * 1e6 + 1.0)
k_cols = [c for c in scols if c.startswith("K")]
mod312_k = score_submods_z(cpm312[k_cols])
kp_c  = [c for c in k_cols if c.startswith("KP")]
kb_c  = [c for c in k_cols if c.startswith("KB")]   # Zanubrutinib
ktk_c = [c for c in k_cols if c.startswith("KTK")]  # BGB-16673 BTK PROTAC degrader
for pert, gc in [("Zanubrutinib_BTKi_vs_DMSO", kb_c), ("BGB16673_BTKDegrader_vs_DMSO", ktk_c)]:
    for sm in mod312_k.columns:
        x, y = mod312_k.loc[gc, sm].values, mod312_k.loc[kp_c, sm].values
        _, pv = stats.ttest_ind(x, y, equal_var=False)
        geo_rows.append({"cohort": f"GSE312595_K1718_{pert.split('_')[0]}", "model": "Karpas-1718 (MYD88+ SMZL)", "perturbation": pert,
                         "submodule": sm, "diff": float(np.mean(x)-np.mean(y)), "hedges_g": hedges_g(x, y), "p_val": float(pv)})

# 3D. Download tiny GEO GPL annot tables for GPL13497 (GSE138126 Ibrutinib Res HBL-1/OCI-Ly10) & GPL4133 (GSE63029 IRAK4i ND-2158)
def fetch_gpl_map(gpl):
    cache = os.path.join(DDIR, f"{gpl}_probe2sym.tsv")
    if os.path.exists(cache):
        df = pd.read_csv(cache, sep="\t")
        return dict(zip(df["probe"].astype(str), df["symbol"].astype(str).str.upper()))
    url = f"https://ftp.ncbi.nlm.nih.gov/geo/platforms/{gpl[:-3]}nnn/{gpl}/annot/{gpl}.annot.gz"
    r = requests.get(url, timeout=60)
    if r.status_code != 200:
        # fallback to soft family
        url2 = f"https://ftp.ncbi.nlm.nih.gov/geo/platforms/{gpl[:-3]}nnn/{gpl}/soft/{gpl}_family.soft.gz"
        r = requests.get(url2, timeout=90)
    lines = gzip.decompress(r.content).decode("utf-8", errors="ignore").splitlines()
    in_t = False
    hdr = None
    mp = {}
    for ln in lines:
        if ln.startswith("!platform_table_begin"):
            in_t = True
            hdr = None
            continue
        elif ln.startswith("!platform_table_end"):
            break
        if in_t:
            parts = ln.split("\t")
            if hdr is None:
                hdr = [h.upper() for h in parts]
                sym_i = next((i for i, h in enumerate(hdr) if h in ("GENE_SYMBOL", "GENE SYMBOL", "SYMBOL")), None)
                continue
            if sym_i is not None and len(parts) > sym_i:
                sym = parts[sym_i].split("///")[0].strip().upper()
                if sym and sym not in ("", "---", "NA"):
                    mp[parts[0].strip()] = sym
    pd.DataFrame({"probe": list(mp.keys()), "symbol": list(mp.values())}).to_csv(cache, sep="\t", index=False)
    return mp

def parse_geo_matrix(path):
    titles, gsms, rows = [], [], []
    in_t, hdr = False, None
    with gzip.open(path, "rt", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if line.startswith("!Sample_title"):
                titles = [x.strip('"') for x in line.rstrip("\n").split("\t")[1:]]
            elif line.startswith("!Sample_geo_accession"):
                gsms = [x.strip('"') for x in line.rstrip("\n").split("\t")[1:]]
            elif line.startswith("!series_matrix_table_begin"):
                in_t = True
                hdr = [x.strip('"') for x in f.readline().rstrip("\n").split("\t")]
            elif line.startswith("!series_matrix_table_end"):
                break
            elif in_t:
                p = [x.strip('"') for x in line.rstrip("\n").split("\t")]
                if len(p) == len(hdr):
                    rows.append(p)
    df = pd.DataFrame(rows, columns=hdr).set_index(hdr[0]).apply(pd.to_numeric, errors="coerce")
    return df, pd.DataFrame({"gsm": gsms, "title": titles}).set_index("gsm")

# GSE138126: HBL-1 & OCI-Ly10 (MYD88 L265P+ ABC-DLBCL) Ibrutinib-Resistant vs Parental
try:
    mp134 = fetch_gpl_map("GPL13497")
    ex138, md138 = parse_geo_matrix(os.path.join(DDIR, "GSE138126_series_matrix.txt.gz"))
    ex138["sym"] = [mp134.get(str(i), "") for i in ex138.index]
    ex138 = ex138[ex138["sym"] != ""].groupby("sym").mean()
    print(f"  GSE138126 mapped genes: {len(ex138)}", flush=True)
    for line_tag, pat_par, pat_res in [
        ("HBL1_MYD88_CD79B", ["HBL-1-A","HBL-1-B","HBL-1-C"], ["HBL-1-Res-A","HBL-1-Res-B","HBL-1-Res-C"]),
        ("OCILy10_MYD88_CD79A", ["OCI-LY-10-A","OCI-LY-10-B","OCI-LY-10-C"], ["OCI-LY-10-Res-A","OCI-LY-10-Res-B","OCI-LY-10-Res-C"]),
    ]:
        gp = md138[md138["title"].isin(pat_par)].index.tolist()
        gr = md138[md138["title"].isin(pat_res)].index.tolist()
        mod_sub = score_submods_z(ex138[gp + gr])
        for sm in mod_sub.columns:
            x, y = mod_sub.loc[gr, sm].values, mod_sub.loc[gp, sm].values
            _, pv = stats.ttest_ind(x, y, equal_var=False)
            geo_rows.append({"cohort": f"GSE138126_{line_tag}_IbrRes", "model": line_tag, "perturbation": "Ibrutinib_Resistant_vs_Par",
                             "submodule": sm, "diff": float(np.mean(x)-np.mean(y)), "hedges_g": hedges_g(x, y), "p_val": float(pv)})
except Exception as e:
    print("  GSE138126 err:", e)

# GSE63029: 4 MYD88 L265P+ ABC-DLBCL lines (TMD8, OCI-Ly10, HBL1, OCI-Ly3) IRAK4 inhibitor ND-2158 vs inactive ND-1659 (log2 ratios!)
try:
    mp4133 = fetch_gpl_map("GPL4133")
    ex630, md630 = parse_geo_matrix(os.path.join(DDIR, "GSE63029_series_matrix.txt.gz"))
    ex630["sym"] = [mp4133.get(str(i), "") for i in ex630.index]
    ex630 = ex630[ex630["sym"] != ""].groupby("sym").mean()
    print(f"  GSE63029 mapped genes: {len(ex630)} (two-channel log2 ratio ND-2158 / ND-1659 across 16 timepoints)", flush=True)
    # Two-channel ratio directly represents treatment minus control! Compute mean log2 ratio per submodule across 16 samples (4 lines x 4 timepoints)
    late_cols = md630[md630["title"].str.contains("24 hours|36 hours")].index.tolist()
    for sm, genes in SUBMODS.items():
        g_in = [g for g in genes if g in ex630.index]
        if len(g_in) < 2: continue
        vals = ex630.loc[g_in, late_cols].mean(axis=0).dropna().values
        t_st, pv = stats.ttest_1samp(vals, 0.0)
        geo_rows.append({"cohort": "GSE63029_4Lines_IRAK4i_24_36h", "model": "TMD8+Ly10+HBL1+Ly3 (4 MYD88+)", "perturbation": "IRAK4i_ND2158_vs_Inactive",
                         "submodule": sm, "diff": float(np.mean(vals)), "hedges_g": float(np.mean(vals)/(np.std(vals, ddof=1)+1e-9)), "p_val": float(pv)})
except Exception as e:
    print("  GSE63029 err:", e)

df_geo = pd.DataFrame(geo_rows)
df_geo.to_csv(os.path.join(OUT, "WP7_1C_GEO_MYD88_SMZL_MCD_DrugPerturb_Submodules.csv"), index=False)
print(f"\nSaved GEO MYD88+ SMZL/MCD Drug Perturbation/Resistance summary: {df_geo.shape}", flush=True)
for coh, sub in df_geo.groupby("cohort"):
    top = sub.reindex(sub["diff"].abs().sort_values(ascending=False).index).head(6)
    print(f"\n  [{coh}] top 6 shifted submodules:")
    print(top[["submodule", "diff", "hedges_g", "p_val"]].to_string(index=False))

print("\nDONE 14a-fix!", flush=True)
