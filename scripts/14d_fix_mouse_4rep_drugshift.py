"""
Step 14d: Re-run ONLY section 6C (Mouse GSE292177 Myd88-L252P) using the exact B-cell purification filter
from 09_analyze_singlecell_decoupling.py so ALL n=4 independent LPL_BM mice (1690, 1693, 1696, 2173)
enter WP7_2F_Mouse_Myd88L252P_Causal_DrugShift_Summary.csv with full 4-mouse statistics!
"""
from pathlib import Path
import json
import os
import warnings
import numpy as np
import pandas as pd
from scipy import stats
from scipy.io import mmread
import anndata as ad
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler
import scanpy as sc
import rdata

warnings.filterwarnings("ignore")
sc.settings.verbosity = 0

PROJ   = str(Path(__file__).resolve().parent.parent)
META   = os.path.join(PROJ, "data", "metadata")
SC_DIR = os.path.join(PROJ, "data", "raw", "scrna", "GSE292177_Myd88_Mouse")
DDIR   = os.path.join(PROJ, "data", "wp7_pharma")
OUT    = os.path.join(PROJ, "results", "wp7_pharma")

with open(os.path.join(META, "five_module_genes.json"), "r", encoding="utf-8") as f:
    mod_json = json.load(f)["modules"]
all_fm = set(g for mv in mod_json.values() for sg in mv["submodules"].values() for g in sg)

cv_df = pd.read_csv(os.path.join(OUT, "WP7_2A_LymphoidOnly_Ridge_CV_Benchmark.csv"))
VALID_DRUGS = cv_df[cv_df["cv_rho_LymphoidOnly"] >= 0.14].copy()

ml = pd.read_csv(os.path.join(DDIR, "CMP_model_list_latest.csv.gz"), low_memory=False)
HEM_SET = set()
for val in ml[ml["tissue"].astype(str).str.contains("Haematopoietic|Lymphoid", case=False, na=False)]["COSMIC_ID"].dropna():
    for tok in str(val).replace(".0", "").split(";"):
        if tok.strip().isdigit(): HEM_SET.add("COSMIC_" + tok.strip())
cld = pd.read_excel(os.path.join(DDIR, "Cell_Lines_Details.xlsx"))
tcol = [c for c in cld.columns if "Tissue" in str(c) and "1" in str(c)][0]
ccol = [c for c in cld.columns if "COSMIC" in str(c)][0]
for val in cld[cld[tcol].astype(str).str.contains("blood|lymph|leuk|myeloma|haemat", case=False, na=False)][ccol].dropna():
    for tok in str(val).replace(".0", "").split(";"):
        if tok.strip().isdigit(): HEM_SET.add("COSMIC_" + tok.strip())

def load_gdsc_rds(prefix):
    ex_da = rdata.read_rds(os.path.join(DDIR, f"{prefix}_Expr_RMA_Normalized_and_Log_Transformed.rds"))
    rs_da = rdata.read_rds(os.path.join(DDIR, f"{prefix}_Res.rds"))
    ex = pd.DataFrame(ex_da.values, index=ex_da.coords["dim_0"].values.astype(str), columns=ex_da.coords["dim_1"].values.astype(str))
    ex.index = ex.index.str.upper(); ex = ex.groupby(ex.index).mean()
    rs = pd.DataFrame(rs_da.values, index=rs_da.coords["dim_0"].values.astype(str), columns=rs_da.coords["dim_1"].values.astype(str))
    if np.nanmin(rs.values) > 0 and np.nanmax(rs.values) > 100: rs = np.log(rs)
    return ex, rs

ex2, rs2 = load_gdsc_rds("GDSC2")
ex1, rs1 = load_gdsc_rds("GDSC1")

def blom_rank_z_df(df):
    arr = df.values.astype(float)
    out = np.empty_like(arr)
    n = arr.shape[0]
    for j in range(arr.shape[1]):
        r = stats.rankdata(arr[:, j], method="average")
        out[:, j] = stats.norm.ppf((r - 0.375) / (n + 0.25))
    return pd.DataFrame(out, index=df.index, columns=df.columns)

mouse_specs = [
    ("Healthy_SG",  "GSM8851614_Control_GEX"),
    ("Premalig_SG", "GSM8851617_Premalignant_GEX"),
    ("MALT_SG",     "GSM8851620_Lymphoma_GEX"),
    ("Blimp1KO_SG", "GSM8851625_M88Blimp1"),
    ("Healthy_BM",  "GSM8851635_Controls_CD45_GEX"),
    ("LPL_BM_1690", "GSM8851644_1690_CD45_GEX"),
    ("LPL_BM_1693", "GSM8851647_1693_CD45_GEX"),
    ("LPL_BM_1696", "GSM8851650_1696_CD45_GEX"),
    ("LPL_BM_2173", "GSM8851653_2173_CD45_GEX"),
]
m_pb = {}
for tag, pfx in mouse_specs:
    bc = pd.read_csv(os.path.join(SC_DIR, f"{pfx}_barcodes.tsv.gz"), header=None)[0].astype(str).values
    ft = pd.read_csv(os.path.join(SC_DIR, f"{pfx}_features.tsv.gz"), sep="\t", header=None)
    genes = ft[1].astype(str).values if ft.shape[1] >= 2 else ft[0].astype(str).values
    a = ad.AnnData(X=mmread(os.path.join(SC_DIR, f"{pfx}_matrix.mtx.gz")).T.tocsr())
    a.obs_names = [f"{pfx}_{b}" for b in bc]
    a.var_names = [g.upper() for g in genes]
    a.var_names_make_unique()
    a.var["mt"] = a.var_names.str.startswith("MT-")
    sc.pp.calculate_qc_metrics(a, qc_vars=["mt"], inplace=True)
    a = a[(a.obs["n_genes_by_counts"] >= 200) & (a.obs["pct_counts_mt"] < 15)].copy()
    sc.pp.normalize_total(a, target_sum=1e4); sc.pp.log1p(a)
    b_mk  = [g for g in ["CD19","MS4A1","CD79A","CD79B","MZB1","SDC1","IGHM","JCHAIN","PAX5"] if g in a.var_names]
    nb_mk = [g for g in ["CD3D","CD3E","CD3G","NCR1","LYZ2","S100A8","S100A9","EPCAM","KRT8","COL1A1"] if g in a.var_names]
    b_score = a[:, b_mk].X.toarray().mean(axis=1)
    nb_score = a[:, nb_mk].X.toarray().mean(axis=1)
    a = a[(b_score > 0.4) & (nb_score < 0.4)].copy()
    m_pb[tag] = pd.Series(np.asarray(a.X.mean(axis=0)).ravel(), index=a.var_names)
    print(f"  {tag:16s}: {a.n_obs:5d} pure B-lineage cells", flush=True)

df_mpb = pd.DataFrame(m_pb).groupby(level=0).mean()
df_mpb_rz = blom_rank_z_df(df_mpb)

preds = {}
for ds_name in ["GDSC2", "GDSC1"]:
    sub_d = VALID_DRUGS[VALID_DRUGS["dataset"] == ds_name]
    ex_tr = ex2 if ds_name == "GDSC2" else ex1
    rs_tr = rs2 if ds_name == "GDSC2" else rs1
    hem_cols = [c for c in ex_tr.columns if c in HEM_SET]
    common_g = sorted(set(ex_tr.index) & set(df_mpb_rz.index))
    var_s = ex_tr.loc[common_g, hem_cols].var(axis=1)
    top_g = sorted(set(var_s.sort_values(ascending=False).head(min(5000, len(common_g))).index) | (all_fm & set(common_g)))
    X_tgt = StandardScaler().fit_transform(df_mpb_rz.loc[top_g].T.fillna(0.0).values)
    X_tr_full = ex_tr.loc[top_g, hem_cols]
    for _, dr in sub_d.iterrows():
        y_s = rs_tr.loc[rs_tr.index.intersection(hem_cols), dr["col"]].dropna()
        cl = [c for c in y_s.index if c in X_tr_full.columns]
        X_tr = StandardScaler().fit_transform(X_tr_full[cl].T.values)
        m = RidgeCV(alphas=np.logspace(1.5, 5.0, 10)).fit(X_tr, y_s.loc[cl].values)
        preds[dr["drug"]] = m.predict(X_tgt)

pred_mpb = pd.DataFrame(preds, index=df_mpb_rz.columns)
sens_mpb = -pred_mpb.sub(pred_mpb.mean(axis=0), axis=1).div(pred_mpb.std(axis=0), axis=1)
sens_mpb.to_csv(os.path.join(OUT, "WP7_2F_Mouse_Myd88L252P_n4LPL_MALT_Blimp1KO_DrugShift.csv"))

lpl_m_cols = [c for c in sens_mpb.index if c.startswith("LPL_BM")]
rows_m = []
for drg in VALID_DRUGS["drug"]:
    lpl_v = sens_mpb.loc[lpl_m_cols, drg].values
    malt_v = float(sens_mpb.loc["MALT_SG", drg])
    ko_v   = float(sens_mpb.loc["Blimp1KO_SG", drg])
    diff_lm = lpl_v - malt_v
    _, p4 = stats.ttest_1samp(diff_lm, 0.0)
    conc4 = f"{int((diff_lm > 0).sum()) if diff_lm.mean() >= 0 else int((diff_lm < 0).sum())}/{len(diff_lm)}"
    rows_m.append({
        "drug": drg, "drug_class": VALID_DRUGS.loc[VALID_DRUGS["drug"]==drg, "drug_class"].iloc[0],
        "LPL_4mice_mean": float(lpl_v.mean()), "LPL_4mice_sd": float(lpl_v.std(ddof=1)),
        "MALT_SG": malt_v, "Blimp1KO_SG": ko_v,
        "LPL_minus_MALT": float(diff_lm.mean()), "LPL_4mice_conc": conc4, "p_4mice": float(p4),
        "Blimp1KO_minus_MALT": float(ko_v - malt_v),
        "Blimp1KO_reverses_LPL_direction": bool(np.sign(ko_v - malt_v) == -np.sign(diff_lm.mean())),
    })
df_m_sum = pd.DataFrame(rows_m).sort_values("LPL_minus_MALT", ascending=False)
df_m_sum.to_csv(os.path.join(OUT, "WP7_2F_Mouse_Myd88L252P_Causal_DrugShift_Summary.csv"), index=False)
print("\n=== Mouse Myd88-L252P ALL n=4 Independent LPL_BM Mice vs MALT_SG & Blimp1-KO Causal Reversal ===")
print(df_m_sum[["drug","drug_class","LPL_minus_MALT","LPL_4mice_conc","p_4mice","Blimp1KO_minus_MALT","Blimp1KO_reverses_LPL_direction"]].round(3).to_string(index=False))
print(f"\nBlimp1-KO reverses LPL_BM vs MALT_SG direction on {df_m_sum['Blimp1KO_reverses_LPL_direction'].sum()}/{len(df_m_sum)} drugs!")
