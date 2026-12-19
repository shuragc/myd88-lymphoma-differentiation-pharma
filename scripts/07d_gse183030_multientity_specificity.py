"""
Multi-Entity Small B-Cell Lymphoma Specificity Analysis (GSE183030, n=356 NanoString):
Places LPL/WM (n=22) and MZL (n=86) within the full 6-entity indolent B-cell lymphoma landscape
(FL n=78, cMCL n=36, nnMCL n=7, CLL/SLL n=21) + 3 Normal controls (PB/BM, LN, Extranodal),
comparing inter-entity transcriptomic distances BEFORE vs AFTER Homing Module ablation.
"""
from pathlib import Path
import os
import warnings
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings("ignore")

PROJ = str(Path(__file__).resolve().parent.parent)
PROC = os.path.join(PROJ, "data", "processed")
RES_W3 = os.path.join(PROJ, "results", "wp3_homing")
FIGS = os.path.join(PROJ, "figures")

expr = pd.read_csv(os.path.join(PROC, "GSE183030_normalized_log2.csv"), index_col=0)
meta = pd.read_csv(os.path.join(PROC, "GSE183030_metadata.csv"), index_col=0)

entities = ["LPLorWM", "MZL", "FL", "CLLorSLL", "cMCL", "nnMCL", "PBorBM", "LNorWR", "ExNT"]
sub_m = meta[meta["dx"].isin(entities)].copy()
X = expr.loc[sub_m.index]

homing_ext = [g for g in ["CXCR4","CXCL13","CCR2","RGS13","RGS2","PLXNB1","SDC1","ITGB2-AS1",
                          "FGD4","NRCAM","PCDH9","TJP1","CCDC88A","COL1A1","COL3A1","VCAN",
                          "DCN","POSTN","FMOD","MFAP5","MMP1","CYR61","CTGF"] if g in X.columns]
non_homing = [g for g in X.columns if g not in homing_ext]

def centroid_distances(X_df, labels):
    Xs = pd.DataFrame(StandardScaler().fit_transform(X_df.values), index=X_df.index, columns=X_df.columns)
    cents = Xs.groupby(labels).mean().loc[entities]
    d = pd.DataFrame(cdist(cents.values, cents.values, metric="euclidean"), index=entities, columns=entities)
    return d, cents

d_full, _ = centroid_distances(X, sub_m["dx"])
d_nohom, _ = centroid_distances(X[non_homing], sub_m["dx"])

print("=== Pairwise Centroid Euclidean Distance from LPL/WM (Full 154 vs Homing-Ablated 131) ===")
comp = pd.DataFrame({
    "Dist_Full_154": d_full.loc["LPLorWM"],
    "Dist_NoHoming_131": d_nohom.loc["LPLorWM"],
    "Ratio_NoHom_vs_Full": d_nohom.loc["LPLorWM"] / d_full.loc["LPLorWM"].replace(0, np.nan),
    "MZL_Dist_Full_154": d_full.loc["MZL"],
    "MZL_Dist_NoHoming_131": d_nohom.loc["MZL"],
})
print(comp.round(3).to_string())
comp.to_csv(os.path.join(RES_W3, "GSE183030_MultiEntity_Centroid_Distances.csv"))
