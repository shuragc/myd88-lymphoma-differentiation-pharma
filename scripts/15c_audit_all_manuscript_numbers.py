"""
Step 15c: Extract & cross-audit exact headline metrics from ALL audited results/ CSV files
so that EVERY statistic in the HemaSphere manuscript text, Table 1, Table 2, and Figures 1-7
is 100% consistent to the last decimal place.
"""
from pathlib import Path
import os
import pandas as pd

PROJ = str(Path(__file__).resolve().parent.parent)
RES  = os.path.join(PROJ, "results")

def show_csv(rel, head=25):
    p = os.path.join(RES, rel)
    if not os.path.exists(p):
        print(f"[MISSING] {rel}")
        return
    df = pd.read_csv(p)
    print(f"\n=== {rel} ({df.shape}) ===")
    print(df.head(head).to_string(index=False))

show_csv("wp2_drivers/GPL570_Submodule_TOST_WM19_vs_MYD88HiMZL.csv")
show_csv("wp3_homing/WP5_External_Validation_Summary.csv")
show_csv("wp3_homing/GSE171059_SameOrgan_OAML_vs_OcularDLBCL_Control.csv")
show_csv("wp6_mcd_dlbcl/Affy_Triad_TOST_C5MCD_vs_WM19_and_MZLHi.csv")
show_csv("wp6_mcd_dlbcl/WP5_WM_vs_MZL_Projection_Summary.csv")
show_csv("wp6_mcd_dlbcl/Schmitz_MCD_PRDM1mut_vs_WT_HumanPerturbation.csv", head=15)
show_csv("sensitivity_checks/SensA2_Human_WM_vs_SMZL_PatientLevel_Pseudobulk.csv")
show_csv("sensitivity_checks/SensB_Harmony_3prime_vs_5prime_Sensitivity.csv")
show_csv("sensitivity_checks/SensC_Affy_QN_vs_RankZ_Normalization_Invariance.csv")
