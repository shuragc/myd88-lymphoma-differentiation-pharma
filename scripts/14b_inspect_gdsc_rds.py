from pathlib import Path
import os, warnings, rdata, pandas as pd
warnings.filterwarnings("ignore")
D = str(Path(__file__).resolve().parent.parent.joinpath('data', 'wp7_pharma'))
for fn in ["GDSC2_Res.rds", "GDSC2_Expr_RMA_Normalized_and_Log_Transformed.rds", "GDSC1_Res.rds"]:
    obj = rdata.read_rds(os.path.join(D, fn))
    print(fn, type(obj), getattr(obj, "shape", "?"))
    if hasattr(obj, "coords"):
        print("  dims:", {k: len(v) for k, v in obj.coords.items()})
        print("  dim_0[:8]:", list(obj.coords["dim_0"].values[:8]))
        print("  dim_1[:8]:", list(obj.coords["dim_1"].values[:8]))
    elif isinstance(obj, pd.DataFrame):
        print("  idx[:5]:", list(obj.index[:5]), "cols[:5]:", list(obj.columns[:5]))
