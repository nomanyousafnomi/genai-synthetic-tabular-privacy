#!/usr/bin/env python
"""Fetch the ULB Credit Card Fraud dataset from OpenML (data_id=1597) and verify it."""
import hashlib, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "..", "data", "raw")
os.makedirs(RAW, exist_ok=True)
os.environ["SCIKIT_LEARN_DATA"] = RAW

import pandas as pd
from sklearn.datasets import fetch_openml

CSV = os.path.join(RAW, "creditcard.csv")

if os.path.exists(CSV):
    df = pd.read_csv(CSV)
    print("loaded cached", CSV)
else:
    print("downloading from OpenML (data_id=1597) ...")
    ds = fetch_openml(data_id=1597, as_frame=True, parser="auto")
    df = ds.frame.copy()
    # OpenML names the target 'Class' with string labels '1'/'2' in some versions
    tgt = ds.target.name if hasattr(ds.target, "name") else "Class"
    print("  raw columns:", list(df.columns)[:6], "...", list(df.columns)[-3:])
    print("  target column:", tgt, "| dtype:", df[tgt].dtype,
          "| values:", sorted(df[tgt].astype(str).unique())[:5])
    df.to_csv(CSV, index=False)
    print("  saved", CSV)

rep = {"path": CSV, "rows": int(len(df)), "cols": int(df.shape[1]),
       "columns": list(map(str, df.columns))}

# normalise the label to 0/1 and count frauds
tgtcol = "Class" if "Class" in df.columns else df.columns[-1]
vals = df[tgtcol].astype(str)
uniq = sorted(vals.unique())
mapping = {uniq[0]: 0, uniq[-1]: 1} if len(uniq) == 2 else None
rep["label_column"] = tgtcol
rep["label_values_raw"] = uniq
y = vals.map(mapping) if mapping else df[tgtcol].astype(int)
rep["fraud_count"] = int(y.sum())
rep["nonfraud_count"] = int((y == 0).sum())
rep["fraud_rate"] = round(float(y.mean()), 6)
rep["expected_rows"] = 284807
rep["expected_frauds"] = 492
rep["rows_ok"] = rep["rows"] == 284807
rep["frauds_ok"] = rep["fraud_count"] == 492
rep["sha256_first_1mb"] = hashlib.sha256(open(CSV, "rb").read(1024 * 1024)).hexdigest()[:16]

print(json.dumps({k: rep[k] for k in
                  ["rows", "cols", "label_column", "label_values_raw", "fraud_count",
                   "nonfraud_count", "fraud_rate", "rows_ok", "frauds_ok"]}, indent=2))
with open(os.path.join(HERE, "..", "experiments", "dataset_check.json"), "w") as f:
    json.dump(rep, f, indent=2)
print("VERIFIED" if (rep["rows_ok"] and rep["frauds_ok"]) else "*** MISMATCH ***")
sys.exit(0 if (rep["rows_ok"] and rep["frauds_ok"]) else 1)
