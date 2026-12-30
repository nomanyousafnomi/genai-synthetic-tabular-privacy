#!/usr/bin/env python
"""Run 1 (prefix fault) vs run 2 (D2 fix), side by side.

Run 1 is read from experiments/run1_prefix_fault/, run 2 from the live folders.
Nothing is recomputed from scratch: generator metrics come from the two
generator_runs JSON files and evaluation metrics from the two results folders.
"""
import json, os
import numpy as np, pandas as pd
from common import EXP, COLS, load_split, CFG

R1 = os.path.join(EXP, "run1_prefix_fault")
RES2 = os.path.abspath(os.path.join(os.path.dirname(EXP), CFG["paths"]["results"]))
OUT = os.path.abspath(os.path.join(os.path.dirname(EXP), CFG["paths"]["results"],
                                   "run1_vs_run2.csv"))
V = [f"V{i}" for i in range(1, 29)]
NUM = V + ["Amount"]
MODELS = ["llm_target", "llm_shadow0", "llm_shadow1"]
mem = load_split("member")


def gen_rows(tag, syndir, metafile):
    meta = json.load(open(metafile)) if os.path.exists(metafile) else {}
    out = []
    for m in MODELS:
        p = os.path.join(syndir, f"{m}.csv")
        if not os.path.exists(p):
            out.append({"run": tag, "model": m, "status": "missing"}); continue
        d = pd.read_csv(p)[COLS]
        out.append({
            "run": tag, "model": m, "status": "ok", "rows": len(d),
            "v1_negative_frac": round(float((d.V1 < 0).mean()), 4),
            "allcol_negative_frac": round(float(np.mean([(d[c] < 0).mean() for c in V])), 4),
            "v1_min": round(float(d.V1.min()), 2), "v1_max": round(float(d.V1.max()), 2),
            "std_ratio_median": round(float((d[NUM].std() / mem[NUM].std()).median()), 4),
            "std_ratio_min": round(float((d[NUM].std() / mem[NUM].std()).min()), 4),
            "fraud_share": round(float(d.Class.mean()), 4),
            "malformed_rate": meta.get(m, {}).get("malformed_rate"),
            "fit_minutes": round(meta.get(m, {}).get("fit_seconds", float("nan")) / 60, 1)
                           if m in meta else None,
        })
    return out


rows = gen_rows("run1_prefix_fault", os.path.join(R1, "synthetic"),
                os.path.join(R1, "generator_runs_run1.json"))
rows += gen_rows("run2_d2_fix", os.path.join(EXP, "synthetic"),
                 os.path.join(EXP, "generator_runs.json"))
ref = {"run": "real", "model": "member set", "status": "ok", "rows": len(mem),
       "v1_negative_frac": round(float((mem.V1 < 0).mean()), 4),
       "allcol_negative_frac": round(float(np.mean([(mem[c] < 0).mean() for c in V])), 4),
       "v1_min": round(float(mem.V1.min()), 2), "v1_max": round(float(mem.V1.max()), 2),
       "std_ratio_median": 1.0, "std_ratio_min": 1.0,
       "fraud_share": round(float(mem.Class.mean()), 4)}
df = pd.DataFrame([ref] + rows)
os.makedirs(os.path.dirname(OUT), exist_ok=True)
df.to_csv(OUT, index=False)
print("=== generator-level comparison ===")
print(df.to_string(index=False))

print("\n=== evaluation-level comparison ===")
for tag, folder in (("run1", os.path.join(R1, "results")), ("run2", RES2)):
    for name in ("tstr_results.csv", "privacy_results.csv"):
        p = os.path.join(folder, name)
        if os.path.exists(p):
            d = pd.read_csv(p)
            keep = [c for c in d.columns if c in
                    ("train_data", "model", "pr_auc", "f1_fraud",
                     "generator", "group", "auc", "tpr_at_1pct_fpr")]
            print(f"\n-- {tag} / {name}")
            print(d[keep].to_string(index=False))
        else:
            print(f"\n-- {tag} / {name}: not present")
print("\nwrote", OUT)
