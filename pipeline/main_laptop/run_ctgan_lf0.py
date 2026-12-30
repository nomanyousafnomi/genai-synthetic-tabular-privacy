#!/usr/bin/env python
"""S1 (EXPLORATORY, post-hoc): CTGAN with log_frequency=False.

Deliberately a separate file from run_generators.py so the pre-registered
pipeline and its outputs stay untouched. See protocol.md, S1.
"""
import json, os, time
import numpy as np
from common import CFG, EXP, COLS, load_split, set_threads
THREADS = set_threads()
import torch
from ctgan import CTGAN

OUTD = os.path.join(EXP, "synthetic"); os.makedirs(OUTD, exist_ok=True)
META = os.path.join(EXP, "generator_runs_s1.json")
N = CFG["sampling"]["n_synthetic"]
G = CFG["generators"]["ctgan"]
STAGES = [("ctgan_lf0_target", "member"), ("ctgan_lf0_shadow0", "shadow0_member"),
          ("ctgan_lf0_shadow1", "shadow1_member")]


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


if __name__ == "__main__":
    meta = json.load(open(META)) if os.path.exists(META) else {}
    for stage, split in STAGES:
        out = os.path.join(OUTD, f"{stage}.csv")
        if os.path.exists(out):
            log(f"skip {stage} (exists)"); continue
        df = load_split(split)[COLS]
        torch.manual_seed(CFG["seeds"]["ctgan"]); np.random.seed(CFG["seeds"]["ctgan"])
        log(f"{stage}: CTGAN(log_frequency=False) on {len(df)} rows, {G['epochs']} epochs")
        t0 = time.time()
        m = CTGAN(epochs=G["epochs"], batch_size=G["batch_size"], verbose=False,
                  enable_gpu=False, log_frequency=False)   # <-- the only difference
        m.fit(df, discrete_columns=["Class"])
        t_fit = time.time() - t0
        t0 = time.time(); syn = m.sample(N); t_sample = time.time() - t0
        syn[COLS].to_csv(out, index=False)
        log(f"{stage}: fit {t_fit:.1f}s, sample {t_sample:.1f}s, "
            f"{int(syn['Class'].sum())}/{len(syn)} fraud "
            f"({syn['Class'].mean():.4f}) vs {df['Class'].mean():.4f} in member set")
        meta[stage] = {"generator": "ctgan", "variant": "log_frequency=False",
                       "exploratory": True, "train_split": split,
                       "rows_in": int(len(df)), "epochs": G["epochs"],
                       "fit_seconds": round(t_fit, 1),
                       "sample_seconds": round(t_sample, 1), "rows_out": int(len(syn)),
                       "fraud_rows_out": int(syn["Class"].sum()),
                       "fraud_rate_out": round(float(syn["Class"].mean()), 4),
                       "malformed_rate": 0.0, "threads": THREADS}
        json.dump(meta, open(META, "w"), indent=2)
    log("S1 GENERATORS COMPLETE")
