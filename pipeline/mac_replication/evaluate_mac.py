#!/usr/bin/env python
"""Pre-registered evaluation (protocol.md) for a Mac run, by IMPORTING the tracked
03_week2_methodology/code/evaluate.py unchanged and redirecting only:
  * where it reads synthetic data and writes tables/figures (the run folder, never the Linux folders),
  * which split folder load_split reads (default: the tracked splits),
  * RandomForest n_jobs (speed only; predictions are identical across n_jobs, tuning/njobs.json),
  * the number of shadows used by the attack (Tier 2 only; default 2 from config.yaml).
The truncation (D2) is derived from the synthetic files by evaluate.equalise(), as on Linux.

usage: evaluate_mac.py [--s1] [--n-shadows K] [--fams ctgan,llm] [--target-suffix SFX] [--out SUBDIR]
       with MAC_RUN_DIR set to the run folder.
"""
import argparse, json, os, sys
import mac_common as M
sys.path.insert(0, os.path.join(M.REPO, "03_week2_methodology", "code"))
import common                                     # tracked, read-only
common.SPLITS = M.SPLITS
import evaluate as E                              # tracked, read-only
from sklearn.ensemble import RandomForestClassifier as _RF
M.set_threads()

ap = argparse.ArgumentParser()
ap.add_argument("--s1", action="store_true"); ap.add_argument("--n-shadows", type=int, default=None)
ap.add_argument("--out", default=None)
a = ap.parse_args()


def RF(**kw):
    kw["n_jobs"] = M.MAC["threads"]["sklearn_n_jobs"]
    return _RF(**kw)


E.RandomForestClassifier = RF
E.SYN = os.path.join(M.RUN, "synthetic")
if a.n_shadows:
    E.CFG["splits"]["n_shadows"] = a.n_shadows
res = os.path.join(M.RUN, a.out or ("results/sensitivity_s1" if a.s1 else "results"))
E.RES = res
E.FIG = res if a.s1 else os.path.join(M.RUN, a.out + "_figures" if a.out else "figures")
os.makedirs(E.RES, exist_ok=True); os.makedirs(E.FIG, exist_ok=True)

member, test = M.load_split("member"), M.load_split("test")
out = {}
if a.s1:
    E.FAMS = {"CTGAN log_frequency=False (exploratory)": "ctgan_lf0"}
    print("S1 EXPLORATORY: post-hoc sensitivity analysis, not pre-registered", flush=True)
    E.fidelity(member, out); E.tstr(member, test, out); E.privacy(out)
    json.dump(out, open(os.path.join(E.RES, "s1_results.json"), "w"), indent=2, default=str)
else:
    print(f"member {len(member)} rows ({int(member.Class.sum())} fraud) | test {len(test)} rows "
          f"({int(test.Class.sum())} fraud) | splits {M.SPLITS}", flush=True)
    print("-- row counts"); E.equalise()
    print("-- fidelity"); E.fidelity(member, out)
    print("-- TSTR"); E.tstr(member, test, out)
    print("-- privacy"); E.privacy(out)
    json.dump(out, open(os.path.join(E.RES, "all_results.json"), "w"), indent=2, default=str)
print("wrote", E.RES, "and", E.FIG, flush=True)
