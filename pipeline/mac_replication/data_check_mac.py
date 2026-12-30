#!/usr/bin/env python
"""Data check + splits check for a Mac run (MAC_RUN_DIR).
1. If the raw OpenML CSV is missing, run the tracked fetch_data.py unchanged from a copy
   (its dataset_check.json lands in the copy, never in the tracked experiments folder).
2. Verify 284,807 rows / 492 frauds.
3. Run the tracked make_splits.py unchanged from a copy in <run>/_splitcheck and require every
   split to be byte-identical to the tracked splits. Exit 1 on any mismatch.
"""
import filecmp, json, os, shutil, subprocess, sys
import pandas as pd
import mac_common as M

R = M.RUN; os.makedirs(R, exist_ok=True)
SRC = os.path.join(M.REPO, "03_week2_methodology")
RAW = os.path.join(M.REPO, M.MAC["paths"]["raw_csv"])


def copy_tree(dst):
    if not os.path.exists(dst):
        os.makedirs(os.path.join(dst, "experiments")); os.makedirs(os.path.join(dst, "data"))
        shutil.copytree(os.path.join(SRC, "code"), os.path.join(dst, "code"),
                        ignore=shutil.ignore_patterns("__pycache__"))
        shutil.copy(os.path.join(SRC, "config.yaml"), dst)
        os.makedirs(os.path.dirname(RAW), exist_ok=True)
        os.symlink(os.path.dirname(RAW), os.path.join(dst, "data", "raw"))
    return dst


rep = {}
cp = copy_tree(os.path.join(R, "_splitcheck", "03_week2_methodology"))
if not os.path.exists(RAW):
    M.log("raw CSV missing: running tracked fetch_data.py from a copy")
    subprocess.run([sys.executable, "code/fetch_data.py"], cwd=cp, check=True)
df = pd.read_csv(RAW)
cls = df["Class"].astype(str)
rep["raw_rows"], rep["raw_frauds"] = int(len(df)), int((cls == sorted(cls.unique())[-1]).sum())
rep["raw_ok"] = rep["raw_rows"] == 284807 and rep["raw_frauds"] == 492
M.log(f"raw: {rep['raw_rows']} rows, {rep['raw_frauds']} frauds -> {'VERIFIED' if rep['raw_ok'] else 'MISMATCH'}")
p = subprocess.run([sys.executable, "code/make_splits.py"], cwd=cp, capture_output=True, text=True)
open(os.path.join(R, "_splitcheck", "make_splits.log"), "w").write(p.stdout + p.stderr)
rep["make_splits_rc"] = p.returncode
rep["splits"] = {}
tracked = os.path.join(SRC, "data", "splits")
for f in sorted(os.listdir(tracked)):
    new = os.path.join(cp, "data", "splits", f)
    rep["splits"][f] = os.path.exists(new) and filecmp.cmp(new, os.path.join(tracked, f), shallow=False)
rep["all_identical"] = all(rep["splits"].values()) and p.returncode == 0
json.dump(rep, open(os.path.join(R, "data_and_splits_check.json"), "w"), indent=2)
M.log(f"splits identical to tracked: {rep['splits']}")
M.log("DATA+SPLITS CHECK " + ("PASS" if rep["all_identical"] and rep["raw_ok"] else "FAIL"))
sys.exit(0 if rep["all_identical"] and rep["raw_ok"] else 1)
