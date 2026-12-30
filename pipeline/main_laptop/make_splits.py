#!/usr/bin/env python
"""Build the disjoint partition declared in config.yaml. Deterministic under seed.

Exact duplicate rows are removed first: the OpenML distribution omits Kaggle's
Time column, leaving 9,144 byte-identical rows. A "non-member" that is a copy of
a member record is effectively a member, which would corrupt the membership
inference. See protocol.md, deviation D1.
"""
import json, os, numpy as np, pandas as pd
from common import CFG, ROOT, SPLITS, EXP, COLS

os.makedirs(SPLITS, exist_ok=True)
rng = np.random.default_rng(CFG["seeds"]["split"])

df = pd.read_csv(os.path.join(ROOT, CFG["dataset"]["raw_csv"]))
df["Class"] = df["Class"].astype(str).map({"0": 0, "1": 1}).astype(int)
df = df[COLS]
n_before, f_before = len(df), int(df["Class"].sum())
assert n_before == 284807 and f_before == 492, "raw dataset check failed"

dup = df.duplicated(keep="first")
df = df[~dup].reset_index(drop=True)
n_after, f_after = len(df), int(df["Class"].sum())
print(f"dedup: {n_before} -> {n_after} rows ({int(dup.sum())} dropped); "
      f"frauds {f_before} -> {f_after}")
assert n_after == CFG["dataset"]["rows_after_dedup"]
assert f_after == CFG["dataset"]["frauds_after_dedup"]

fraud_idx = rng.permutation(df.index[df["Class"] == 1].to_numpy())
non_idx = rng.permutation(df.index[df["Class"] == 0].to_numpy())
S, out, report = CFG["splits"], {}, {}
fp = npp = 0


def alloc(nf, nn):
    """Take the next nf fraud and nn non-fraud indices (never reused)."""
    global fp, npp
    f, n = fraud_idx[fp:fp + nf], non_idx[npp:npp + nn]
    fp += nf; npp += nn
    assert len(f) == nf and len(n) == nn, "ran out of rows"
    return f, n


def store(name, f, n):
    idx = np.concatenate([f, n]); rng.shuffle(idx)
    out[name] = df.loc[idx].reset_index(drop=True)
    out[name + "__idx"] = set(int(i) for i in idx)
    report[name] = {"rows": int(len(idx)), "fraud": int(len(f)),
                    "nonfraud": int(len(n)),
                    "fraud_rate": round(len(f) / len(idx), 6)}


for name in ("member", "nonmember", "test"):
    store(name, *alloc(S[name]["fraud"], S[name]["nonfraud"]))

# One shadow pool, repartitioned per shadow. Shokri et al. state shadow training
# sets may overlap each other; they must not overlap the target's sets.
pf, pn = alloc(S["shadow_pool"]["fraud"], S["shadow_pool"]["nonfraud"])
report["shadow_pool"] = {"rows": int(len(pf) + len(pn)), "fraud": int(len(pf)),
                         "nonfraud": int(len(pn))}
for s in range(S["n_shadows"]):
    r = np.random.default_rng(CFG["seeds"]["shadow_offsets"][s])
    f, n = r.permutation(pf), r.permutation(pn)
    mf, mn = S["member"]["fraud"], S["member"]["nonfraud"]
    store(f"shadow{s}_member", f[:mf], n[:mn])
    store(f"shadow{s}_nonmember", f[mf:mf + S["nonmember"]["fraud"]],
          n[mn:mn + S["nonmember"]["nonfraud"]])

# ---- checks -----------------------------------------------------------------
names = [k for k in out if not k.endswith("__idx")]
targets = ["member", "nonmember", "test"]
problems = {}
for i, a in enumerate(names):
    for b in names[i + 1:]:
        same_shadow = a.split("_")[0] == b.split("_")[0] and a.startswith("shadow")
        must_be_disjoint = (a in targets or b in targets) or same_shadow
        ov = len(out[a + "__idx"] & out[b + "__idx"])
        if must_be_disjoint and ov:
            problems[f"{a}|{b}"] = ov
report["_fraud_used"] = int(fp)
report["_nonfraud_used"] = int(npp)
report["_frauds_available"] = f_after
report["_index_overlaps_where_disjointness_required"] = problems or "none"

content = {k: set(map(tuple, out[k].round(6).to_numpy())) for k in names}
dupes = {f"{a}|{b}": len(content[a] & content[b])
         for i, a in enumerate(names) for b in names[i + 1:]
         if (a in targets or b in targets) and len(content[a] & content[b])}
report["_content_duplicates_across_target_sets"] = dupes or "none"

for k in names:
    out[k].to_csv(os.path.join(SPLITS, f"{k}.csv"), index=False)
print(json.dumps(report, indent=2))
json.dump(report, open(os.path.join(EXP, "splits_report.json"), "w"), indent=2)
assert not problems, f"required-disjoint sets overlap: {problems}"
assert not dupes, f"duplicate content across target sets: {dupes}"
assert fp <= f_after
print(f"OK: splits disjoint, no duplicate content; {fp} of {f_after} frauds used")
