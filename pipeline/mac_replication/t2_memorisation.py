#!/usr/bin/env python
"""Memorisation check (protocol.md M1) applied to every T2.1 seed target.
ADDED AFTER Tier 2 results were seen (not in protocol_t2.md); the computation is exactly
03_week2_methodology/code/memorisation_check.py (member-standardised NN distances of synthetic
fraud rows to the 94 member vs 94 non-member fraud rows) plus a two-sided binomial test on the
"nearer a member" count. Read-only on the synthetic files. Writes tier2/t21/results/t21_memorisation.csv."""
import os
import numpy as np, pandas as pd, yaml
from scipy.stats import binomtest
import mac_common as M

T2 = os.path.join(M.REPO, "mac_native_runs", "tier2"); C = yaml.safe_load(open(os.path.join(T2, "config_t2.yaml")))
T1 = os.path.join(M.REPO, C["tier1_run"], "synthetic")
F = M.F
mem, non = M.load_split("member"), M.load_split("nonmember")
mu, sd = mem[F].values.mean(0), mem[F].values.std(0) + 1e-9
Z = lambda d: (d[F].values - mu) / sd
mem_f, non_f = Z(mem[mem.Class == 1]), Z(non[non.Class == 1])
nn = lambda a, b: np.sqrt(((a[:, None, :] - b[None, :, :]) ** 2).sum(-1)).min(1)
D = np.sqrt(((mem_f[:, None, :] - mem_f[None, :, :]) ** 2).sum(-1)); np.fill_diagonal(D, np.inf); floor = float(D.min(1).min())
memset = set(map(tuple, mem[mem.Class == 1][F].round(2).to_numpy()))
rows = []
for s in [42] + C["t2_1_seeds"]["new_seeds"]:
    for fam, lab in (("llm", "DistilGPT-2"), ("ctgan", "CTGAN")):
        p = os.path.join(T1, f"{fam}_target.csv") if s == 42 else os.path.join(T2, "t21", "synthetic", f"{fam}_target_seed{s}.csv")
        d = pd.read_csv(p); f = d[d.Class == 1]
        r = {"generator": lab, "seed": s, "synthetic_fraud_rows": int(len(f))}
        if len(f):
            S = Z(f); dm, dn = nn(S, mem_f), nn(S, non_f); k = int((dm < dn).sum())
            r.update({"nn_member_min": float(dm.min()), "nn_member_median": float(np.median(dm)),
                      "nn_nonmember_median": float(np.median(dn)),
                      "median_ratio_member_over_nonmember": float(np.median(dm) / np.median(dn)),
                      "closer_to_member_than_nonmember": k, "binom_p_two_sided": float(binomtest(k, len(f)).pvalue),
                      "below_member_to_member_floor": int((dm < floor).sum()),
                      "exact_2dp_duplicates_of_member_fraud": int(sum(1 for t in map(tuple, f[F].round(2).to_numpy()) if t in memset)),
                      "member_to_member_floor": floor})
        rows.append(r)
d = pd.DataFrame(rows)
d.to_csv(os.path.join(T2, "t21", "results", "t21_memorisation.csv"), index=False)
for g, x in d.groupby("generator"):
    x = x.dropna(subset=["binom_p_two_sided"])
    print(f"{g}: {len(x)} seeds with fraud rows | median ratio {x.median_ratio_member_over_nonmember.min():.3f}-{x.median_ratio_member_over_nonmember.max():.3f}"
          f" | p<0.05 in {(x.binom_p_two_sided < 0.05).sum()} seeds | p range {x.binom_p_two_sided.min():.4f}-{x.binom_p_two_sided.max():.3f}"
          f" | rows below floor total {int(x.below_member_to_member_floor.sum())} | exact dupes {int(x.exact_2dp_duplicates_of_member_fraud.sum())}")
