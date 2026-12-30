#!/usr/bin/env python
"""Read-only: does the language model's fraud utility come from generalisation
or from copying training rows?

For each synthetic fraud row we take the nearest-neighbour distance to the 94
member fraud rows (which the generator saw) and to the 94 non-member fraud rows
(which it did not). Copying shows up as distances to members that are both
small in absolute terms and systematically smaller than distances to
non-members. Generalisation shows up as the two being comparable.

Features are standardised with member-set statistics; Class is excluded because
it is constant within the fraud subset. Nothing here changes any result.
"""
import json, os
import numpy as np, pandas as pd
from common import EXP, VCOLS, load_split

OUT = os.path.abspath(os.path.join(os.path.dirname(EXP), "..",
                                   "04_week3_evaluation", "results",
                                   "memorisation_check.csv"))
F = VCOLS + ["Amount"]
mem, non = load_split("member"), load_split("nonmember")
mu, sd = mem[F].values.mean(0), mem[F].values.std(0) + 1e-9
Z = lambda d: (d[F].values - mu) / sd

mem_f, non_f = Z(mem[mem.Class == 1]), Z(non[non.Class == 1])
print(f"reference sets: {len(mem_f)} member fraud rows, {len(non_f)} non-member fraud rows")


def nn(a, b):
    """min distance from each row of a to any row of b."""
    return np.sqrt(((a[:, None, :] - b[None, :, :]) ** 2).sum(-1)).min(1)


# leave-one-out nearest neighbour *within* the member fraud rows: the natural
# yardstick for "as close as two real fraud rows get to each other"
D = np.sqrt(((mem_f[:, None, :] - mem_f[None, :, :]) ** 2).sum(-1))
np.fill_diagonal(D, np.inf)
loo = D.min(1)
floor = float(loo.min())
print(f"member-to-member fraud NN distance: min {floor:.3f}, median {np.median(loo):.3f}")

# the same yardstick across the member/non-member boundary, as a control
cross = nn(non_f, mem_f)
print(f"non-member fraud -> member fraud NN: min {cross.min():.3f}, "
      f"median {np.median(cross):.3f}   (real rows the generator never saw)")

rows = []
for lab, stage in (("DistilGPT-2", "llm_target"), ("CTGAN", "ctgan_target")):
    d = pd.read_csv(os.path.join(EXP, "synthetic", f"{stage}.csv"))
    f = d[d.Class == 1]
    if not len(f):
        continue
    S = Z(f)
    dm, dn = nn(S, mem_f), nn(S, non_f)
    dup = sum(1 for r in map(tuple, f[F].round(2).to_numpy())
              if r in set(map(tuple, mem[mem.Class == 1][F].round(2).to_numpy())))
    rec = {"generator": lab, "synthetic_fraud_rows": int(len(f)),
           "nn_member_min": round(float(dm.min()), 3),
           "nn_member_median": round(float(np.median(dm)), 3),
           "nn_nonmember_min": round(float(dn.min()), 3),
           "nn_nonmember_median": round(float(np.median(dn)), 3),
           "median_ratio_member_over_nonmember": round(float(np.median(dm) / np.median(dn)), 3),
           "closer_to_member_than_nonmember": int((dm < dn).sum()),
           "below_member_to_member_floor": int((dm < floor).sum()),
           "exact_2dp_duplicates_of_member_fraud": int(dup),
           "member_to_member_floor": round(floor, 3)}
    rows.append(rec)
    print(f"\n{lab}: {len(f)} synthetic fraud rows")
    print(f"  NN to MEMBER fraud     min {dm.min():7.3f}  median {np.median(dm):7.3f}")
    print(f"  NN to NON-MEMBER fraud min {dn.min():7.3f}  median {np.median(dn):7.3f}")
    print(f"  median ratio member/non-member : {np.median(dm)/np.median(dn):.3f}"
          f"   (1.0 = no preference for training rows)")
    print(f"  rows closer to a member than to any non-member : "
          f"{int((dm < dn).sum())}/{len(f)}  (chance ~{len(f)//2})")
    print(f"  rows below the member-to-member floor ({floor:.3f}) : {int((dm < floor).sum())}")
    print(f"  exact 2dp duplicates of a member fraud row     : {dup}")

pd.DataFrame(rows).to_csv(OUT, index=False)
print("\nwrote", OUT)
