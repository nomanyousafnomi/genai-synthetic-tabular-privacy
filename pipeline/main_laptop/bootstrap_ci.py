#!/usr/bin/env python
"""Counts and bootstrap intervals behind each synthetic-data number.

REPORTING ONLY. Nothing here changes protocol.md: the point estimates are
unchanged and no metric, model or threshold is altered. Intervals are
percentile bootstrap over the evaluation sets, which is where the scarcity
bites (94 fraud test rows, 94 fraud non-members).
"""
import json, os, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
from common import CFG, EXP, COLS, VCOLS, load_split, set_threads
set_threads()
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import average_precision_score, f1_score, roc_curve, roc_auc_score

RES = os.path.abspath(os.path.join(os.path.dirname(EXP), CFG["paths"]["results"]))
SYN = os.path.join(EXP, "synthetic")
B = 1000
rng = np.random.default_rng(CFG["seeds"]["attack"])
TRUNC = 932            # the equal-count value evaluate.py used

mem, test, non = load_split("member"), load_split("test"), load_split("nonmember")
FAMS = {"CTGAN": "ctgan", "DistilGPT-2": "llm"}
rows = []


def ci(vals, lo=2.5, hi=97.5):
    return float(np.percentile(vals, lo)), float(np.percentile(vals, hi))


print("=== how many synthetic fraud rows stand behind each TSTR number ===")
Xte, yte = test[VCOLS + ["Amount"]].values, test["Class"].values
print(f"  real test set: {len(test):,} rows, {int(yte.sum())} fraud "
      f"({yte.mean()*100:.3f}%)  -> 1 fraud test row = {100/yte.sum():.2f}% of recall")
for lab, pre in [("Real (reference)", None)] + list(FAMS.items()):
    d = mem if pre is None else pd.read_csv(os.path.join(SYN, f"{pre}_target.csv"))[COLS].iloc[:TRUNC]
    nf = int(d.Class.sum())
    X, y = d[VCOLS + ["Amount"]].values, d["Class"].values
    for mn, m in (("RandomForest", RandomForestClassifier(n_estimators=200,
                   class_weight="balanced", random_state=42, n_jobs=4)),
                  ("MLP", MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=400,
                                        random_state=42))):
        m.fit(X, y)
        p, pred = m.predict_proba(Xte)[:, 1], m.predict(Xte)
        pr, f1 = average_precision_score(yte, p), f1_score(yte, pred, zero_division=0)
        bp, bf = [], []
        idx = np.arange(len(yte))
        for _ in range(B):
            s = rng.choice(idx, len(idx), replace=True)
            if yte[s].sum() == 0:
                continue
            bp.append(average_precision_score(yte[s], p[s]))
            bf.append(f1_score(yte[s], pred[s], zero_division=0))
        prl, prh = ci(bp); f1l, f1h = ci(bf)
        rows.append({"kind": "TSTR", "generator": lab, "model": mn,
                     "synthetic_fraud_rows": nf, "train_rows": len(d),
                     "pr_auc": round(pr, 4), "pr_auc_ci95": f"[{prl:.3f}, {prh:.3f}]",
                     "f1_fraud": round(f1, 4), "f1_ci95": f"[{f1l:.3f}, {f1h:.3f}]"})
        print(f"  {lab:18s} {mn:13s} synth-fraud {nf:4d}  PR-AUC {pr:.4f} [{prl:.3f},{prh:.3f}]"
              f"  F1 {f1:.4f} [{f1l:.3f},{f1h:.3f}]", flush=True)


def feats(real, s):
    mu, sd = s[COLS].values.mean(0), s[COLS].values.std(0) + 1e-9
    R, S = (real[COLS].values - mu) / sd, (s[COLS].values - mu) / sd
    nn = NearestNeighbors(n_neighbors=min(5, len(S))).fit(S)
    d, i = nn.kneighbors(R)
    return np.column_stack([d[:, 0], d.mean(1), d[:, 0] / (d.mean(1) + 1e-9),
                            np.abs(R - S[i[:, 0]]).max(1)])


print("\n=== membership inference: counts, resolution limits and intervals ===")
for lab, pre in FAMS.items():
    st = pd.read_csv(os.path.join(SYN, f"{pre}_target.csv"))[COLS].iloc[:TRUNC]
    Xs, ys = [], []
    for i in range(CFG["splits"]["n_shadows"]):
        ss = pd.read_csv(os.path.join(SYN, f"{pre}_shadow{i}.csv"))[COLS].iloc[:TRUNC]
        for sp, l in ((f"shadow{i}_member", 1), (f"shadow{i}_nonmember", 0)):
            F = feats(load_split(sp), ss); Xs.append(F); ys.append(np.full(len(F), l))
    atk = LogisticRegression(max_iter=1000).fit(np.vstack(Xs), np.concatenate(ys))
    sm, sn = atk.predict_proba(feats(mem, st))[:, 1], atk.predict_proba(feats(non, st))[:, 1]
    gm, gn = mem.Class.values, non.Class.values
    for g, mm, mn_ in (("overall", np.ones(len(gm), bool), np.ones(len(gn), bool)),
                       ("non-fraud", gm == 0, gn == 0), ("fraud", gm == 1, gn == 1)):
        a, b = sm[mm], sn[mn_]
        y = np.r_[np.ones(len(a)), np.zeros(len(b))]; s = np.r_[a, b]
        fpr, tpr, _ = roc_curve(y, s)
        auc = roc_auc_score(y, s)
        t1 = float(np.interp(0.01, fpr, tpr))
        minfpr = 1.0 / len(b)
        resolvable = 0.001 >= minfpr
        t01 = float(np.interp(0.001, fpr, tpr)) if resolvable else np.nan
        ba = []
        for _ in range(B):
            ia = rng.choice(len(a), len(a), replace=True)
            ib = rng.choice(len(b), len(b), replace=True)
            yy = np.r_[np.ones(len(ia)), np.zeros(len(ib))]
            ss_ = np.r_[a[ia], b[ib]]
            ba.append(roc_auc_score(yy, ss_))
        al, ah = ci(ba)
        rows.append({"kind": "MIA", "generator": lab, "group": g,
                     "n_members": int(len(a)), "n_nonmembers": int(len(b)),
                     "min_resolvable_fpr_pct": round(minfpr * 100, 3),
                     "auc": round(auc, 4), "auc_ci95": f"[{al:.3f}, {ah:.3f}]",
                     "tpr_at_1pct_fpr": round(t1, 4),
                     "tpr_at_0.1pct_fpr": (round(t01, 4) if resolvable else "not resolvable")})
        print(f"  {lab:12s} {g:10s} members {len(a):4d} non-members {len(b):5d} "
              f"| 1 FP = {minfpr*100:5.2f}% FPR | AUC {auc:.3f} [{al:.3f},{ah:.3f}] "
              f"| TPR@1% {t1:.3f} | TPR@0.1% "
              f"{(f'{t01:.3f}' if resolvable else 'not resolvable')}", flush=True)

pd.DataFrame(rows).to_csv(os.path.join(RES, "counts_and_intervals.csv"), index=False)
print("\nwrote", os.path.join(RES, "counts_and_intervals.csv"))
