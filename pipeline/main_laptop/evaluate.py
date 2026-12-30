#!/usr/bin/env python
"""Phase 4: run the pre-registered evaluation in protocol.md on both generators."""
import json, os, sys, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
from common import CFG, EXP, COLS, VCOLS, load_split, set_threads
set_threads()

from scipy.stats import ks_2samp
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import average_precision_score, f1_score, roc_curve, roc_auc_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RES = os.path.abspath(os.path.join(os.path.dirname(EXP), CFG["paths"]["results"]))
FIG = os.path.abspath(os.path.join(os.path.dirname(EXP), CFG["paths"]["figures"]))
os.makedirs(RES, exist_ok=True); os.makedirs(FIG, exist_ok=True)
SYN = os.path.join(EXP, "synthetic")
FAMS = {"CTGAN": "ctgan", "DistilGPT-2": "llm"}
plt.rcParams.update({"font.size": 7, "figure.dpi": 200, "axes.grid": True,
                     "grid.alpha": .3, "font.family": "serif"})
W = 3.4   # single-column inches


_TRUNC = {"n": None}


def equalise():
    """protocol.md D2: if any generator fell short of the target row count,
    truncate every synthetic set to the smallest valid count so the comparison
    stays like-for-like. Returns the count in force, or None if all are equal."""
    import glob
    counts = {os.path.basename(f)[:-4]: sum(1 for _ in open(f)) - 1
              for f in sorted(glob.glob(os.path.join(SYN, "*.csv")))}
    if not counts:
        return None
    lo = min(counts.values())
    if lo != max(counts.values()):
        _TRUNC["n"] = lo
        print(f"  ROW COUNTS DIFFER {counts}")
        print(f"  -> truncating every synthetic set to {lo} rows (protocol.md D2)",
              flush=True)
    return _TRUNC["n"]


def syn(stage):
    p = os.path.join(SYN, f"{stage}.csv")
    if not os.path.exists(p):
        return None
    d = pd.read_csv(p)[COLS]
    return d.iloc[:_TRUNC["n"]] if _TRUNC["n"] else d


# ------------------------------------------------------------------ fidelity
def fidelity(member, out):
    rows, percol = [], {}
    for label, pre in FAMS.items():
        s = syn(f"{pre}_target")
        if s is None or len(s) == 0:
            rows.append({"generator": label, "status": "no output"}); continue
        ks = {c: ks_2samp(member[c].values, s[c].values).statistic for c in COLS}
        percol[label] = ks
        cr, cs = member[COLS].corr().values, s[COLS].corr().values
        m = ~np.eye(len(COLS), dtype=bool)
        rows.append({"generator": label, "status": "ok", "rows": len(s),
                     "ks_mean": np.mean(list(ks.values())),
                     "ks_median": np.median(list(ks.values())),
                     "ks_max": max(ks.values()),
                     "ks_worst_column": max(ks, key=ks.get),
                     "corr_mean_abs_diff": np.nanmean(np.abs(cr - cs)[m]),
                     "corr_frobenius": np.sqrt(np.nansum((cr - cs) ** 2)),
                     "fraud_rate_synth": float(s["Class"].mean())})
    pd.DataFrame(rows).to_csv(os.path.join(RES, "fidelity_summary.csv"), index=False)
    if percol:
        pd.DataFrame(percol).to_csv(os.path.join(RES, "fidelity_per_column.csv"))
        f, a = plt.subplots(figsize=(W, 2.0))
        x = np.arange(len(COLS))
        for i, (lab, ks) in enumerate(percol.items()):
            a.bar(x + (i - .5) * .4, [ks[c] for c in COLS], .4, label=lab)
        a.set_xticks(x); a.set_xticklabels(COLS, rotation=90, fontsize=4)
        a.set_ylabel("KS statistic"); a.legend(fontsize=6, frameon=False)
        a.set_title("Per-column distributional distance (lower is better)", fontsize=7)
        f.tight_layout(); f.savefig(os.path.join(FIG, "fig_fidelity_percolumn.png")); plt.close(f)
    out["fidelity"] = rows
    return rows


# ------------------------------------------------------------------ TSTR
def tstr(member, test, out):
    Xte, yte = test[VCOLS + ["Amount"]].values, test["Class"].values
    def models():
        return {"RandomForest": RandomForestClassifier(
                    n_estimators=200, class_weight="balanced", random_state=42, n_jobs=4),
                "MLP": MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=400,
                                     random_state=42)}
    rows = []
    sources = [("Real (TRTR reference)", member)]
    for label, pre in FAMS.items():
        s = syn(f"{pre}_target")
        if s is not None and len(s):
            sources.append((label, s))
    for src_label, df in sources:
        X, y = df[VCOLS + ["Amount"]].values, df["Class"].values
        for mname, m in models().items():
            if len(np.unique(y)) < 2:
                rows.append({"train_data": src_label, "model": mname,
                             "pr_auc": np.nan, "f1_fraud": np.nan,
                             "note": "synthetic data contained a single class"})
                continue
            m.fit(X, y)
            p = m.predict_proba(Xte)[:, 1]
            rows.append({"train_data": src_label, "model": mname,
                         "pr_auc": average_precision_score(yte, p),
                         "f1_fraud": f1_score(yte, m.predict(Xte), pos_label=1,
                                              zero_division=0),
                         "note": ""})
            print(f"  TSTR {src_label:24s} {mname:13s} PR-AUC {rows[-1]['pr_auc']:.4f} "
                  f"F1 {rows[-1]['f1_fraud']:.4f}", flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(os.path.join(RES, "tstr_results.csv"), index=False)
    f, a = plt.subplots(figsize=(W, 1.9))
    piv = d.pivot_table(index="train_data", columns="model", values="pr_auc")
    piv = piv.reindex([s[0] for s in sources])
    piv.plot(kind="bar", ax=a, width=.7, legend=True)
    a.set_ylabel("PR-AUC (fraud)"); a.set_xlabel("")
    a.axhline(test["Class"].mean(), ls="--", lw=.8, c="k")
    a.text(.02, test["Class"].mean() * 1.4, "random baseline", fontsize=5, transform=a.get_yaxis_transform())
    a.set_yscale("log"); a.legend(fontsize=6, frameon=False)
    a.set_xticklabels([t.get_text() for t in a.get_xticklabels()], rotation=12, fontsize=6)
    a.set_title("Train-Synthetic-Test-Real utility", fontsize=7)
    f.tight_layout(); f.savefig(os.path.join(FIG, "fig_tstr.png")); plt.close(f)
    out["tstr"] = rows
    return rows


# ------------------------------------------------------------------ privacy
def feats(real, s):
    """Four attack features; standardisation uses synthetic statistics only."""
    mu, sd = s[COLS].values.mean(0), s[COLS].values.std(0) + 1e-9
    R, S = (real[COLS].values - mu) / sd, (s[COLS].values - mu) / sd
    k = min(5, len(S))
    nn = NearestNeighbors(n_neighbors=k).fit(S)
    d, idx = nn.kneighbors(R)
    nearest = S[idx[:, 0]]
    return np.column_stack([d[:, 0], d.mean(1), d[:, 0] / (d.mean(1) + 1e-9),
                            np.abs(R - nearest).max(1)])


def tpr_at(fpr, tpr, q):
    return float(np.interp(q, fpr, tpr))


def privacy(out):
    rows, curves = [], {}
    for label, pre in FAMS.items():
        st = syn(f"{pre}_target")
        if st is None or len(st) == 0:
            rows.append({"generator": label, "status": "no output"}); continue
        Xs, ys = [], []
        for i in range(CFG["splits"]["n_shadows"]):
            ss = syn(f"{pre}_shadow{i}")
            if ss is None or len(ss) == 0:
                continue
            for split, lab in ((f"shadow{i}_member", 1), (f"shadow{i}_nonmember", 0)):
                F = feats(load_split(split), ss)
                Xs.append(F); ys.append(np.full(len(F), lab))
        if not Xs:
            rows.append({"generator": label, "status": "no shadow output"}); continue
        atk = LogisticRegression(max_iter=1000).fit(np.vstack(Xs), np.concatenate(ys))

        mem, non = load_split("member"), load_split("nonmember")
        Fm, Fn = feats(mem, st), feats(non, st)
        sc = np.concatenate([atk.predict_proba(Fm)[:, 1], atk.predict_proba(Fn)[:, 1]])
        yy = np.concatenate([np.ones(len(Fm)), np.zeros(len(Fn))])
        groups = np.concatenate([mem["Class"].values, non["Class"].values])
        for gname, mask in (("overall", np.ones(len(yy), bool)),
                            ("non-fraud", groups == 0), ("fraud", groups == 1)):
            if len(np.unique(yy[mask])) < 2:
                continue
            fpr, tpr, _ = roc_curve(yy[mask], sc[mask])
            n_neg = int((yy[mask] == 0).sum())
            rec = {"generator": label, "group": gname,
                   "n_members": int((yy[mask] == 1).sum()), "n_nonmembers": n_neg,
                   "auc": roc_auc_score(yy[mask], sc[mask]),
                   "tpr_at_1pct_fpr": tpr_at(fpr, tpr, 0.01),
                   "min_resolvable_fpr": 1.0 / n_neg}
            rec["tpr_at_0.1pct_fpr"] = (tpr_at(fpr, tpr, 0.001)
                                        if 0.001 >= 1.0 / n_neg else np.nan)
            rec["note"] = ("" if 0.001 >= 1.0 / n_neg else
                           f"0.1% FPR below resolution (1 FP = {100.0/n_neg:.2f}% FPR)")
            rows.append(rec)
            curves[(label, gname)] = (fpr, tpr)
            print(f"  MIA {label:12s} {gname:10s} AUC {rec['auc']:.3f} "
                  f"TPR@1%FPR {rec['tpr_at_1pct_fpr']:.3f}", flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(RES, "privacy_results.csv"), index=False)

    if curves:
        f, a = plt.subplots(figsize=(W, 2.3))
        for (lab, g), (fpr, tpr) in curves.items():
            if g != "overall":
                continue
            a.plot(fpr, tpr, lw=1.2, label=f"{lab}")
        a.plot([1e-4, 1], [1e-4, 1], "k--", lw=.8, label="chance")
        a.set_xscale("log"); a.set_yscale("log"); a.set_xlim(1e-4, 1); a.set_ylim(1e-3, 1)
        a.axvline(.001, c="grey", lw=.6, ls=":"); a.axvline(.01, c="grey", lw=.6, ls=":")
        a.set_xlabel("False positive rate"); a.set_ylabel("True positive rate")
        a.legend(fontsize=6, frameon=False, loc="upper left")
        a.set_title("Membership inference (log-log)", fontsize=7)
        f.tight_layout(); f.savefig(os.path.join(FIG, "fig_mia_roc.png")); plt.close(f)

        f, a = plt.subplots(figsize=(W, 2.0))
        d = pd.DataFrame(rows)
        d = d[d.group.isin(["fraud", "non-fraud"])]
        if len(d):
            d.pivot_table(index="generator", columns="group", values="auc").plot(
                kind="bar", ax=a, width=.65)
            a.axhline(.5, ls="--", lw=.8, c="k")
            a.set_ylabel("attack ROC AUC"); a.set_xlabel("")
            a.set_ylim(0.3, max(.75, d.auc.max() + .05))
            a.legend(fontsize=6, frameon=False, title=None)
            a.set_xticklabels([t.get_text() for t in a.get_xticklabels()], rotation=0, fontsize=6)
            a.set_title("Attack strength: fraud vs non-fraud records", fontsize=7)
            f.tight_layout(); f.savefig(os.path.join(FIG, "fig_mia_groups.png")); plt.close(f)
    out["privacy"] = rows
    return rows


if __name__ == "__main__":
    member, test = load_split("member"), load_split("test")
    print(f"member {len(member)} rows ({int(member.Class.sum())} fraud) | "
          f"test {len(test)} rows ({int(test.Class.sum())} fraud)", flush=True)
    out = {}
    print("-- row counts"); equalise()
    print("-- fidelity"); fidelity(member, out)
    print("-- TSTR");     tstr(member, test, out)
    print("-- privacy");  privacy(out)
    json.dump(out, open(os.path.join(RES, "all_results.json"), "w"), indent=2, default=str)
    print("\nwrote results to", RES, "and figures to", FIG)
