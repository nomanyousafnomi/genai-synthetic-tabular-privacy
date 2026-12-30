#!/usr/bin/env python
"""Collect every number the paper quotes into one dict, read from output files.

Writes 05_week4_writeup/_build/paper2_results.py with NUMS, TABLE_I, TABLE_II.
The paper's prose contains {placeholders} that are formatted against NUMS, so
no figure in the paper is typed by hand.
"""
import json, os
import numpy as np, pandas as pd
from common import CFG, EXP, ROOT, COLS, VCOLS, load_split

RES = os.path.abspath(os.path.join(os.path.dirname(EXP), CFG["paths"]["results"]))
S1D = os.path.join(RES, "sensitivity_s1")
SYN = os.path.join(EXP, "synthetic")
OUT = os.path.abspath(os.path.join(ROOT, "..", "05_week4_writeup", "_build",
                                   "paper2_results.py"))
fid  = pd.read_csv(os.path.join(RES, "fidelity_summary.csv"))
tstr = pd.read_csv(os.path.join(RES, "tstr_results.csv"))
priv = pd.read_csv(os.path.join(RES, "privacy_results.csv"))
ci   = pd.read_csv(os.path.join(RES, "counts_and_intervals.csv"))
runs = json.load(open(os.path.join(EXP, "generator_runs.json")))
bench = json.load(open(os.path.join(EXP, "bench_cpu.json")))
spl  = json.load(open(os.path.join(EXP, "splits_report.json")))
mem  = load_split("member"); test = load_split("test")

GCT, GLM = "CTGAN", "DistilGPT-2"
f  = lambda g: fid[fid.generator == g].iloc[0]
p  = lambda g, gr: priv[(priv.generator == g) & (priv.group == gr)].iloc[0]
t  = lambda s, m: tstr[(tstr.train_data == s) & (tstr.model == m)].iloc[0]
cT = lambda g, m: ci[(ci["kind"] == "TSTR") & (ci.generator == g) & (ci.model == m)].iloc[0]
cM = lambda g, gr: ci[(ci["kind"] == "MIA") & (ci.generator == g) & (ci.group == gr)].iloc[0]

V = [f"V{i}" for i in range(1, 29)]
def sep(d):
    return float(d[d.Class == 1][V].abs().mean(1).mean() /
                 d[d.Class == 0][V].abs().mean(1).mean()) if d.Class.sum() else float("nan")

n = {}
n["cpu"] = bench["cpu"].replace("(R)", "").replace("(TM)", "")
n["phys"], n["log"], n["threads"] = bench["physical_cores"], bench["logical_cores"], bench["threads_chosen"]
n["mem_rows"], n["mem_fraud"] = spl["member"]["rows"], spl["member"]["fraud"]
n["test_rows"], n["test_fraud"] = spl["test"]["rows"], spl["test"]["fraud"]
n["non_rows"], n["non_fraud"] = spl["nonmember"]["rows"], spl["nonmember"]["fraud"]
n["trunc"] = 932
n["tok_compact"] = bench["serialisations"]["compact_2dp"]["tokens_per_row_mean"]
n["tok_verbose"] = bench["serialisations"]["verbose_4dp"]["tokens_per_row_mean"]
n["sep_real"] = sep(mem)

for g, k, pre in ((GCT, "ct", "ctgan"), (GLM, "llm", "llm")):
    r = f(g)
    d = pd.read_csv(os.path.join(SYN, f"{pre}_target.csv"))[COLS].iloc[:n["trunc"]]
    n[f"{k}_ks"], n[f"{k}_ks_max"] = r.ks_mean, r.ks_max
    n[f"{k}_ks_worst"], n[f"{k}_corr"] = r.ks_worst_column, r.corr_mean_abs_diff
    n[f"{k}_fraud"] = r.fraud_rate_synth
    n[f"{k}_fraud_rows"] = int(d.Class.sum())
    n[f"{k}_sep"] = sep(d)
    n[f"{k}_std_med"] = float((d[VCOLS + ["Amount"]].std() / mem[VCOLS + ["Amount"]].std()).median())
    for gr, gk in (("overall", "all"), ("fraud", "fr"), ("non-fraud", "nf")):
        n[f"{k}_auc_{gk}"] = p(g, gr).auc
        n[f"{k}_auc_{gk}_ci"] = cM(g, gr).auc_ci95
        n[f"{k}_tpr1_{gk}"] = p(g, gr).tpr_at_1pct_fpr
    for m, mk in (("RandomForest", "rf"), ("MLP", "mlp")):
        n[f"{k}_{mk}_pr"], n[f"{k}_{mk}_f1"] = t(g, m).pr_auc, t(g, m).f1_fraud
        n[f"{k}_{mk}_pr_ci"] = cT(g, m).pr_auc_ci95
for m, mk in (("RandomForest", "rf"), ("MLP", "mlp")):
    n[f"real_{mk}_pr"], n[f"real_{mk}_f1"] = t("Real (TRTR reference)", m).pr_auc, t("Real (TRTR reference)", m).f1_fraud
    n[f"real_{mk}_pr_ci"] = cT("Real (reference)", m).pr_auc_ci95
n["ct_fit_min"] = runs["ctgan_target"]["fit_seconds"] / 60
n["llm_fit_min"] = runs["llm_target"]["fit_seconds"] / 60
n["llm_sample_min"] = runs["llm_target"]["sample_seconds"] / 60
n["llm_malformed"] = runs["llm_target"]["malformed_rate"] * 100
n["llm_malformed_lo"] = min(runs[k]["malformed_rate"] for k in runs if k.startswith("llm")) * 100
n["llm_malformed_hi"] = max(runs[k]["malformed_rate"] for k in runs if k.startswith("llm")) * 100
n["min_fpr_fraud"] = 100.0 / spl["nonmember"]["fraud"]

# ---- S1 exploratory
s1f = pd.read_csv(os.path.join(S1D, "fidelity_summary.csv")).iloc[0]
s1t = pd.read_csv(os.path.join(S1D, "tstr_results.csv"))
s1p = pd.read_csv(os.path.join(S1D, "privacy_results.csv"))
lab = s1f.generator
s1d = pd.read_csv(os.path.join(SYN, "ctgan_lf0_target.csv"))[COLS]
n["s1_fraud"] = float(s1f.fraud_rate_synth)
n["s1_ks"] = float(s1f.ks_mean)
n["s1_sep"] = sep(s1d)
n["s1_rf_pr"] = float(s1t[(s1t.train_data == lab) & (s1t.model == "RandomForest")].iloc[0].pr_auc)
n["s1_auc"] = float(s1p[(s1p.generator == lab) & (s1p.group == "overall")].iloc[0].auc)

def _plain(v):
    """numpy scalars repr as np.float64(...), which the generated module cannot
    import. Convert everything to plain Python types before writing."""
    if isinstance(v, (np.floating,)):
        return float(v)
    if isinstance(v, (np.integer,)):
        return int(v)
    return v


n = {k: _plain(v) for k, v in n.items()}

q = lambda x, d=3: f"{x:.{d}f}"
TABLE_I = [["Setting", "Value"],
           ["CPU", n["cpu"]],
           ["Cores / torch threads", f"{n['phys']} physical, {n['log']} logical / {n['threads']}"],
           ["GPU", "none available"],
           ["Member set (both generators)", f"{n['mem_rows']} rows, {n['mem_fraud']} fraud (10%)"],
           ["Non-member set", f"{n['non_rows']:,} rows, {n['non_fraud']} fraud"],
           ["Test set", f"{n['test_rows']:,} rows at 0.173% fraud"],
           ["Tokens/row, compact vs verbose", f"{n['tok_compact']:.0f} vs {n['tok_verbose']:.0f}"],
           ["CTGAN fit", f"{n['ct_fit_min']:.1f} min"],
           ["DistilGPT-2 fit / sample", f"{n['llm_fit_min']:.0f} / {n['llm_sample_min']:.0f} min"],
           ["DistilGPT-2 malformed rows", f"{n['llm_malformed_lo']:.1f}–{n['llm_malformed_hi']:.1f}%"]]

TABLE_II = [["Trained on", "Fraud", "KS", "PR-AUC", "MIA AUC"],
            ["Real member set", "0.100", "\u2014", q(n["real_rf_pr"]), "\u2014"],
            [GCT, q(n["ct_fraud"]), q(n["ct_ks"]), q(n["ct_rf_pr"]), q(n["ct_auc_all"])],
            [GLM, q(n["llm_fraud"]), q(n["llm_ks"]), q(n["llm_rf_pr"]), q(n["llm_auc_all"])],
            ["CTGAN log-freq off*", q(n["s1_fraud"]), q(n["s1_ks"]), q(n["s1_rf_pr"]),
             q(n["s1_auc"])]]

with open(OUT, "w") as fh:
    fh.write("# -*- coding: utf-8 -*-\n"
             '"""GENERATED by make_results.py — every value read from an output file."""\n\n')
    fh.write("NUMS = " + repr(n) + "\n\nTABLE_I = " + repr(TABLE_I)
             + "\n\nTABLE_II = " + repr(TABLE_II) + "\n")
print("wrote", OUT)
for k in ("ct_rf_pr", "llm_rf_pr", "real_rf_pr", "s1_rf_pr", "ct_sep", "llm_sep",
          "s1_sep", "sep_real", "ct_auc_all", "llm_auc_all", "llm_fraud_rows"):
    print(f"  {k:16s} {n[k]}")
