#!/usr/bin/env python
"""Tables and plots for a Mac-native run: headline numbers (make_results.py formulas) side by side
with Linux (05_week4_writeup/_build/paper2_results.py NUMS, read-only) and Stage A
(mac_runs/stage_a/compare_to_linux.csv, column 'mac').  usage: compare_mac.py <run_dir>
Writes <run>/generator_runs.json, <run>/compare_linux_stageA.csv and <run>/figures/fig_compare.png."""
import ast, glob, json, os, re, sys
import numpy as np, pandas as pd
import mac_common as M

RUN = os.path.abspath(sys.argv[1]); RES = os.path.join(RUN, "results"); SYN = os.path.join(RUN, "synthetic")
V, COLS = M.VCOLS, M.COLS
meta = {os.path.basename(p)[:-5]: json.load(open(p)) for p in sorted(glob.glob(os.path.join(RUN, "meta", "*.json")))}
json.dump(meta, open(os.path.join(RUN, "generator_runs.json"), "w"), indent=2)
LIN = ast.literal_eval(re.search(r"NUMS = (\{.*?\})\n", open(os.path.join(M.REPO, "05_week4_writeup", "_build", "paper2_results.py")).read(), re.S).group(1))
SA = pd.read_csv(os.path.join(M.REPO, "mac_runs", "stage_a", "compare_to_linux.csv")).set_index("metric")["mac"].to_dict()

fid = pd.read_csv(os.path.join(RES, "fidelity_summary.csv")); tstr = pd.read_csv(os.path.join(RES, "tstr_results.csv"))
priv = pd.read_csv(os.path.join(RES, "privacy_results.csv")); ci = pd.read_csv(os.path.join(RES, "counts_and_intervals.csv"))
S1D = os.path.join(RES, "sensitivity_s1")
s1f = pd.read_csv(os.path.join(S1D, "fidelity_summary.csv")).iloc[0]
s1t = pd.read_csv(os.path.join(S1D, "tstr_results.csv")); s1p = pd.read_csv(os.path.join(S1D, "privacy_results.csv"))
mem = M.load_split("member")
trunc, counts = M.equal_count(SYN, [f"{p}_{r}" for p in ("ctgan", "llm") for r in ("target", "shadow0", "shadow1")])


def sep(d):
    return float(d[d.Class == 1][V].abs().mean(1).mean() / d[d.Class == 0][V].abs().mean(1).mean()) if d.Class.sum() else np.nan


f = lambda g: fid[fid.generator == g].iloc[0]
p = lambda g, gr: priv[(priv.generator == g) & (priv.group == gr)].iloc[0]
t = lambda s, m: tstr[(tstr.train_data == s) & (tstr.model == m)].iloc[0]
cT = lambda g, m: ci[(ci["kind"] == "TSTR") & (ci.generator == g) & (ci.model == m)].iloc[0]
cM = lambda g, gr: ci[(ci["kind"] == "MIA") & (ci.generator == g) & (ci.group == gr)].iloc[0]
X = {"trunc": trunc, "sep_real": sep(mem)}
for g, k, pre in (("CTGAN", "ct", "ctgan"), ("DistilGPT-2", "llm", "llm")):
    r = f(g); d = pd.read_csv(os.path.join(SYN, f"{pre}_target.csv"))[COLS].iloc[:trunc]
    X.update({f"{k}_ks": r.ks_mean, f"{k}_ks_max": r.ks_max, f"{k}_ks_worst": r.ks_worst_column, f"{k}_corr": r.corr_mean_abs_diff,
              f"{k}_fraud": r.fraud_rate_synth, f"{k}_fraud_rows": int(d.Class.sum()), f"{k}_sep": sep(d),
              f"{k}_std_med": float((d[M.F].std() / mem[M.F].std()).median())})
    for gr, gk in (("overall", "all"), ("fraud", "fr"), ("non-fraud", "nf")):
        X[f"{k}_auc_{gk}"], X[f"{k}_auc_{gk}_ci"], X[f"{k}_tpr1_{gk}"] = p(g, gr).auc, cM(g, gr).auc_ci95, p(g, gr).tpr_at_1pct_fpr
    for m, mk in (("RandomForest", "rf"), ("MLP", "mlp")):
        X[f"{k}_{mk}_pr"], X[f"{k}_{mk}_f1"], X[f"{k}_{mk}_pr_ci"] = t(g, m).pr_auc, t(g, m).f1_fraud, cT(g, m).pr_auc_ci95
for m, mk in (("RandomForest", "rf"), ("MLP", "mlp")):
    X[f"real_{mk}_pr"], X[f"real_{mk}_f1"] = t("Real (TRTR reference)", m).pr_auc, t("Real (TRTR reference)", m).f1_fraud
    X[f"real_{mk}_pr_ci"] = cT("Real (reference)", m).pr_auc_ci95
X["ct_fit_min"] = meta["ctgan_target"]["fit_seconds"] / 60
X["llm_fit_min"] = meta["llm_target"]["fit_seconds"] / 60
X["llm_sample_min"] = meta["llm_target"]["sample_seconds"] / 60
lk = [k for k in meta if k.startswith("llm_")]
X["llm_malformed"] = meta["llm_target"]["malformed_rate"] * 100
X["llm_malformed_lo"] = min(meta[k]["malformed_rate"] for k in lk) * 100
X["llm_malformed_hi"] = max(meta[k]["malformed_rate"] for k in lk) * 100
lab = s1f.generator; s1d = pd.read_csv(os.path.join(SYN, "ctgan_lf0_target.csv"))[COLS]
X.update({"s1_fraud": float(s1f.fraud_rate_synth), "s1_ks": float(s1f.ks_mean), "s1_sep": sep(s1d),
          "s1_rf_pr": float(s1t[(s1t.train_data == lab) & (s1t.model == "RandomForest")].iloc[0].pr_auc),
          "s1_auc": float(s1p[(s1p.generator == lab) & (s1p.group == "overall")].iloc[0].auc)})
rows = []
num = lambda v: isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool)
for k, lv in LIN.items():
    if k in X:
        mv, sv = X[k], SA.get(k)
        try: sv = float(sv)
        except (TypeError, ValueError): pass
        rows.append({"metric": k, "linux": lv, "stage_a": sv, "native": mv,
                     "native_minus_linux": (mv - lv) if num(mv) and num(lv) else "",
                     "native_minus_stage_a": (mv - sv) if num(mv) and num(sv) else ""})
mem_lin = pd.read_csv(os.path.join(M.REPO, "04_week3_evaluation", "results", "memorisation_check.csv")).set_index("generator")
mem_sa = pd.read_csv(os.path.join(M.REPO, "mac_runs", "stage_a", "04_week3_evaluation", "results", "memorisation_check.csv")).set_index("generator")
mem_n = pd.read_csv(os.path.join(RES, "memorisation_check.csv")).set_index("generator")
from scipy.stats import binomtest
for g in ("DistilGPT-2", "CTGAN"):
    for c in ("synthetic_fraud_rows", "median_ratio_member_over_nonmember", "closer_to_member_than_nonmember", "below_member_to_member_floor"):
        rows.append({"metric": f"mem.{g}.{c}", "linux": mem_lin.loc[g, c], "stage_a": mem_sa.loc[g, c], "native": mem_n.loc[g, c],
                     "native_minus_linux": mem_n.loc[g, c] - mem_lin.loc[g, c], "native_minus_stage_a": mem_n.loc[g, c] - mem_sa.loc[g, c]})
    pv = [binomtest(int(d.loc[g, "closer_to_member_than_nonmember"]), int(d.loc[g, "synthetic_fraud_rows"])).pvalue for d in (mem_lin, mem_sa, mem_n)]
    rows.append({"metric": f"mem.{g}.binom_p_two_sided", "linux": pv[0], "stage_a": pv[1], "native": pv[2],
                 "native_minus_linux": pv[2] - pv[0], "native_minus_stage_a": pv[2] - pv[1]})
out = pd.DataFrame(rows); out.to_csv(os.path.join(RUN, "compare_linux_stageA.csv"), index=False)
print(out.to_string(max_colwidth=32))

import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
keys = ["real_rf_pr", "llm_rf_pr", "ct_rf_pr", "llm_mlp_pr", "ct_mlp_pr", "llm_auc_all", "ct_auc_all", "llm_fraud", "ct_fraud", "llm_std_med"]
d = out.set_index("metric").loc[keys, ["linux", "stage_a", "native"]].astype(float)
ax = d.plot(kind="bar", figsize=(6.8, 2.4), width=.75); ax.set_ylabel("value"); ax.legend(fontsize=6, frameon=False)
ax.set_title("Headline numbers: Linux vs Mac Stage A vs Mac native", fontsize=7)
ax.set_xticklabels(keys, rotation=30, fontsize=6, ha="right"); plt.tight_layout()
os.makedirs(os.path.join(RUN, "figures"), exist_ok=True); plt.savefig(os.path.join(RUN, "figures", "fig_compare.png"), dpi=200)
print("wrote", os.path.join(RUN, "compare_linux_stageA.csv"))
