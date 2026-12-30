#!/usr/bin/env python
"""Tier 2 evaluation (EXPLORATORY, not pre-registered). usage: t2_eval.py <exp>
Implements the analyses fixed in mac_native_runs/tier2/protocol_t2.md. Attack features come
from the tracked evaluate.feats; classifiers, KS, spread ratio and magnitude contrast use the
pre-registered definitions. Writes mac_native_runs/tier2/<exp>/results/*.csv|json|png."""
import glob, json, os, sys, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, yaml
import mac_common as M
sys.path.insert(0, os.path.join(M.REPO, "03_week2_methodology", "code"))
import common; common.SPLITS = M.SPLITS
import evaluate as E
M.set_threads()
from scipy.stats import ks_2samp, spearmanr, binomtest
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, roc_curve, roc_auc_score
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 7, "figure.dpi": 200, "axes.grid": True, "grid.alpha": .3, "font.family": "serif"})

exp = sys.argv[1]
T2 = os.path.join(M.REPO, "mac_native_runs", "tier2"); C = yaml.safe_load(open(os.path.join(T2, "config_t2.yaml")))
T1 = os.path.join(M.REPO, C["tier1_run"], "synthetic"); T1META = os.path.join(M.REPO, C["tier1_run"], "meta")
D = os.path.join(T2, exp); SYN = os.path.join(D, "synthetic"); OUT = os.path.join(D, "results"); os.makedirs(OUT, exist_ok=True)
SPL100 = os.path.join(M.REPO, ".cache", "t2_splits", "shadows100", "03_week2_methodology", "data", "splits")
NJ = M.MAC["threads"]["sklearn_n_jobs"]; B = C["bootstrap"]["resamples"]
member, test, non = M.load_split("member"), M.load_split("test"), M.load_split("nonmember")
Xte, yte = test[M.F].values, test["Class"].values
LABEL = "EXPLORATORY - not part of the original pre-registered design"


def rd(p): return pd.read_csv(p)[M.COLS]
def meta(path):
    return json.load(open(path)) if os.path.exists(path) else {}


def trunc(sets):
    lo = min(len(s) for s in sets.values())
    return {k: v.iloc[:lo] for k, v in sets.items()}, lo


def sep(d):
    V = M.VCOLS
    return (float(d[d.Class == 1][V].abs().mean(1).mean() / d[d.Class == 0][V].abs().mean(1).mean())
            if d.Class.sum() and (d.Class == 0).sum() else np.nan)


def utility(s, train):
    r = {"rows": len(s), "fraud_share": float(s.Class.mean()) if len(s) else np.nan, "fraud_rows": int(s.Class.sum()),
         "ks_mean": float(np.mean([ks_2samp(train[c].values, s[c].values).statistic for c in M.COLS])) if len(s) else np.nan,
         "ks_mean_continuous": float(np.mean([ks_2samp(train[c].values, s[c].values).statistic for c in M.F])) if len(s) else np.nan,
         "spread_ratio": float((s[M.F].std() / train[M.F].std()).median()) if len(s) > 1 else np.nan,
         "magnitude_contrast": sep(s)}
    for mn, mk in (("rf", lambda: RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42, n_jobs=NJ)),
                   ("mlp", lambda: MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=400, random_state=42))):
        if len(s) == 0 or s.Class.nunique() < 2:
            r[f"pr_auc_{mn}"] = np.nan; r[f"f1_{mn}"] = np.nan; continue
        m = mk().fit(s[M.F].values, s.Class.values)
        r[f"pr_auc_{mn}"] = float(average_precision_score(yte, m.predict_proba(Xte)[:, 1]))
        r[f"f1_{mn}"] = float(f1_score(yte, m.predict(Xte), zero_division=0))
    return r


def train_attack(shadows, splits=None):
    Xs, ys = [], []
    for i, ss in shadows:
        for sp, lab in ((f"shadow{i}_member", 1), (f"shadow{i}_nonmember", 0)):
            Fx = E.feats(M.load_split(sp, splits), ss); Xs.append(Fx); ys.append(np.full(len(Fx), lab))
    return LogisticRegression(max_iter=1000).fit(np.vstack(Xs), np.concatenate(ys))


def attack(atk, st, mem=None, nonm=None, boot=0):
    mem = member if mem is None else mem; nonm = non if nonm is None else nonm
    sm = atk.predict_proba(E.feats(mem, st))[:, 1]; sn = atk.predict_proba(E.feats(nonm, st))[:, 1]
    gm, gn = mem.Class.values, nonm.Class.values
    rng = np.random.default_rng(C["bootstrap"]["seed"]); out = {}
    for g, mm, mn in (("overall", np.ones(len(gm), bool), np.ones(len(gn), bool)), ("nonfraud", gm == 0, gn == 0), ("fraud", gm == 1, gn == 1)):
        a, b = sm[mm], sn[mn]; y = np.r_[np.ones(len(a)), np.zeros(len(b))]; s = np.r_[a, b]
        fpr, tpr, _ = roc_curve(y, s); res = 0.001 >= 1.0 / len(b)
        out[f"auc_{g}"] = float(roc_auc_score(y, s)); out[f"tpr1_{g}"] = float(np.interp(0.01, fpr, tpr))
        out[f"tpr01_{g}"] = float(np.interp(0.001, fpr, tpr)) if res else "not resolvable"
        out[f"_roc_{g}"] = (fpr, tpr)
        if boot:
            ba = [roc_auc_score(np.r_[np.ones(len(a)), np.zeros(len(b))], np.r_[a[rng.choice(len(a), len(a))], b[rng.choice(len(b), len(b))]])
                  for _ in range(boot)]
            out[f"auc_{g}_lo"], out[f"auc_{g}_hi"] = float(np.percentile(ba, 2.5)), float(np.percentile(ba, 97.5))
    return out


clean = lambda d: {k: v for k, v in d.items() if not k.startswith("_")}


def summary(df, by, metrics):
    rows = []
    for key, g in df.groupby(by):
        for m in metrics:
            v = pd.to_numeric(g[m], errors="coerce")
            rows.append({by: key, "metric": m, "n": int(v.notna().sum()), "mean": v.mean(), "sd": v.std(ddof=1), "min": v.min(), "max": v.max()})
    return pd.DataFrame(rows)


MET = ["pr_auc_rf", "pr_auc_mlp", "f1_rf", "fraud_share", "ks_mean", "spread_ratio", "magnitude_contrast",
       "malformed_rate", "auc_overall", "auc_fraud", "auc_nonfraud", "tpr1_overall"]
N = M.CFG["sampling"]["n_synthetic"]
verdict = {"label": LABEL}

if exp == "t21":
    seeds = [C["t2_1_seeds"]["tier1_seed"]] + C["t2_1_seeds"]["new_seeds"]; rows = []
    for s in seeds:
        src = {f: rd(os.path.join(T1 if s == 42 else SYN, f"{f}_target.csv" if s == 42 else f"{f}_target_seed{s}.csv")) for f in ("ctgan", "llm")}
        mal = meta(os.path.join(T1META if s == 42 else os.path.join(D, "meta"), "llm_target.json" if s == 42 else f"llm_target_seed{s}.json")).get("malformed_rate", np.nan)
        for f in ("ctgan", "llm"):
            for i in (0, 1): src[f"{f}_sh{i}"] = rd(os.path.join(T1, f"{f}_shadow{i}.csv"))
        src, n = trunc(src)
        for f in ("ctgan", "llm"):
            atk = train_attack([(0, src[f"{f}_sh0"]), (1, src[f"{f}_sh1"])])
            r = {"family": f, "seed": s, "rows_after_D2": n, **utility(src[f], member),
                 "malformed_rate": mal if f == "llm" else 0.0, **clean(attack(atk, src[f]))}
            rows.append(r); print(f"T2.1 {f:5s} seed {s:2d} rows {n} PR-AUC RF {r['pr_auc_rf']:.4f} MLP {r['pr_auc_mlp']:.4f} AUC {r['auc_overall']:.3f}", flush=True)
    d = pd.DataFrame(rows); d.to_csv(os.path.join(OUT, "t21_per_seed.csv"), index=False)
    summary(d, "family", MET).to_csv(os.path.join(OUT, "t21_summary.csv"), index=False)
    for m in ("pr_auc_rf", "pr_auc_mlp"):
        p = d.pivot(index="seed", columns="family", values=m); w = int((p.llm > p.ctgan).sum())
        verdict[f"{m}_llm_beats_ctgan_seeds"] = w; verdict[f"{m}_n_seeds"] = int(len(p))
        verdict[f"{m}_sign_test_p_two_sided"] = float(binomtest(w, len(p)).pvalue)
        verdict[f"{m}_ordering_holds_all_seeds"] = bool(w == len(p))
    band = C["t2_1_seeds"]["near_chance_band"]
    verdict["attack_auc_all_seeds_in_band"] = bool(d.auc_overall.between(*band).all()); verdict["band"] = band
    fig, ax = plt.subplots(1, 3, figsize=(6.8, 2.1))
    for k, (m, lab) in enumerate((("pr_auc_rf", "PR-AUC (RF)"), ("pr_auc_mlp", "PR-AUC (MLP)"), ("auc_overall", "attack AUC"))):
        for j, f in enumerate(("ctgan", "llm")):
            v = d[d.family == f][m].astype(float)
            ax[k].scatter(np.full(len(v), j) + np.linspace(-.15, .15, len(v)), v, s=8)
            ax[k].errorbar(j + .32, v.mean(), yerr=v.std(ddof=1), fmt="k_", capsize=3)
        ax[k].set_xticks([0, 1]); ax[k].set_xticklabels(["CTGAN", "DistilGPT-2"]); ax[k].set_title(lab, fontsize=7)
    ax[2].axhline(.5, ls="--", c="k", lw=.8); fig.suptitle(f"T2.1 ({LABEL}): 11 seeds, mean ± SD", fontsize=6)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "t21_seeds.png")); plt.close(fig)

elif exp == "t22":
    c = C["t2_2_shadows"]; rows = []; excl = {}; curves = {}
    for f in ("ctgan", "llm"):
        sh = {}
        for i in range(c["n_shadows"]):
            p = os.path.join(T1 if i < 2 else SYN, f"{f}_shadow{i}.csv")
            if os.path.exists(p): sh[i] = rd(p)
        bad = [i for i, s in sh.items() if len(s) < c["min_valid_rows"]] + [i for i in range(c["n_shadows"]) if i not in sh]
        excl[f] = sorted(bad); keep = {i: s for i, s in sh.items() if i not in bad}
        tg = rd(os.path.join(T1, f"{f}_target.csv"))
        allsets, n = trunc({"target": tg, **{f"sh{i}": s for i, s in keep.items()}})
        for k in c["k_values"]:
            ids = [i for i in range(k) if i in keep]
            atk = train_attack([(i, allsets[f"sh{i}"]) for i in ids], SPL100)
            r = attack(atk, allsets["target"], boot=B); curves[(f, k)] = r["_roc_overall"]
            rows.append({"family": f, "k_requested": k, "k_used": len(ids), "rows_after_trunc": n, **clean(r)})
            print(f"T2.2 {f:5s} k={k:3d} (used {len(ids)}) AUC {r['auc_overall']:.3f} [{r['auc_overall_lo']:.3f},{r['auc_overall_hi']:.3f}] TPR@0.1% {r['tpr01_overall']}", flush=True)
        # secondary: 2- and 100-shadow attacks on every T2.1 target of this family
        a2 = train_attack([(i, allsets[f"sh{i}"]) for i in range(2) if i in keep], SPL100)
        a100 = train_attack([(i, allsets[f"sh{i}"]) for i in keep], SPL100)
        for s in [42] + C["t2_1_seeds"]["new_seeds"]:
            p = os.path.join(T1, f"{f}_target.csv") if s == 42 else os.path.join(T2, "t21", "synthetic", f"{f}_target_seed{s}.csv")
            if not os.path.exists(p): continue
            st = rd(p).iloc[:n]
            rows.append({"family": f, "k_requested": "2_vs_100_on_seed", "seed": s, "rows_after_trunc": len(st),
                         "auc_overall_k2": attack(a2, st)["auc_overall"], "auc_overall_k100": attack(a100, st)["auc_overall"]})
    d = pd.DataFrame(rows); d.to_csv(os.path.join(OUT, "t22_shadows.csv"), index=False); verdict["excluded_shadows"] = excl
    main = d[d.k_requested.apply(lambda x: isinstance(x, (int, np.integer)))]
    for f in ("ctgan", "llm"):
        g = main[main.family == f].set_index("k_requested")
        lo100, hi2 = g.loc[100, "auc_overall_lo"], g.loc[2, "auc_overall_hi"]
        t01 = g.loc[100, "tpr01_overall"]
        verdict[f"{f}_k100_interval_above_k2"] = bool(lo100 > hi2)
        verdict[f"{f}_k100_tpr01_overall"] = t01
        verdict[f"{f}_artefact"] = bool(lo100 > hi2 or (isinstance(t01, float) and t01 >= c["artefact_tpr01_threshold"]))
    verdict["near_chance_is_two_shadow_artefact"] = bool(verdict["ctgan_artefact"] or verdict["llm_artefact"])
    fig, ax = plt.subplots(1, 2, figsize=(6.8, 2.2))
    for f, col in (("ctgan", "C0"), ("llm", "C1")):
        g = main[main.family == f]
        ax[0].errorbar(g.k_requested.astype(int), g.auc_overall, yerr=[g.auc_overall - g.auc_overall_lo, g.auc_overall_hi - g.auc_overall],
                       fmt="o-", ms=3, capsize=2, c=col, label="CTGAN" if f == "ctgan" else "DistilGPT-2")
        ax[1].plot(g.k_requested.astype(int), g.tpr1_overall, "o-", ms=3, c=col)
    for a_ in ax: a_.set_xscale("log"); a_.set_xlabel("shadow generators")
    ax[0].axhline(.5, ls="--", c="k", lw=.8); ax[0].set_title("attack AUC (overall, 95% CI)", fontsize=7); ax[0].legend(fontsize=6)
    ax[1].axhline(.01, ls="--", c="k", lw=.8); ax[1].set_title("TPR at 1% FPR (overall)", fontsize=7)
    fig.suptitle(f"T2.2 ({LABEL})", fontsize=6); fig.tight_layout(); fig.savefig(os.path.join(OUT, "t22_shadow_count.png")); plt.close(fig)

elif exp == "t23":
    c = C["t2_3_budget"]; rows = []
    for s in c["target_seeds"]:
        for e in c["sample_at_epochs"]:
            src = {"target": rd(os.path.join(SYN, f"llm_target_seed{s}_ep{e}.csv")),
                   "sh0": rd(os.path.join(SYN, f"llm_shadow0_ep{e}.csv")), "sh1": rd(os.path.join(SYN, f"llm_shadow1_ep{e}.csv"))}
            src, n = trunc(src); m = meta(os.path.join(D, "meta", f"llm_target_seed{s}_ep{e}.json"))
            atk = train_attack([(0, src["sh0"]), (1, src["sh1"])])
            r = {"seed": s, "epochs": e, "rows_after_D2": n, "train_loss": m.get("mean_train_loss_last_epoch"),
                 "malformed_rate": m.get("malformed_rate"), **utility(src["target"], member), **clean(attack(atk, src["target"], boot=B))}
            rows.append(r); print(f"T2.3 seed {s:2d} ep {e:2d} spread {r['spread_ratio']:.3f} KS {r['ks_mean']:.3f} MLP {r['pr_auc_mlp']:.3f} AUC {r['auc_overall']:.3f}", flush=True)
    d = pd.DataFrame(rows); d.to_csv(os.path.join(OUT, "t23_budget.csv"), index=False)
    d["one_minus_ks"] = 1 - d.ks_mean
    for x in ("spread_ratio", "one_minus_ks", "pr_auc_mlp", "pr_auc_rf"):
        rho, p = spearmanr(d[x], d.auc_overall, nan_policy="omit"); verdict[f"spearman_{x}_vs_auc"] = {"rho": float(rho), "p": float(p)}
    diff = {int(s): float(g.set_index("epochs").auc_overall[64] - g.set_index("epochs").auc_overall[8]) for s, g in d.groupby("seed")}
    verdict["auc64_minus_auc8_per_seed"] = diff
    r_ = verdict["spearman_spread_ratio_vs_auc"]
    verdict["learns_more_leaks_more"] = ("supported" if r_["rho"] > 0 and r_["p"] < 0.05 and all(v > 0 for v in diff.values())
                                         else "contradicted" if r_["rho"] < 0 and r_["p"] < 0.05 else "not established")
    verdict["note"] = "12 points are not independent (shared shadows and training runs): p values are descriptive"
    fig, ax = plt.subplots(1, 4, figsize=(6.8, 1.9))
    for s, g in d.groupby("seed"):
        for a_, m in zip(ax, ("spread_ratio", "malformed_rate", "pr_auc_mlp", "auc_overall")):
            a_.plot(g.epochs, g[m].astype(float), "o-", ms=3, label=f"seed {s}")
    for a_, t in zip(ax, ("spread ratio", "malformed rate", "PR-AUC (MLP)", "attack AUC")):
        a_.set_xscale("log", base=2); a_.set_xticks(c["sample_at_epochs"]); a_.set_xticklabels(c["sample_at_epochs"]); a_.set_title(t, fontsize=7)
    ax[0].legend(fontsize=5); fig.suptitle(f"T2.3 ({LABEL}; separate from the 8-epoch run)", fontsize=6)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "t23_budget.png")); plt.close(fig)
    f2, a2 = plt.subplots(figsize=(3.4, 2.4))
    sc = a2.scatter(d.spread_ratio, d.auc_overall, c=np.log2(d.epochs), cmap="viridis", s=14)
    a2.set_xlabel("spread ratio (fidelity)"); a2.set_ylabel("attack AUC"); plt.colorbar(sc, label="log2 epochs")
    a2.set_title(f"T2.3: Spearman rho = {r_['rho']:.2f} (p = {r_['p']:.3f})", fontsize=7)
    f2.tight_layout(); f2.savefig(os.path.join(OUT, "t23_fidelity_vs_auc.png")); plt.close(f2)

elif exp == "t24":
    c = C["t2_4_pretraining"]; rows = []
    for s in c["seeds"]:
        pre_p = os.path.join(T1, "llm_target.csv") if s == 42 else os.path.join(T2, "t21", "synthetic", f"llm_target_seed{s}.csv")
        pre_m = meta(os.path.join(T1META, "llm_target.json") if s == 42 else os.path.join(T2, "t21", "meta", f"llm_target_seed{s}.json"))
        src, n = trunc({"pretrained": rd(pre_p), "random": rd(os.path.join(SYN, f"llmrand_target_seed{s}.csv"))})
        for k, mm in (("pretrained", pre_m), ("random", meta(os.path.join(D, "meta", f"llmrand_target_seed{s}.json")))):
            r = {"init": k, "seed": s, "rows_after_D2": n, "rows_valid_before_D2": mm.get("rows_out"),
                 "malformed_rate": mm.get("malformed_rate"), "train_loss_last_epoch": mm.get("mean_train_loss_last_epoch"), **utility(src[k], member)}
            rows.append(r); print(f"T2.4 {k:10s} seed {s:2d} rows {n} malformed {r['malformed_rate']} PR-AUC RF {r['pr_auc_rf']}", flush=True)
    rs = {k: rd(os.path.join(SYN, f"{k}.csv")) for k in ("llmrand_target_seed42", "llmrand_shadow0", "llmrand_shadow1")}
    rs, n = trunc(rs)
    if n > 5:
        atk = train_attack([(0, rs["llmrand_shadow0"]), (1, rs["llmrand_shadow1"])])
        rows.append({"init": "random", "seed": 42, "attack_rows": n, **clean(attack(atk, rs["llmrand_target_seed42"], boot=B))})
    else:
        rows.append({"init": "random", "seed": 42, "attack_rows": n, "note": "too few valid rows for the attack"})
    d = pd.DataFrame(rows); d.to_csv(os.path.join(OUT, "t24_pretraining.csv"), index=False)
    u = d[d.pr_auc_rf.notna()] if "pr_auc_rf" in d else d
    piv = u.pivot_table(index="seed", columns="init", values=["pr_auc_rf", "malformed_rate"])
    verdict["pretrained_higher_prauc_and_lower_malformed_all_seeds"] = bool(((piv["pr_auc_rf"]["pretrained"] > piv["pr_auc_rf"]["random"]) &
                                                                            (piv["malformed_rate"]["pretrained"] < piv["malformed_rate"]["random"])).all())
    verdict["random_higher_prauc_all_seeds"] = bool((piv["pr_auc_rf"]["random"] > piv["pr_auc_rf"]["pretrained"]).all())
    verdict["reading"] = ("pretraining helps" if verdict["pretrained_higher_prauc_and_lower_malformed_all_seeds"]
                          else "random init at least as good" if verdict["random_higher_prauc_all_seeds"] else "mixed")

elif exp == "t25":
    c = C["t2_5_decimals"]; rows = []
    floor = {dp: float(np.mean([ks_2samp(member[k].values, member[k].round(dp).values).statistic for k in M.COLS])) for dp in (2, 3, 4)}
    for s in c["seeds"]:
        p2 = os.path.join(T1, "llm_target.csv") if s == 42 else os.path.join(T2, "t21", "synthetic", f"llm_target_seed{s}.csv")
        m2 = meta(os.path.join(T1META, "llm_target.json") if s == 42 else os.path.join(T2, "t21", "meta", f"llm_target_seed{s}.json"))
        src = {2: rd(p2), **{dp: rd(os.path.join(SYN, f"llm_dp{dp}_target_seed{s}.csv")) for dp in c["decimals"]}}
        mm = {2: m2, **{dp: meta(os.path.join(D, "meta", f"llm_dp{dp}_target_seed{s}.json")) for dp in c["decimals"]}}
        src, n = trunc(src)
        for dp in (2,) + tuple(c["decimals"]):
            r = {"decimals": dp, "seed": s, "rows_after_D2": n, "quantisation_floor_ks": floor[dp],
                 "malformed_rate": mm[dp].get("malformed_rate"), "tokens_per_epoch": mm[dp].get("tokens_per_epoch"),
                 "fit_seconds": mm[dp].get("fit_seconds"), "sample_seconds": mm[dp].get("sample_seconds"), **utility(src[dp], member)}
            rows.append(r); print(f"T2.5 dp {dp} seed {s:2d} KS {r['ks_mean']:.4f} floor {floor[dp]:.4f} malformed {r['malformed_rate']}", flush=True)
    d = pd.DataFrame(rows); d.to_csv(os.path.join(OUT, "t25_decimals.csv"), index=False)
    ks = d.pivot(index="seed", columns="decimals", values="ks_mean")
    verdict["share_of_2dp_ks_removed_by_4dp_mean"] = float(((ks[2] - ks[4]) / ks[2]).mean())
    verdict["floor_share_of_2dp_ks_mean"] = float((floor[2] / ks[2]).mean()); verdict["quantisation_floor_ks"] = floor
    summary(d, "decimals", ["ks_mean", "ks_mean_continuous", "pr_auc_rf", "pr_auc_mlp", "malformed_rate", "fraud_share", "spread_ratio",
                            "tokens_per_epoch", "fit_seconds", "sample_seconds"]).to_csv(os.path.join(OUT, "t25_summary.csv"), index=False)

elif exp == "t26":
    c = C["t2_6_member_size"]; rows = []
    for size in c["sizes"]:
        sd = os.path.join(M.REPO, ".cache", "t2_splits", f"size{size}"); mem_s = M.load_split("member", sd)
        src = {f"{f}_{st}": rd(os.path.join(SYN, f"{f}_{st}_m{size}.csv")) for f in ("ctgan", "llm") for st in ("target", "shadow0", "shadow1")}
        src, n = trunc(src)
        for f in ("ctgan", "llm"):
            atk = train_attack([(0, src[f"{f}_shadow0"]), (1, src[f"{f}_shadow1"])], sd)
            mm = meta(os.path.join(D, "meta", f"{f}_target_m{size}.json"))
            r = {"family": f, "member_rows": size, "member_fraud_share": float(mem_s.Class.mean()), "rows_after_D2": n,
                 "malformed_rate": mm.get("malformed_rate", 0.0), "fit_seconds": mm.get("fit_seconds"),
                 **utility(src[f"{f}_target"], mem_s), **clean(attack(atk, src[f"{f}_target"], mem_s, M.load_split("nonmember", sd), boot=B))}
            rows.append(r); print(f"T2.6 {f:5s} size {size} rows {n} PR-AUC RF {r['pr_auc_rf']:.4f} AUC {r['auc_overall']:.3f}", flush=True)
        rows.append({"family": "real (TRTR)", "member_rows": size, "member_fraud_share": float(mem_s.Class.mean()), **utility(mem_s, mem_s)})
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "t26_member_size.csv"), index=False)

elif exp == "t27":
    rows = []
    for eps in yaml.safe_load(open(os.path.join(T2, "config_t2.yaml")))["t2_7_dp"]["target_epsilons"]:
        tag = f"eps{int(eps)}"
        st = {k: os.path.join(SYN, f"llm_dp_{tag}_{k}.csv") for k in ("target", "shadow0", "shadow1")}
        if not all(os.path.exists(p) for p in st.values()):
            rows.append({"target_epsilon": eps, "note": "not all three DP models finished"}); continue
        src, n = trunc({k: rd(p) for k, p in st.items()}); mm = meta(os.path.join(D, "meta", f"llm_dp_{tag}_target.json"))
        r = {"target_epsilon": eps, "epsilon_spent": mm.get("epsilon_spent"), "delta": mm.get("delta"),
             "noise_multiplier": mm.get("noise_multiplier"), "max_grad_norm": mm.get("max_grad_norm"),
             "rows_after_D2": n, "rows_valid_before_D2": mm.get("rows_out"), "malformed_rate": mm.get("malformed_rate")}
        if n > 5:
            r.update(utility(src["target"], member))
            atk = train_attack([(0, src["shadow0"]), (1, src["shadow1"])]); r.update(clean(attack(atk, src["target"], boot=B)))
        else:
            r["note"] = "too few valid rows for utility/attack"
        rows.append(r); print("T2.7", {k: r.get(k) for k in ("target_epsilon", "epsilon_spent", "rows_after_D2", "pr_auc_rf", "auc_overall")}, flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "t27_dp.csv"), index=False)
    verdict["note"] = "epsilon and utility are reported together in t27_dp.csv; non-DP reference = Tier 1 / T2.1 seed 42"

json.dump(verdict, open(os.path.join(OUT, f"{exp}_verdict.json"), "w"), indent=2, default=str)
print(json.dumps(verdict, indent=2, default=str))
