#!/usr/bin/env python
"""Tier 2 job runner (EXPLORATORY). usage: t2_driver.py <exp> [--dry-run] [--range=LO-HI  (t22 only: shadow indices)]
exp: t21 | t22 | t23 | t24 | t25 | t26     (T2.7 has its own script, t2_dp.py)
Builds the job list fixed by config_t2.yaml, runs it with at most config_mac.yaml
concurrency.max_parallel_jobs subprocesses (generators_mac.py CLI). Each worker slot has ONE
checkpoint file (.cache/mac_ckpt/<exp>_slot<k>.pt) overwritten in place. Finished jobs are
skipped. Before each job: disk check (stop below min_free_gb) and thermal check (wait while macOS
reports a thermal warning). Outputs: mac_native_runs/tier2/<exp>/{synthetic,meta,logs}.
"""
import json, os, queue, subprocess, sys, threading, time
import yaml
import mac_common as M

exp = sys.argv[1]; dry = "--dry-run" in sys.argv
T2 = os.path.join(M.REPO, "mac_native_runs", "tier2")
C = yaml.safe_load(open(os.path.join(T2, "config_t2.yaml")))
OUT = os.path.join(T2, exp); os.makedirs(os.path.join(OUT, "logs"), exist_ok=True)
SPL100 = os.path.join(M.REPO, ".cache", "t2_splits", "shadows100", "03_week2_methodology", "data", "splits")
GEN = os.path.join(os.path.dirname(os.path.abspath(__file__)), "generators_mac.py")


def J(family, stage, split, seed, **kw):
    a = [GEN, OUT, stage, split, "--family", family, "--seed", str(seed)]
    for k, v in kw.items():
        a += [f"--{k.replace('_', '-')}", str(v)]
    return {"stage": stage, "family": family, "args": a,
            "done": lambda st=stage, sa=kw.get("sample_at"): all(
                os.path.exists(os.path.join(OUT, "synthetic", f"{st}_ep{e}.csv" if sa else f"{st}.csv"))
                for e in (str(sa).split(",") if sa else [0]))}


jobs = []
if exp == "t21":
    for fam in ("ctgan", "llm"):
        for s in C["t2_1_seeds"]["new_seeds"]:
            jobs.append(J(fam, f"{fam}_target_seed{s}", "member", s))
elif exp == "t22":
    rng_arg = next((x.split("=")[1] for x in sys.argv if x.startswith("--range=")), f"2-{C['t2_2_shadows']['n_shadows'] - 1}")
    lo, hi = map(int, rng_arg.split("-"))           # execution order only (COMPUTE_PLAN): results unchanged
    for i in range(max(2, lo), min(hi, C["t2_2_shadows"]["n_shadows"] - 1) + 1):
        for fam in ("llm", "ctgan"):
            jobs.append(J(fam, f"{fam}_shadow{i}", f"shadow{i}_member", 42, splits=SPL100))
elif exp == "t23":
    c = C["t2_3_budget"]; sa = ",".join(map(str, c["sample_at_epochs"]))
    for st, sp, s in [("llm_shadow0", "shadow0_member", 42), ("llm_shadow1", "shadow1_member", 42)] + \
                     [(f"llm_target_seed{s}", "member", s) for s in c["target_seeds"]]:
        jobs.append(J("llm", st, sp, s, epochs=c["max_epochs"], sample_at=sa))
elif exp == "t24":
    c = C["t2_4_pretraining"]
    for s in c["seeds"]:
        jobs.append(J("llm", f"llmrand_target_seed{s}", "member", s, init="random"))
    for i in (0, 1):
        jobs.append(J("llm", f"llmrand_shadow{i}", f"shadow{i}_member", c["random_init_shadows_seed"], init="random"))
elif exp == "t25":
    c = C["t2_5_decimals"]
    for d in c["decimals"]:
        for s in c["seeds"]:
            cap = c["caps"][d]
            jobs.append(J("llm", f"llm_dp{d}_target_seed{s}", "member", s, dp=d,
                          max_new_tokens=cap["max_new_tokens"], max_length=cap["max_length"]))
elif exp == "t26":
    c = C["t2_6_member_size"]
    for size in c["sizes"]:
        sd = os.path.join(M.REPO, ".cache", "t2_splits", f"size{size}")
        for fam in ("llm", "ctgan"):
            for st, sp in (("target", "member"), ("shadow0", "shadow0_member"), ("shadow1", "shadow1_member")):
                jobs.append(J(fam, f"{fam}_{st}_m{size}", sp, c["seed"], splits=sd, n=size))
else:
    raise SystemExit(f"unknown experiment {exp}")

todo = [j for j in jobs if not j["done"]()]
M.log(f"{exp}: {len(jobs)} jobs, {len(jobs) - len(todo)} already done, {len(todo)} to run")
if dry:
    for j in todo: print(" ".join(j["args"][1:]))
    sys.exit(0)

q = queue.Queue()
for j in todo: q.put(j)
fails, lock = [], threading.Lock()


def guard():
    while True:
        free = int(subprocess.run(["/bin/df", "-k", M.REPO], capture_output=True, text=True).stdout.split("\n")[1].split()[3]) // 1048576
        if free < M.MAC["disk"]["min_free_gb"]:
            raise SystemExit(f"free disk {free} GB below {M.MAC['disk']['min_free_gb']} GB: stopping")
        th = subprocess.run(["pmset", "-g", "therm"], capture_output=True, text=True).stdout
        if "No thermal warning level has been recorded" in th or "warning level" not in th.lower():
            return free
        M.log(f"thermal warning reported, pausing 120 s: {th.strip().splitlines()[0]}"); time.sleep(120)


def worker(slot):
    while True:
        try:
            j = q.get_nowait()
        except queue.Empty:
            return
        free = guard()
        args = [sys.executable, "-u"] + j["args"] + (["--run-id", f"{exp}_slot{slot}"] if j["family"] == "llm" else [])
        t0 = time.time(); M.log(f"[slot {slot}] start {j['stage']} (disk free {free} GB)")
        with open(os.path.join(OUT, "logs", f"{j['stage']}.log"), "a") as lg:
            rc = subprocess.run(args, stdout=lg, stderr=subprocess.STDOUT, cwd=os.path.dirname(GEN)).returncode
        ok = rc == 0 and j["done"]()
        M.log(f"[slot {slot}] {'done' if ok else 'FAILED rc=' + str(rc)} {j['stage']} in {(time.time()-t0)/60:.1f} min")
        if not ok:
            with lock: fails.append(j["stage"])


n = min(M.MAC["concurrency"]["max_parallel_jobs"], max(1, len(todo)))
ts = [threading.Thread(target=worker, args=(k,)) for k in range(n)]
for t in ts: t.start()
for t in ts: t.join()
M.log(f"{exp}: {'COMPLETE' if not fails else 'FAILED: ' + ', '.join(fails)}")
sys.exit(1 if fails else 0)
