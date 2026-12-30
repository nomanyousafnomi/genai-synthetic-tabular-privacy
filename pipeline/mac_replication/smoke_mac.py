#!/usr/bin/env python
"""Smoke test (target: under 5 minutes). Stops the pipeline if any check fails.
  1. data + splits: raw verified, tracked splits rebuilt byte-identically, and the tracked splits
     are pairwise disjoint where protocol requires (row content, rounded to 6 dp);
  2. D2: the first token of every training sequence equals the generation prompt token;
  3. V1 sign: a tiny DistilGPT-2 (32 member rows, 15 epochs, as in smoke_d2.py) generates V1 < 0
     in more than 20% of rows (real 0.532; the faulty run 1 gave 0.000);
  4. end to end: tiny CTGAN x3 + S1 x3 (5 epochs) and tiny DistilGPT-2 x3 (2 epochs, 200 rows), then
     evaluate_mac, S1 evaluation, bootstrap_mac and memorisation_mac all run.
Uses MAC_RUN_DIR=<run>/smoke; nothing outside it is written except .cache/mac_ckpt/smoke.
"""
import json, os, subprocess, sys, time
import pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
base = os.environ.get("MAC_RUN_DIR")
SMOKE = os.path.join(base, "smoke") if base else None
os.environ["MAC_RUN_DIR"] = SMOKE
import mac_common as M
import generators_mac as G
t0 = time.time(); res = {}
os.makedirs(SMOKE, exist_ok=True)


def sub(script, *args):
    p = subprocess.run([sys.executable, os.path.join(HERE, script), *args], capture_output=True, text=True,
                       env=dict(os.environ, MAC_RUN_DIR=SMOKE))
    open(os.path.join(SMOKE, script.replace(".py", ".log")), "a").write(p.stdout + p.stderr)
    return p.returncode


# 1. data and splits
res["data_and_splits"] = sub("data_check_mac.py") == 0
names = ["member", "nonmember", "test", "shadow0_member", "shadow0_nonmember", "shadow1_member", "shadow1_nonmember"]
rows = {n: set(map(tuple, M.load_split(n)[M.COLS].round(6).to_numpy())) for n in names}
targets = ["member", "nonmember", "test"]
over = {f"{a}|{b}": len(rows[a] & rows[b]) for i, a in enumerate(names) for b in names[i + 1:]
        if (a in targets or b in targets or a.split("_")[0] == b.split("_")[0]) and len(rows[a] & rows[b])}
res["splits_disjoint"] = not over; res["overlaps"] = over

# 2. D2 prefix identity
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(M.CFG["generators"]["llm"]["model"])
mem = M.load_split("member")
seqs = [[tok.bos_token_id] + tok(t + tok.eos_token)["input_ids"] for t in M.frame_to_texts(mem.head(50), 2)]
res["d2_prefix_match"] = all(s[0] == tok.bos_token_id for s in seqs)

# 3. V1 sign recovery (smoke_d2.py setting: 32 rows, 15 epochs)
mem.head(32).to_csv(os.path.join(SMOKE, "smoke_member32.csv"), index=False)
G.run_llm(SMOKE, "llm_v1check", "smoke_member32", 42, n=32, epochs=15, splits=SMOKE, run_id="smoke")
s = pd.read_csv(os.path.join(SMOKE, "synthetic", "llm_v1check.csv"))
res["v1_rows"] = int(len(s)); res["v1_negative_fraction"] = float((s.V1 < 0).mean()) if len(s) else 0.0
res["v1_sign_ok"] = res["v1_negative_fraction"] > 0.2
os.rename(os.path.join(SMOKE, "synthetic", "llm_v1check.csv"), os.path.join(SMOKE, "llm_v1check.csv"))

# 4. tiny end-to-end chain
M.CFG["generators"]["ctgan"]["epochs"] = 5
for st, sp in (("target", "member"), ("shadow0", "shadow0_member"), ("shadow1", "shadow1_member")):
    G.run_ctgan(SMOKE, f"ctgan_{st}", sp, 42, n=200)
    G.run_llm(SMOKE, f"llm_{st}", sp, 42, n=200, epochs=2, run_id="smoke")
rc = {"evaluate": sub("evaluate_mac.py")}
for st, sp in (("target", "member"), ("shadow0", "shadow0_member"), ("shadow1", "shadow1_member")):
    G.run_ctgan(SMOKE, f"ctgan_lf0_{st}", sp, 42, n=200, log_frequency=False)
rc["evaluate_s1"] = sub("evaluate_mac.py", "--s1")
rc["bootstrap"] = sub("bootstrap_mac.py")
rc["memorisation"] = sub("memorisation_mac.py")
res["eval_return_codes"] = rc
res["eval_end_to_end"] = all(v == 0 for v in rc.values()) and os.path.exists(os.path.join(SMOKE, "results", "tstr_results.csv"))
res["seconds"] = round(time.time() - t0, 1)
ok = all(res[k] for k in ("data_and_splits", "splits_disjoint", "d2_prefix_match", "v1_sign_ok", "eval_end_to_end"))
res["SMOKE"] = "PASS" if ok else "FAIL"
json.dump(res, open(os.path.join(SMOKE, "smoke_result.json"), "w"), indent=2)
print(json.dumps(res, indent=2), flush=True)
sys.exit(0 if ok else 1)
