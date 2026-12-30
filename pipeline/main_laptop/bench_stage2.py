#!/usr/bin/env python
"""Phase 0 follow-up: CTGAN cost on CPU, and whether batching speeds up sampling."""
import json, os, time
os.environ.setdefault("HF_HOME", os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", ".cache", "hf")))
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import numpy as np, pandas as pd, torch
torch.set_num_threads(4)                      # fastest setting from bench_cpu.py

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "experiments",
                   "bench_stage2.json")
rep = {}

# ---------- CTGAN: time a few epochs on a representative frame -----------------
from ctgan import CTGAN
rng = np.random.default_rng(0)
N = 1230
df = pd.DataFrame(rng.normal(0, 1.5, size=(N, 28)), columns=[f"V{i}" for i in range(1, 29)])
df["Amount"] = np.abs(rng.lognormal(3.2, 1.4, size=N))
df["Class"] = (rng.random(N) < 0.10).astype(int)

for ep in (10, 30):
    m = CTGAN(epochs=ep, batch_size=500, verbose=False, cuda=False)
    t0 = time.time(); m.fit(df, discrete_columns=["Class"]); dt = time.time() - t0
    rep[f"ctgan_{ep}ep_seconds"] = round(dt, 1)
    print(f"  CTGAN {ep:3d} epochs on {N} rows: {dt:6.1f}s")
per_ep = (rep["ctgan_30ep_seconds"] - rep["ctgan_10ep_seconds"]) / 20.0
rep["ctgan_seconds_per_epoch"] = round(per_ep, 2)
rep["ctgan_300ep_estimate_min"] = round(per_ep * 300 / 60, 1)
print(f"  -> {per_ep:.2f}s/epoch  => 300 epochs ~ {per_ep*300/60:.1f} min")

t0 = time.time(); s = m.sample(N); dt = time.time() - t0
rep["ctgan_sample_seconds_per_1230_rows"] = round(dt, 1)
print(f"  CTGAN sampling {N} rows: {dt:.1f}s")

# ---------- LLM sampling: does a bigger batch help on CPU? --------------------
from transformers import AutoTokenizer, AutoModelForCausalLM
tok = AutoTokenizer.from_pretrained("distilgpt2"); tok.pad_token = tok.eos_token
model = AutoModelForCausalLM.from_pretrained("distilgpt2"); model.eval()
rep["sampling_batch_scan"] = {}
for bs in (8, 16, 32):
    enc = tok(["-0.12"] * bs, return_tensors="pt")
    t0 = time.time()
    with torch.no_grad():
        out = model.generate(**enc, do_sample=True, top_p=0.95, max_new_tokens=108,
                             pad_token_id=tok.eos_token_id)
    dt = time.time() - t0
    new = int((out.shape[1] - enc["input_ids"].shape[1]) * out.shape[0])
    rep["sampling_batch_scan"][bs] = {
        "tokens_per_s": round(new / dt, 1),
        "seconds_per_row": round(dt / bs, 3),
    }
    print(f"  sampling batch={bs:3d}: {new/dt:6.1f} tok/s  ({dt/bs:.3f} s/row)")

best_bs = max(rep["sampling_batch_scan"], key=lambda b: rep["sampling_batch_scan"][b]["tokens_per_s"])
rep["sampling_batch_chosen"] = int(best_bs)
rep["sampling_seconds_per_row"] = rep["sampling_batch_scan"][best_bs]["seconds_per_row"]
print(f"  -> best sampling batch: {best_bs} ({rep['sampling_seconds_per_row']} s/row)")

with open(OUT, "w") as f:
    json.dump(rep, f, indent=2)
print("wrote", os.path.abspath(OUT))
