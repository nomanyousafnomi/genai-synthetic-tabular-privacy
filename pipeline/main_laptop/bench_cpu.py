#!/usr/bin/env python
"""Phase 0 benchmark: how fast can this CPU fine-tune and sample DistilGPT-2?

Measures, for two row serialisations:
  * tokens per serialised row
  * training throughput (tokens/s) over a short fine-tune
  * sampling throughput (tokens/s)
  * peak RSS

Values are representative of the ULB credit-card schema (28 PCA components +
Amount + Class). Only the *shape* of the text matters for speed, so synthetic
values are used here; the real data is fetched in Phase 2.
"""
import argparse, json, os, platform, resource, subprocess, sys, time

os.environ.setdefault("HF_HOME", os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", ".cache", "hf")))
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL = "distilgpt2"
COLS = [f"V{i}" for i in range(1, 29)] + ["Amount", "Class"]


def make_rows(n, seed=0):
    rng = np.random.default_rng(seed)
    v = rng.normal(0, 1.5, size=(n, 28))
    amount = np.abs(rng.lognormal(3.2, 1.4, size=n))
    cls = (rng.random(n) < 0.05).astype(int)
    return v, amount, cls


def serialise(v, amount, cls, style, dp):
    """verbose = GReaT 'col is value, ...'; compact = values only, fixed order."""
    out = []
    for i in range(len(cls)):
        vals = [f"{x:.{dp}f}" for x in v[i]] + [f"{amount[i]:.{dp}f}", str(cls[i])]
        if style == "verbose":
            out.append(", ".join(f"{c} is {s}" for c, s in zip(COLS, vals)))
        else:
            out.append(" ".join(vals))
    return out


def peak_rss_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def train_steps(model, tok, texts, steps, bs, threads, lr=5e-5):
    torch.set_num_threads(threads)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    enc = tok(texts, return_tensors="pt", padding=True, truncation=True, max_length=512)
    ids, mask = enc["input_ids"], enc["attention_mask"]
    n_tok, t0 = 0, time.time()
    for s in range(steps):
        sel = slice((s * bs) % max(1, len(texts) - bs), (s * bs) % max(1, len(texts) - bs) + bs)
        b_ids, b_mask = ids[sel], mask[sel]
        if b_ids.shape[0] == 0:
            b_ids, b_mask = ids[:bs], mask[:bs]
        out = model(input_ids=b_ids, attention_mask=b_mask, labels=b_ids)
        out.loss.backward()
        opt.step(); opt.zero_grad(set_to_none=True)
        n_tok += int(b_mask.sum())
    dt = time.time() - t0
    return n_tok / dt, dt, n_tok


def sample_tokens(model, tok, prompt, n_rows, max_new, threads):
    torch.set_num_threads(threads)
    model.eval()
    enc = tok([prompt] * n_rows, return_tensors="pt")
    t0 = time.time()
    with torch.no_grad():
        out = model.generate(**enc, do_sample=True, top_p=0.95, temperature=1.0,
                             max_new_tokens=max_new, pad_token_id=tok.eos_token_id)
    dt = time.time() - t0
    new = int((out.shape[1] - enc["input_ids"].shape[1]) * out.shape[0])
    return new / dt, dt, new


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "experiments", "bench_cpu.json"))
    a = ap.parse_args()

    rep = {
        "cpu": subprocess.run(["bash", "-lc", "grep -m1 'model name' /proc/cpuinfo"],
                              capture_output=True, text=True).stdout.split(":", 1)[-1].strip(),
        "logical_cores": os.cpu_count(),
        "physical_cores": int(subprocess.run(
            ["bash", "-lc", "lscpu -p=Core,Socket | grep -v '^#' | sort -u | wc -l"],
            capture_output=True, text=True).stdout.strip()),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
    }
    print(json.dumps(rep, indent=2))

    tok = AutoTokenizer.from_pretrained(MODEL)
    tok.pad_token = tok.eos_token

    v, amount, cls = make_rows(256, seed=0)

    # ---- tokens per row for each serialisation variant
    rep["serialisations"] = {}
    variants = [("verbose", 4), ("verbose", 2), ("compact", 2), ("compact", 1)]
    for style, dp in variants:
        txt = serialise(v, amount, cls, style, dp)
        lens = [len(tok(t)["input_ids"]) for t in txt[:64]]
        key = f"{style}_{dp}dp"
        rep["serialisations"][key] = {
            "tokens_per_row_mean": float(np.mean(lens)),
            "tokens_per_row_max": int(np.max(lens)),
            "example": txt[0][:150],
        }
        print(f"  {key:14s} tokens/row mean={np.mean(lens):6.1f} max={np.max(lens)}")

    # ---- thread sweep on the compact variant (short warm steps)
    model = AutoModelForCausalLM.from_pretrained(MODEL)
    txt_c = serialise(v, amount, cls, "compact", 2)
    rep["thread_sweep"] = {}
    best, best_tps = None, -1
    for th in [2, 4, 6, 8]:
        tps, dt, _ = train_steps(model, tok, txt_c[:64], steps=4, bs=a.bs, threads=th)
        rep["thread_sweep"][th] = round(tps, 1)
        print(f"  threads={th}: {tps:7.1f} train tok/s")
        if tps > best_tps:
            best, best_tps = th, tps
    rep["threads_chosen"] = best
    print(f"  -> fastest: {best} threads")

    # ---- full short fine-tune + sampling for each candidate serialisation
    rep["bench"] = {}
    for style, dp in [("verbose", 4), ("compact", 2)]:
        key = f"{style}_{dp}dp"
        model = AutoModelForCausalLM.from_pretrained(MODEL)
        txt = serialise(v, amount, cls, style, dp)
        tr_tps, tr_dt, tr_tok = train_steps(model, tok, txt, a.steps, a.bs, best)
        prompt = "V1 is" if style == "verbose" else txt[0].split(" ")[0]
        max_new = int(rep["serialisations"][key]["tokens_per_row_max"])
        sm_tps, sm_dt, sm_tok = sample_tokens(model, tok, prompt, 8, max_new, best)
        rep["bench"][key] = {
            "train_tokens_per_s": round(tr_tps, 1),
            "train_steps": a.steps, "train_seconds": round(tr_dt, 1),
            "sample_tokens_per_s": round(sm_tps, 1),
            "sample_seconds_for_8_rows": round(sm_dt, 1),
            "max_new_tokens": max_new,
        }
        print(f"  {key:14s} train {tr_tps:7.1f} tok/s | sample {sm_tps:6.1f} tok/s "
              f"({sm_dt:.1f}s for 8 rows)")
        del model

    rep["peak_rss_mb"] = round(peak_rss_mb(), 1)
    print(f"  peak RSS: {rep['peak_rss_mb']} MB")

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(rep, f, indent=2)
    print("wrote", os.path.abspath(a.out))


if __name__ == "__main__":
    main()
