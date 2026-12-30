#!/usr/bin/env python
"""Device-aware port of 03_week2_methodology/code/run_generators.py (+ run_ctgan_lf0.py).

With default arguments the training and sampling logic is line-for-line the Linux logic;
differences: device from config_mac.yaml, one seed_all() for python/numpy/torch/MPS,
generation batch size and sampling caps from config, checkpoints in a gitignored folder
(one per stage, overwritten in place), one metadata JSON per stage (safe for parallel jobs).
Tier 2 options (epochs, sample_at, init, dp, max_length, max_new_tokens) default to Tier 1 values.
Resumable: a finished stage (its CSV exists) is skipped; LLM training resumes from the slot checkpoint
if it belongs to the same stage (one checkpoint file per run/worker slot, overwritten in place).

CLI:  generators_mac.py <out_dir> <stage> <split> [--seed S] [--family ctgan|llm] [--lf0] ...
"""
import argparse, json, os, time
import numpy as np, pandas as pd
import mac_common as M
from mac_common import CFG, MAC, COLS, log

L = CFG["generators"]["llm"]
N = CFG["sampling"]["n_synthetic"]


def _meta(out_dir, stage, d):
    md = os.path.join(out_dir, "meta"); os.makedirs(md, exist_ok=True)
    json.dump(d, open(os.path.join(md, f"{stage}.json"), "w"), indent=2)


def run_ctgan(out_dir, stage, split, seed, n=N, log_frequency=True, splits=None):
    import torch
    from ctgan import CTGAN
    syn_dir = os.path.join(out_dir, "synthetic"); os.makedirs(syn_dir, exist_ok=True)
    out = os.path.join(syn_dir, f"{stage}.csv")
    if os.path.exists(out):
        log(f"skip {stage} (exists)"); return
    df = M.load_split(split, splits)[COLS]
    g = CFG["generators"]["ctgan"]; dev = M.device("ctgan")
    M.seed_all(seed)
    log(f"{stage}: CTGAN fit on {len(df)} rows, {g['epochs']} epochs, device={dev}, seed={seed}, log_frequency={log_frequency}")
    t0 = time.time()
    m = CTGAN(epochs=g["epochs"], batch_size=g["batch_size"], verbose=False,
              enable_gpu=(dev == "mps"), log_frequency=log_frequency)
    m.fit(df, discrete_columns=["Class"])
    t_fit = time.time() - t0
    t0 = time.time(); syn = m.sample(n); t_sample = time.time() - t0
    syn[COLS].to_csv(out, index=False)
    log(f"{stage}: fit {t_fit:.1f}s, sample {t_sample:.1f}s, {int(syn['Class'].sum())} fraud rows of {len(syn)}")
    _meta(out_dir, stage, {"generator": "ctgan", "train_split": split, "rows_in": int(len(df)),
          "epochs": g["epochs"], "seed": seed, "log_frequency": log_frequency, "fit_seconds": round(t_fit, 1),
          "sample_seconds": round(t_sample, 1), "rows_out": int(len(syn)), "fraud_rows_out": int(syn["Class"].sum()),
          "malformed_rate": 0.0, "threads": M.set_threads(), "device": str(m._device)})


def _sample(model, tok, n, dev, max_new_tokens):
    """run_generators.py sampling loop; batch size and caps from config_mac.yaml."""
    import torch
    from mac_common import text_to_row
    model.eval()
    sb, rows, raw_n, bad = MAC["sampling"]["generate_batch_size"], [], 0, 0
    t0 = time.time(); attempts = 0
    MAX_PASSES, MAX_SECONDS = MAC["sampling"]["max_passes"], MAC["sampling"]["max_seconds"]
    while len(rows) < n and attempts < MAX_PASSES and time.time() - t0 < MAX_SECONDS:
        attempts += 1
        need = n - len(rows)
        for _ in range((need + sb - 1) // sb):
            p = torch.full((sb, 1), tok.bos_token_id, dtype=torch.long, device=dev)
            with torch.no_grad():
                g = model.generate(input_ids=p, attention_mask=torch.ones_like(p), do_sample=True,
                                   top_p=L["top_p"], temperature=L["temperature"],
                                   max_new_tokens=max_new_tokens, pad_token_id=tok.eos_token_id)
            for seq in g.cpu():
                raw_n += 1
                r = text_to_row(tok.decode(seq[1:], skip_special_tokens=True))
                if r is None:
                    bad += 1
                else:
                    rows.append(r)
            if len(rows) >= n:
                break
        log(f"  sampling pass {attempts}: {len(rows)}/{n} valid, {bad}/{raw_n} malformed ({bad/max(raw_n,1)*100:.1f}%)")
    syn = pd.DataFrame(rows[:n], columns=COLS) if rows else pd.DataFrame(columns=COLS)
    return syn, raw_n, bad, time.time() - t0, attempts


def run_llm(out_dir, stage, split, seed, n=N, epochs=None, sample_at=None, init="pretrained",
            dp=None, max_length=None, max_new_tokens=None, splits=None, run_id="run"):
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM, AutoConfig
    epochs = epochs or L["epochs"]; dp = dp if dp is not None else L["decimals"]
    max_length = max_length or L["max_length"]; max_new_tokens = max_new_tokens or L["max_new_tokens"]
    sample_at = sorted(sample_at) if sample_at else [epochs]
    syn_dir = os.path.join(out_dir, "synthetic"); os.makedirs(syn_dir, exist_ok=True)
    multi = sample_at != [epochs] or len(sample_at) > 1
    outs = {e: os.path.join(syn_dir, f"{stage}_ep{e}.csv" if multi else f"{stage}.csv") for e in sample_at}
    if all(os.path.exists(o) for o in outs.values()):
        log(f"skip {stage} (exists)"); return
    dev = M.device("llm"); threads = M.set_threads()
    tok = AutoTokenizer.from_pretrained(L["model"]); tok.pad_token = tok.eos_token
    if init == "pretrained":
        model = AutoModelForCausalLM.from_pretrained(L["model"])
    else:                                      # same architecture, random weights (seeded)
        M.seed_all(seed); model = AutoModelForCausalLM.from_config(AutoConfig.from_pretrained(L["model"]))
    model = model.to(dev)
    M.seed_all(seed)
    df = M.load_split(split, splits)[COLS]
    texts = [t + tok.eos_token for t in M.frame_to_texts(df, dp)]
    bos = tok.bos_token_id                                   # D2 fix: train on the prefix we sample from
    seqs = [[bos] + tok(t, truncation=True, max_length=max_length - 1)["input_ids"] for t in texts]
    tok_per_epoch = int(sum(len(x) for x in seqs))
    longest = max(len(x) for x in seqs)
    opt = torch.optim.AdamW(model.parameters(), lr=L["learning_rate"])
    os.makedirs(M.CKPT_DIR, exist_ok=True)
    ck_path = os.path.join(M.CKPT_DIR, f"{run_id}.pt")   # ONE file per run/worker slot, overwritten in place
    start = 0
    ck = torch.load(ck_path, map_location="cpu", weights_only=False) if os.path.exists(ck_path) else None
    if ck is not None and ck.get("stage") == stage and ck.get("epochs_total", epochs) == epochs:
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); start = ck["epoch"]
        torch.set_rng_state(ck["rng_cpu"]); np.random.set_state(ck["rng_np"])
        if dev == "mps" and ck.get("rng_mps") is not None:
            torch.mps.set_rng_state(ck["rng_mps"])
        log(f"{stage}: resumed from epoch {start}")
    bs = L["train_batch_size"]; nb = (len(seqs) + bs - 1) // bs; pad_id = tok.eos_token_id

    def batch(sel):
        chunk = [seqs[i] for i in sel]; w = max(len(c) for c in chunk)
        ids = torch.full((len(chunk), w), pad_id, dtype=torch.long)
        msk = torch.zeros((len(chunk), w), dtype=torch.long)
        for j, c in enumerate(chunk):
            ids[j, :len(c)] = torch.tensor(c); msk[j, :len(c)] = 1
        lab = ids.clone(); lab[msk == 0] = -100
        return ids.to(dev), msk.to(dev), lab.to(dev)

    log(f"{stage}: fine-tune {len(df)} rows x {epochs} epochs ({tok_per_epoch} tok/epoch, longest {longest}, "
        f"{nb} steps/epoch, bs={bs}, dp={dp}, init={init}, device={dev}, seed={seed}, threads={threads})")
    t_start = time.time(); model.train(); fit_s = 0.0; loss_hist = []
    for ep in range(start, epochs):
        perm = torch.randperm(len(seqs)); t_ep = time.time(); tot = 0.0
        for b in range(nb):
            ids, msk, lab = batch(perm[b * bs:(b + 1) * bs].tolist())
            o = model(input_ids=ids, attention_mask=msk, labels=lab)
            o.loss.backward(); opt.step(); opt.zero_grad(set_to_none=True)
            tot += float(o.loss.detach())
        fit_s += time.time() - t_ep; e1 = ep + 1; loss_hist.append(round(tot / nb, 4))
        log(f"  {stage} epoch {e1}/{epochs} mean loss {tot/nb:.4f}, {time.time()-t_ep:.0f}s")
        if e1 in outs and not os.path.exists(outs[e1]):
            saved = (torch.get_rng_state(), np.random.get_state(), torch.mps.get_rng_state() if dev == "mps" else None)
            if multi:                           # Tier 2 budget runs: reseed sampling, restore after
                M.seed_all(CFG["seeds"]["sampling"])
            syn, raw_n, bad, ts, passes = _sample(model, tok, n, dev, max_new_tokens)
            if multi:
                torch.set_rng_state(saved[0]); np.random.set_state(saved[1])
                if saved[2] is not None:
                    torch.mps.set_rng_state(saved[2])
            syn.to_csv(outs[e1], index=False); model.train()
            key = os.path.basename(outs[e1])[:-4]
            _meta(out_dir, key, {"generator": "distilgpt2", "train_split": split, "rows_in": int(len(df)),
                  "epochs": e1, "seed": seed, "init": init, "decimals": dp, "max_length": max_length,
                  "max_new_tokens": max_new_tokens, "longest_train_seq": longest,
                  "tokens_per_epoch": tok_per_epoch, "fit_seconds": round(fit_s, 1),
                  "sample_seconds": round(ts, 1), "sampling_passes": passes, "rows_out": int(len(syn)),
                  "rows_generated_raw": raw_n, "malformed": bad, "malformed_rate": round(bad / max(raw_n, 1), 4),
                  "fraud_rows_out": int(syn["Class"].sum()) if len(syn) else 0, "loss_per_epoch_this_session": loss_hist,
                  "mean_train_loss_last_epoch": round(tot / nb, 4), "threads": threads, "device": dev,
                  "generate_batch_size": MAC["sampling"]["generate_batch_size"]})
            log(f"{key}: fit {fit_s/60:.1f}m, sample {ts/60:.1f}m, {len(syn)} rows kept, malformed {bad/max(raw_n,1)*100:.1f}%")
        rng_mps = torch.mps.get_rng_state() if dev == "mps" else None
        torch.save({"stage": stage, "epochs_total": epochs, "epoch": e1, "model": model.state_dict(), "opt": opt.state_dict(),
                    "rng_cpu": torch.get_rng_state(), "rng_np": np.random.get_state(), "rng_mps": rng_mps}, ck_path)
    log(f"{stage}: done in {(time.time()-t_start)/60:.1f} min")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir"); ap.add_argument("stage"); ap.add_argument("split")
    ap.add_argument("--family", choices=["ctgan", "llm"], required=True)
    ap.add_argument("--seed", type=int, default=None); ap.add_argument("--lf0", action="store_true")
    ap.add_argument("--n", type=int, default=N); ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--sample-at", type=str, default=None); ap.add_argument("--init", default="pretrained")
    ap.add_argument("--dp", type=int, default=None); ap.add_argument("--max-length", type=int, default=None)
    ap.add_argument("--max-new-tokens", type=int, default=None); ap.add_argument("--splits", default=None)
    ap.add_argument("--run-id", default="run")
    a = ap.parse_args()
    M.set_threads()
    if a.family == "ctgan":
        run_ctgan(a.out_dir, a.stage, a.split, a.seed if a.seed is not None else CFG["seeds"]["ctgan"], a.n,
                  log_frequency=not a.lf0, splits=a.splits)
    else:
        run_llm(a.out_dir, a.stage, a.split, a.seed if a.seed is not None else CFG["seeds"]["llm"], a.n, a.epochs,
                [int(x) for x in a.sample_at.split(",")] if a.sample_at else None, a.init, a.dp,
                a.max_length, a.max_new_tokens, a.splits, a.run_id)
