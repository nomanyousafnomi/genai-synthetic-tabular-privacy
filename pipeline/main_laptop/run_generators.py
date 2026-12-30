#!/usr/bin/env python
"""Train and sample both generators on CPU. Resumable; logs to stdout (redirect to a file).

Stages run in this order (CTGAN first: it is cheap, so partial results exist early):
  ctgan_target, ctgan_shadow0, ctgan_shadow1, llm_target, llm_shadow0, llm_shadow1

A stage whose synthetic CSV already exists is skipped, so re-running the script
after a crash or reboot continues where it stopped. Within an LLM stage, a
checkpoint is written every epoch to a single shared file (capped at ~1 GB of
disk) and is only resumed for the stage that wrote it.
"""
import argparse, json, os, sys, time
import numpy as np, pandas as pd
from common import CFG, EXP, COLS, load_split, set_threads, frame_to_texts, text_to_row

THREADS = set_threads()
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

OUTD = os.path.join(EXP, "synthetic"); os.makedirs(OUTD, exist_ok=True)
META = os.path.join(EXP, "generator_runs.json")
CKPT = os.path.join(EXP, "llm_ckpt.pt")          # one shared, overwritten file
N = CFG["sampling"]["n_synthetic"]
L = CFG["generators"]["llm"]


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


def record(stage, d):
    m = json.load(open(META)) if os.path.exists(META) else {}
    m[stage] = d
    json.dump(m, open(META, "w"), indent=2)


# ------------------------------------------------------------------ CTGAN
def run_ctgan(stage, split):
    out = os.path.join(OUTD, f"{stage}.csv")
    if os.path.exists(out):
        log(f"skip {stage} (exists)"); return
    from ctgan import CTGAN
    df = load_split(split)[COLS]
    g = CFG["generators"]["ctgan"]
    torch.manual_seed(CFG["seeds"]["ctgan"]); np.random.seed(CFG["seeds"]["ctgan"])
    log(f"{stage}: CTGAN fit on {len(df)} rows, {g['epochs']} epochs")
    t0 = time.time()
    m = CTGAN(epochs=g["epochs"], batch_size=g["batch_size"], verbose=False,
              enable_gpu=False)
    m.fit(df, discrete_columns=["Class"])
    t_fit = time.time() - t0
    t0 = time.time(); syn = m.sample(N); t_sample = time.time() - t0
    syn[COLS].to_csv(out, index=False)
    log(f"{stage}: fit {t_fit:.1f}s, sample {t_sample:.1f}s, "
        f"{int(syn['Class'].sum())} fraud rows of {len(syn)}")
    record(stage, {"generator": "ctgan", "train_split": split, "rows_in": int(len(df)),
                   "epochs": g["epochs"], "fit_seconds": round(t_fit, 1),
                   "sample_seconds": round(t_sample, 1), "rows_out": int(len(syn)),
                   "fraud_rows_out": int(syn["Class"].sum()),
                   "malformed_rate": 0.0, "threads": THREADS})


# ------------------------------------------------------------------ LLM
def run_llm(stage, split):
    out = os.path.join(OUTD, f"{stage}.csv")
    if os.path.exists(out):
        log(f"skip {stage} (exists)"); return
    tok = AutoTokenizer.from_pretrained(L["model"]); tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(L["model"])
    torch.manual_seed(CFG["seeds"]["llm"]); np.random.seed(CFG["seeds"]["llm"])

    df = load_split(split)[COLS]
    texts = [t + tok.eos_token for t in frame_to_texts(df)]
    # tokenise unpadded; each batch is padded to its own longest row so no
    # compute is spent on padding, and padded positions are masked out of the
    # loss (-100) so the model is not trained to emit filler.
    # D2 fix: prepend BOS so the prefix the model is trained on is the prefix it
    # is sampled from. GPT-2's bos_token_id == eos_token_id (50256); without
    # this, generation conditions on a token only ever seen as a terminator and
    # the first field is drawn from an untrained conditional.
    bos = tok.bos_token_id
    seqs = [[bos] + tok(t, truncation=True,
                        max_length=L["max_length"] - 1)["input_ids"]
            for t in texts]
    tok_per_epoch = int(sum(len(x) for x in seqs))
    opt = torch.optim.AdamW(model.parameters(), lr=L["learning_rate"])

    start_ep = 0
    if os.path.exists(CKPT):
        ck = torch.load(CKPT, map_location="cpu", weights_only=False)
        if ck.get("stage") == stage:
            model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
            start_ep = ck["epoch"]
            log(f"{stage}: resumed from epoch {start_ep}")

    bs, E = L["train_batch_size"], L["epochs"]
    nb = (len(seqs) + bs - 1) // bs
    pad_id = tok.eos_token_id

    def batch(sel):
        chunk = [seqs[i] for i in sel]
        w = max(len(c) for c in chunk)
        ids = torch.full((len(chunk), w), pad_id, dtype=torch.long)
        msk = torch.zeros((len(chunk), w), dtype=torch.long)
        for j, c in enumerate(chunk):
            ids[j, :len(c)] = torch.tensor(c); msk[j, :len(c)] = 1
        lab = ids.clone(); lab[msk == 0] = -100
        return ids, msk, lab
    log(f"{stage}: fine-tune {len(df)} rows x {E} epochs "
        f"({tok_per_epoch} tok/epoch, {nb} steps/epoch, bs={bs}, threads={THREADS})")
    t_start = time.time(); model.train()
    for ep in range(start_ep, E):
        perm = torch.randperm(len(seqs))
        t_ep = time.time(); tot = 0.0
        for b in range(nb):
            sel = perm[b * bs:(b + 1) * bs].tolist()
            b_ids, b_msk, b_lab = batch(sel)
            o = model(input_ids=b_ids, attention_mask=b_msk, labels=b_lab)
            o.loss.backward(); opt.step(); opt.zero_grad(set_to_none=True)
            tot += float(o.loss)
            if b % 20 == 0:
                el = time.time() - t_start
                done = (ep - start_ep) * nb + b + 1
                total = (E - start_ep) * nb
                eta = el / done * (total - done)
                log(f"  ep {ep+1}/{E} step {b+1}/{nb} loss {float(o.loss):.3f} "
                    f"| elapsed {el/60:.1f}m ETA {eta/60:.1f}m")
        torch.save({"stage": stage, "epoch": ep + 1, "model": model.state_dict(),
                    "opt": opt.state_dict()}, CKPT)
        log(f"  epoch {ep+1} done, mean loss {tot/nb:.4f}, {time.time()-t_ep:.0f}s")
    t_fit = time.time() - t_start

    # ---- sampling
    model.eval()
    sb, rows, raw_n, bad = L["sample_batch_size"], [], 0, 0
    t0 = time.time(); attempts = 0
    MAX_PASSES, MAX_SECONDS = 12, 2700      # cap; see protocol.md D2
    while len(rows) < N and attempts < MAX_PASSES and time.time() - t0 < MAX_SECONDS:
        attempts += 1
        need = N - len(rows)
        for _ in range((need + sb - 1) // sb):
            p = torch.full((sb, 1), tok.bos_token_id, dtype=torch.long)
            am = torch.ones_like(p)
            with torch.no_grad():
                g = model.generate(input_ids=p, attention_mask=am,
                                   do_sample=True, top_p=L["top_p"],
                                   temperature=L["temperature"],
                                   max_new_tokens=L["max_new_tokens"],
                                   pad_token_id=tok.eos_token_id)
            for seq in g:
                raw_n += 1
                txt = tok.decode(seq[1:], skip_special_tokens=True)
                r = text_to_row(txt)
                if r is None:
                    bad += 1
                else:
                    rows.append(r)
            if len(rows) >= N:
                break
        log(f"  sampling pass {attempts}: {len(rows)}/{N} valid, "
            f"{bad}/{raw_n} malformed ({bad/max(raw_n,1)*100:.1f}%)")
    t_sample = time.time() - t0
    syn = pd.DataFrame(rows[:N], columns=COLS) if rows else pd.DataFrame(columns=COLS)
    syn.to_csv(out, index=False)
    log(f"{stage}: fit {t_fit/60:.1f}m, sample {t_sample/60:.1f}m, "
        f"{len(syn)} rows kept, malformed {bad/max(raw_n,1)*100:.1f}%")
    record(stage, {"generator": "distilgpt2", "train_split": split,
                   "rows_in": int(len(df)), "epochs": E,
                   "tokens_per_epoch": tok_per_epoch,
                   "fit_seconds": round(t_fit, 1), "sample_seconds": round(t_sample, 1),
                   "rows_out": int(len(syn)), "rows_generated_raw": raw_n,
                   "malformed": bad, "malformed_rate": round(bad / max(raw_n, 1), 4),
                   "fraud_rows_out": int(syn["Class"].sum()) if len(syn) else 0,
                   "serialisation": L["serialisation"], "decimals": CFG["generators"]["llm"]["decimals"],
                   "threads": THREADS})


STAGES = [("ctgan_target", "member"), ("ctgan_shadow0", "shadow0_member"),
          ("ctgan_shadow1", "shadow1_member"), ("llm_target", "member"),
          ("llm_shadow0", "shadow0_member"), ("llm_shadow1", "shadow1_member")]

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--only", default=None)
    a = ap.parse_args()
    log(f"torch {torch.__version__} threads={THREADS} cuda={torch.cuda.is_available()}")
    for stage, split in STAGES:
        if a.only and a.only not in stage:
            continue
        (run_ctgan if stage.startswith("ctgan") else run_llm)(stage, split)
    log("ALL STAGES COMPLETE")
