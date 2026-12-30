#!/usr/bin/env python
"""T2.7 (EXPLORATORY): DP-SGD fine-tuning of DistilGPT-2 with Opacus (RDP accountant).
usage: t2_dp.py feasibility                -> a few DP-SGD steps on MPS; writes tier2/t27/feasibility.json
       t2_dp.py run <eps> <stage> <split>  -> one DP model: train (8 epochs, Poisson q=8/940) and sample

Loss: per-sample token-mean cross-entropy, SUMMED over the batch (loss_reduction="sum"), so each
record's per-sample gradient depends only on that record before clipping (a batch-wide token mean
would let one record rescale the others' gradients). Everything else as generators_mac.run_llm.
epsilon, delta, the noise multiplier and the accountant's final epsilon are recorded with the output.
"""
import json, os, sys, time
import numpy as np, pandas as pd, yaml
import mac_common as M
from mac_common import CFG, COLS, log
import generators_mac as G

T2 = os.path.join(M.REPO, "mac_native_runs", "tier2"); C = yaml.safe_load(open(os.path.join(T2, "config_t2.yaml")))["t2_7_dp"]
OUT = os.path.join(T2, "t27"); os.makedirs(os.path.join(OUT, "synthetic"), exist_ok=True)
L = CFG["generators"]["llm"]


def build(dev, eps, epochs, split="member"):
    import torch
    from torch.utils.data import DataLoader
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from opacus import PrivacyEngine
    tok = AutoTokenizer.from_pretrained(L["model"]); tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(L["model"]).to(dev)
    model.train()                                   # Opacus requires training mode
    df = M.load_split(split)[COLS]
    seqs = [[tok.bos_token_id] + tok(t + tok.eos_token, truncation=True, max_length=L["max_length"] - 1)["input_ids"]
            for t in M.frame_to_texts(df, L["decimals"])]
    W = max(map(len, seqs))
    ids = torch.full((len(seqs), W), tok.eos_token_id, dtype=torch.long); msk = torch.zeros((len(seqs), W), dtype=torch.long)
    for j, c in enumerate(seqs):
        ids[j, :len(c)] = torch.tensor(c); msk[j, :len(c)] = 1
    ds = torch.utils.data.TensorDataset(ids, msk)
    dl = DataLoader(ds, batch_size=L["train_batch_size"])
    opt = torch.optim.AdamW(model.parameters(), lr=L["learning_rate"])
    pe = PrivacyEngine(accountant="rdp")
    model, opt, dl = pe.make_private_with_epsilon(module=model, optimizer=opt, data_loader=dl, target_epsilon=eps,
                                                  target_delta=C["delta"], epochs=epochs, max_grad_norm=C["max_grad_norm"],
                                                  poisson_sampling=True, grad_sample_mode="functorch", loss_reduction="sum")
    return tok, model, opt, dl, pe


def step(model, opt, batch, dev):
    import torch
    ids, msk = batch[0].to(dev), batch[1].to(dev)
    if ids.shape[0] == 0:
        return None
    pos = torch.arange(ids.shape[1], device=dev).unsqueeze(0).expand(ids.shape[0], -1)   # per-sample position ids for Opacus
    logits = model(input_ids=ids, attention_mask=msk, position_ids=pos).logits[:, :-1]
    tgt = ids[:, 1:]; m = msk[:, 1:].float()
    ce = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), tgt.reshape(-1), reduction="none").view(tgt.shape)
    loss = ((ce * m).sum(1) / m.sum(1)).sum()
    loss.backward(); opt.step(); opt.zero_grad(set_to_none=True)
    return float(loss) / ids.shape[0]


mode = sys.argv[1]
if mode == "feasibility":
    import torch, opacus
    res = {"opacus": opacus.__version__, "torch": torch.__version__}
    for dev in ("mps", "cpu"):
        try:
            M.seed_all(42); tok, model, opt, dl, pe = build(dev, 8.0, 8)
            model.train(); t0 = time.time(); n = 0; losses = []
            for b in dl:
                l = step(model, opt, b, dev)
                if l is not None: losses.append(l); n += 1
                if n >= 10: break
            if dev == "mps": torch.mps.synchronize()
            dt = time.time() - t0
            res[dev] = {"ok": True, "steps": n, "s_per_step": round(dt / max(n, 1), 3), "losses": [round(x, 3) for x in losses],
                        "noise_multiplier": float(opt.noise_multiplier), "epsilon_after_steps": float(pe.get_epsilon(C["delta"])),
                        "est_minutes_8_epochs": round(dt / max(n, 1) * 8 * 940 / 8 / 60, 1)}
        except Exception as e:
            import traceback; res[dev] = {"ok": False, "error": repr(e)[:500], "trace": traceback.format_exc()[-1500:]}
        print(dev, {k: v for k, v in res[dev].items() if k != "trace"}, flush=True)
    json.dump(res, open(os.path.join(OUT, "feasibility.json"), "w"), indent=2)

elif mode == "run":
    import torch
    eps, stage, split = float(sys.argv[2]), sys.argv[3], sys.argv[4]
    out = os.path.join(OUT, "synthetic", f"{stage}.csv")
    if os.path.exists(out):
        log(f"skip {stage} (exists)"); sys.exit(0)
    dev = M.device("llm"); M.set_threads(); M.seed_all(C["seed"])
    tok, model, opt, dl, pe = build(dev, eps, C["epochs"], split)
    log(f"{stage}: DP-SGD target eps={eps} delta={C['delta']} noise_multiplier={opt.noise_multiplier:.4f} clip={C['max_grad_norm']} device={dev}")
    model.train(); t0 = time.time(); skipped = 0
    for ep in range(C["epochs"]):
        tot, n = 0.0, 0
        for b in dl:
            l = step(model, opt, b, dev)
            if l is None: skipped += 1
            else: tot += l; n += 1
        log(f"  {stage} epoch {ep+1}/{C['epochs']} mean loss {tot/max(n,1):.4f} steps {n} eps so far {pe.get_epsilon(C['delta']):.3f}")
    fit = time.time() - t0
    base = model._module if hasattr(model, "_module") else model
    syn, raw_n, bad, ts, passes = G._sample(base, tok, CFG["sampling"]["n_synthetic"], dev, L["max_new_tokens"])
    syn.to_csv(out, index=False)
    G._meta(OUT, stage, {"generator": "distilgpt2-dpsgd", "train_split": split, "target_epsilon": eps,
            "epsilon_spent": float(pe.get_epsilon(C["delta"])), "delta": C["delta"], "noise_multiplier": float(opt.noise_multiplier),
            "max_grad_norm": C["max_grad_norm"], "sample_rate": C["sample_rate"], "epochs": C["epochs"], "seed": C["seed"],
            "empty_batches_skipped": skipped, "fit_seconds": round(fit, 1), "sample_seconds": round(ts, 1), "rows_out": int(len(syn)),
            "rows_generated_raw": raw_n, "malformed_rate": round(bad / max(raw_n, 1), 4),
            "fraud_rows_out": int(syn["Class"].sum()) if len(syn) else 0, "device": dev})
    log(f"{stage}: fit {fit/60:.1f}m, eps spent {pe.get_epsilon(C['delta']):.3f}, {len(syn)} rows, malformed {bad/max(raw_n,1)*100:.1f}%")
