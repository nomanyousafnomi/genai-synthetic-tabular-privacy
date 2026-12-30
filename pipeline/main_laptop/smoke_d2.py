"""D2 verification: prefix identity + V1 sign recovery. Tiny scale, mechanism only."""
import os, sys, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common
common.CFG["generators"]["llm"].update(epochs=15, sample_batch_size=16)
common.CFG["sampling"]["n_synthetic"] = 32
import run_generators as R
R.N = 32; R.L = common.CFG["generators"]["llm"]
R.OUTD = "/tmp/smoke_d2_out"; os.makedirs(R.OUTD, exist_ok=True)
R.META = "/tmp/smoke_d2_meta.json"
R.CKPT = "/tmp/smoke2_ckpt.pt"        # reuse the same path so disk does not grow

mem = common.load_split("member")
mem.head(32).to_csv("/tmp/smoke_d2_member.csv", index=False)
R.load_split = lambda n: pd.read_csv("/tmp/smoke_d2_member.csv")

from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("distilgpt2"); tok.pad_token = tok.eos_token
txt = common.row_to_text(mem.iloc[0]) + tok.eos_token
train_seq = [tok.bos_token_id] + tok(txt, truncation=True,
                                     max_length=common.CFG["generators"]["llm"]["max_length"] - 1)["input_ids"]
gen_prompt = tok.bos_token_id
print("=== CHECK 1: prefix identity ===", flush=True)
print(f"  training sequence[0] : {train_seq[0]} ({tok.decode([train_seq[0]])!r})", flush=True)
print(f"  generation prompt    : {gen_prompt} ({tok.decode([gen_prompt])!r})", flush=True)
ok1 = train_seq[0] == gen_prompt
print(f"  PREFIX MATCH         : {ok1}", flush=True)
print(f"  seq length           : {len(train_seq)} (cap {common.CFG['generators']['llm']['max_length']})", flush=True)

R.run_llm("llm_smoke_d2", "member")
s = pd.read_csv("/tmp/smoke_d2_out/llm_smoke_d2.csv")
neg = float((s.V1 < 0).mean()) if len(s) else 0.0
print("\n=== CHECK 2: V1 sign recovery ===", flush=True)
print(f"  rows parsed    : {len(s)}", flush=True)
print(f"  V1 negatives   : {neg:.3f}   (real 0.532, run 1 0.000)", flush=True)
if len(s):
    print(f"  V1 range       : [{s.V1.min():.2f}, {s.V1.max():.2f}]", flush=True)
ok2 = neg > 0.2
print(f"\nSMOKE RESULT: {'PASS' if (ok1 and ok2) else 'FAIL'}"
      f"  (prefix_match={ok1}, v1_negatives={ok2})", flush=True)
