#!/usr/bin/env python
"""Tier 2 splits (EXPLORATORY). Output in .cache/t2_splits/ (gitignored, regenerable).

  t2_splits.py shadows100 : runs the TRACKED make_splits.py unchanged from a copy whose config.yaml
                            differs only in n_shadows=100 and shadow_offsets=101*i (protocol_t2 T2.2);
                            requires every tracked split to be reproduced byte-identically.
  t2_splits.py sizes      : T2.6 member sets of 1,880 and 3,760 rows (94 fraud) and their shadow sets.
"""
import filecmp, json, os, shutil, subprocess, sys
import numpy as np, pandas as pd
import mac_common as M

OUT = os.path.join(M.REPO, ".cache", "t2_splits")
SRC = os.path.join(M.REPO, "03_week2_methodology")
TRACKED = os.path.join(SRC, "data", "splits")
what = sys.argv[1]

if what == "shadows100":
    cp = os.path.join(OUT, "shadows100", "03_week2_methodology")
    if not os.path.exists(os.path.join(cp, "data", "splits", "shadow99_nonmember.csv")):
        if os.path.exists(cp):
            raise SystemExit(f"{cp} exists but is incomplete; inspect it (not deleted automatically)")
        os.makedirs(os.path.join(cp, "experiments")); os.makedirs(os.path.join(cp, "data"))
        shutil.copytree(os.path.join(SRC, "code"), os.path.join(cp, "code"), ignore=shutil.ignore_patterns("__pycache__"))
        os.symlink(os.path.join(SRC, "data", "raw"), os.path.join(cp, "data", "raw"))
        s = open(os.path.join(SRC, "config.yaml")).read()
        for a, b in [("  n_shadows: 2", "  n_shadows: 100                      # T2.2 DERIVED COPY (was 2)"),
                     ("  shadow_offsets: [101, 202]          # one per shadow generator",
                      "  shadow_offsets: [" + ", ".join(str(101 * i) for i in range(1, 101)) + "]   # T2.2 DERIVED COPY")]:
            assert s.count(a) == 1, a
            s = s.replace(a, b)
        open(os.path.join(cp, "config.yaml"), "w").write("# T2.2 DERIVED COPY of config.yaml: only n_shadows and shadow_offsets differ\n" + s)
        p = subprocess.run([sys.executable, "code/make_splits.py"], cwd=cp, capture_output=True, text=True)
        open(os.path.join(OUT, "shadows100", "make_splits.log"), "w").write(p.stdout + p.stderr)
        assert p.returncode == 0, "make_splits.py failed: see make_splits.log"
    same = {f: filecmp.cmp(os.path.join(cp, "data", "splits", f), os.path.join(TRACKED, f), shallow=False)
            for f in sorted(os.listdir(TRACKED))}
    n = len([f for f in os.listdir(os.path.join(cp, "data", "splits")) if f.startswith("shadow")])
    rep = {"tracked_reproduced_identically": same, "shadow_files": n, "ok": all(same.values()) and n == 200}
    json.dump(rep, open(os.path.join(OUT, "shadows100", "check.json"), "w"), indent=2)
    print(json.dumps(rep, indent=2)); sys.exit(0 if rep["ok"] else 1)

elif what == "sizes":
    CFG = M.CFG
    df = pd.read_csv(os.path.join(M.REPO, M.MAC["paths"]["raw_csv"]))
    df["Class"] = df["Class"].astype(str).map({"0": 0, "1": 1}).astype(int)
    df = df[M.COLS]; df = df[~df.duplicated(keep="first")].reset_index(drop=True)
    assert len(df) == 275663 and df.Class.sum() == 473
    rng = np.random.default_rng(CFG["seeds"]["split"])                     # the make_splits.py stream
    fraud_idx = rng.permutation(df.index[df["Class"] == 1].to_numpy())
    non_idx = rng.permutation(df.index[df["Class"] == 0].to_numpy())
    S = CFG["splits"]
    used_n = S["member"]["nonfraud"] + S["nonmember"]["nonfraud"] + S["test"]["nonfraud"] + S["shadow_pool"]["nonfraud"]  # 74,640
    mem_f, mem_n = fraud_idx[:94], non_idx[:846]
    non_set = set(fraud_idx[94:188]) | set(non_idx[846:10152])
    test_set = set(fraud_idx[188:282]) | set(non_idx[10152:64488])
    pool_f, pool_n = fraud_idx[282:470], non_idx[64488:74640]
    maxextra = 3760 - 940                                                   # 2,820
    extra_mem = non_idx[used_n:used_n + maxextra]                           # nested: first 940 for 1,880
    extra_pool = non_idx[used_n + maxextra:used_n + 2 * maxextra]
    tracked_member = pd.read_csv(os.path.join(TRACKED, "member.csv"))
    key = lambda d: set(map(tuple, d[M.COLS].round(6).to_numpy()))
    assert key(df.loc[np.concatenate([mem_f, mem_n])]) == key(tracked_member), "member reconstruction mismatch"
    rep = {}
    for size in (1880, 3760):
        d = os.path.join(OUT, f"size{size}"); os.makedirs(d, exist_ok=True)
        ex = size - 940
        m_idx = np.concatenate([mem_f, mem_n, extra_mem[:ex]])
        sh = np.random.default_rng(42); sh.shuffle(m_idx)
        member = df.loc[m_idx].reset_index(drop=True)
        pf, pn = pool_f, np.concatenate([pool_n, extra_pool[:ex]])
        parts = {"member": set(m_idx.tolist()), "nonmember": non_set, "test": test_set,
                 "pool": set(pf.tolist()) | set(pn.tolist())}
        names = list(parts)
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                assert not (parts[a] & parts[b]), f"index overlap {a}|{b} at size {size}"
        member.to_csv(os.path.join(d, "member.csv"), index=False)
        shutil.copy(os.path.join(TRACKED, "nonmember.csv"), d); shutil.copy(os.path.join(TRACKED, "test.csv"), d)
        assert not (key(member) & key(pd.read_csv(os.path.join(d, "nonmember.csv")))), "content overlap member|nonmember"
        assert not (key(member) & key(pd.read_csv(os.path.join(d, "test.csv")))), "content overlap member|test"
        info = {"member_rows": int(len(member)), "member_fraud": int(member.Class.sum()),
                "fraud_share": round(float(member.Class.mean()), 4), "pool_fraud": int(len(pf)), "pool_nonfraud": int(len(pn))}
        for s in range(2):
            r = np.random.default_rng(101 * (s + 1))
            f, n = r.permutation(pf), r.permutation(pn)
            smi = np.concatenate([f[:94], n[:size - 94]]); r.shuffle(smi)
            sni = np.concatenate([f[94:188], n[size - 94:size - 94 + 9306]]); r.shuffle(sni)
            assert len(sni) == 9400 and not (set(smi.tolist()) & set(sni.tolist()))
            df.loc[smi].reset_index(drop=True).to_csv(os.path.join(d, f"shadow{s}_member.csv"), index=False)
            df.loc[sni].reset_index(drop=True).to_csv(os.path.join(d, f"shadow{s}_nonmember.csv"), index=False)
            info[f"shadow{s}"] = {"member_rows": int(len(smi)), "nonmember_rows": int(len(sni))}
        rep[size] = info
        print(size, info, flush=True)
    json.dump(rep, open(os.path.join(OUT, "sizes_check.json"), "w"), indent=2)
