"""Shared helpers: config, paths, serialisation, split loading."""
import os, numpy as np, pandas as pd, yaml

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
os.environ.setdefault("HF_HOME", os.path.abspath(os.path.join(ROOT, "..", ".cache", "hf")))
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

CFG = yaml.safe_load(open(os.path.join(ROOT, "config.yaml")))
EXP = os.path.join(ROOT, CFG["paths"]["experiments"])
SPLITS = os.path.join(ROOT, "data", "splits")
VCOLS = [f"V{i}" for i in range(1, 29)]
COLS = VCOLS + ["Amount", "Class"]
DP = CFG["generators"]["llm"]["decimals"]


def set_threads():
    import torch
    torch.set_num_threads(CFG["hardware"]["torch_threads"])
    return torch.get_num_threads()


def load_split(name):
    return pd.read_csv(os.path.join(SPLITS, f"{name}.csv"))


def row_to_text(row):
    """Compact serialisation: values only, fixed column order, space separated."""
    vals = [f"{row[c]:.{DP}f}" for c in VCOLS + ["Amount"]]
    vals.append(str(int(row["Class"])))
    return " ".join(vals)


def frame_to_texts(df):
    return [row_to_text(r) for _, r in df.iterrows()]


def text_to_row(text):
    """Inverse. Returns None if the generated line is malformed."""
    parts = text.strip().split()
    if len(parts) != len(COLS):
        return None
    try:
        vals = [float(p) for p in parts[:-1]]
    except ValueError:
        return None
    if not all(np.isfinite(vals)):
        return None
    cls = parts[-1]
    if cls not in ("0", "1"):
        return None
    return dict(zip(COLS, vals + [int(cls)]))
