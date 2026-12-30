"""Mac-native shared helpers: config, device, seeding, paths, environment capture.

Config = 03_week2_methodology/config.yaml (read-only, the pre-registered design) overlaid with
config_mac.yaml (speed, device and path settings only). Nothing here changes a hyper-parameter.
"""
import json, os, platform, random, subprocess, sys, time
import numpy as np, pandas as pd, yaml

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
MAC = yaml.safe_load(open(os.environ.get("CONFIG_MAC", os.path.join(REPO, "config_mac.yaml"))))
CFG = yaml.safe_load(open(os.path.join(REPO, MAC["base_config"])))
os.environ.setdefault("HF_HOME", os.path.join(REPO, MAC["paths"]["hf_cache"]))
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

VCOLS = [f"V{i}" for i in range(1, 29)]
COLS = VCOLS + ["Amount", "Class"]
F = VCOLS + ["Amount"]
RUN = os.path.abspath(os.environ.get("MAC_RUN_DIR", os.path.join(REPO, MAC["paths"]["runs"], "scratch")))
SPLITS = os.path.abspath(os.environ.get("MAC_SPLITS", os.path.join(REPO, MAC["paths"]["splits"])))
CKPT_DIR = os.path.join(REPO, MAC["paths"]["checkpoints"])


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


def set_threads():
    import torch
    torch.set_num_threads(MAC["threads"]["torch"])
    return torch.get_num_threads()


def device(kind):
    """kind: 'llm' or 'ctgan'. config_mac.yaml device.<kind>: auto | mps | cpu."""
    import torch
    want = MAC["device"][kind]
    if want == "auto":
        want = "mps" if torch.backends.mps.is_available() else "cpu"
    if want == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("config_mac.yaml asks for mps but torch.backends.mps.is_available() is False")
    return want


def seed_all(seed):
    """Seed python, numpy, torch (CPU) and MPS. MPS uses its own random stream, so a run on
    MPS is NOT bit-identical to the same seed on a Linux CPU; that is expected and recorded."""
    import torch
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)


def load_split(name, splits=None):
    return pd.read_csv(os.path.join(splits or SPLITS, f"{name}.csv"))


def row_to_text(row, dp):
    vals = [f"{row[c]:.{dp}f}" for c in F]
    vals.append(str(int(row["Class"])))
    return " ".join(vals)


def frame_to_texts(df, dp):
    return [row_to_text(r, dp) for _, r in df.iterrows()]


def text_to_row(text):
    """Identical to common.text_to_row: None if the generated line is malformed."""
    parts = text.strip().split()
    if len(parts) != len(COLS):
        return None
    try:
        vals = [float(p) for p in parts[:-1]]
    except ValueError:
        return None
    if not all(np.isfinite(vals)):
        return None
    if parts[-1] not in ("0", "1"):
        return None
    return dict(zip(COLS, vals + [int(parts[-1])]))


def equal_count(syn_dir, stages):
    """protocol.md D2: the smallest row count among the given synthetic sets, derived from the files."""
    c = {s: sum(1 for _ in open(os.path.join(syn_dir, f"{s}.csv"))) - 1 for s in stages}
    return min(c.values()), c


def capture_env(out_dir, extra=None):
    """Write hardware, versions, pip freeze and git commit into out_dir/env/."""
    import torch, transformers, ctgan, sklearn
    d = os.path.join(out_dir, "env"); os.makedirs(d, exist_ok=True)
    sh = lambda c: subprocess.run(c, shell=True, capture_output=True, text=True).stdout.strip()
    env = {"time": time.strftime("%Y-%m-%d %H:%M:%S"),
           "chip": sh("sysctl -n machdep.cpu.brand_string"),
           "cores_perf_eff": [sh("sysctl -n hw.perflevel0.physicalcpu"), sh("sysctl -n hw.perflevel1.physicalcpu")],
           "ram_gb": int(sh("sysctl -n hw.memsize")) / 2**30, "macos": platform.mac_ver()[0],
           "thermal": sh("pmset -g therm"), "python": platform.python_version(), "torch": torch.__version__,
           "transformers": transformers.__version__, "ctgan": ctgan.__version__, "sklearn": sklearn.__version__,
           "mps_available": torch.backends.mps.is_available(), "git_commit": sh(f"git -C {REPO} rev-parse HEAD"),
           "git_branch": sh(f"git -C {REPO} branch --show-current"), "git_dirty": bool(sh(f"git -C {REPO} status --porcelain")),
           "config_mac": MAC, "devices": {"llm": device("llm"), "ctgan": device("ctgan")},
           "note": "MPS random streams differ from CPU ones: results are not bit-identical to Linux."}
    env.update(extra or {})
    json.dump(env, open(os.path.join(d, "environment.json"), "w"), indent=2, default=str)
    open(os.path.join(d, "pip_freeze.txt"), "w").write(sh(f"{sys.executable} -m pip freeze"))
    return env
