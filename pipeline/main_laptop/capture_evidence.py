#!/usr/bin/env python
"""Render the real log files to PNG 'terminal captures' for the evidence folder.

This machine is headless, so these are faithful renderings of the actual log
text rather than photographs of a screen. The verbatim logs are copied alongside
them so the images can be checked against their source.
"""
import os, shutil
from PIL import Image, ImageDraw, ImageFont
from common import CFG, EXP

EV = os.path.abspath(os.path.join(os.path.dirname(EXP), CFG["paths"]["evidence"]))
RES = os.path.abspath(os.path.join(os.path.dirname(EXP), CFG["paths"]["results"]))
os.makedirs(EV, exist_ok=True)

BG, FG, HL = (24, 24, 28), (220, 220, 220), (120, 220, 140)
for cand in ["/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
             "/usr/share/fonts/TTF/DejaVuSansMono.ttf"]:
    if os.path.exists(cand):
        FONT = ImageFont.truetype(cand, 13); break
else:
    FONT = ImageFont.load_default()


def render(lines, out, title):
    lines = [title, "=" * len(title), ""] + lines
    w = min(max((len(l) for l in lines), default=80), 150)
    img = Image.new("RGB", (w * 8 + 24, len(lines) * 17 + 24), BG)
    d = ImageDraw.Draw(img)
    for i, l in enumerate(lines):
        d.text((12, 12 + i * 17), l[:w], font=FONT,
               fill=HL if (i < 2 or l.startswith("[")) else FG)
    img.save(out)
    print("  wrote", os.path.basename(out))


def tail(path, n=46, grep_out=("Loading weights", "loss_type", "FutureWarning",
                               "warnings.warn", "UserWarning", "Consider using")):
    if not os.path.exists(path):
        return ["(missing)"]
    ls = [l.rstrip() for l in open(path, errors="replace")
          if not any(g in l for g in grep_out) and l.strip()]
    return ls[-n:]


jobs = [
    (os.path.join(EXP, "run_generators.log"), "generator_training",
     "$ python run_generators.py   (tail of the live training log)"),
    (os.path.join(EXP, "bench_cpu.log"), "cpu_benchmark",
     "$ python bench_cpu.py   (hardware and serialisation benchmark)"),
    (os.path.join(EXP, "fetch_data.log"), "dataset_verification",
     "$ python fetch_data.py   (OpenML download and row/fraud verification)"),
    (os.path.join(EXP, "evaluate.log"), "evaluation",
     "$ python evaluate.py   (fidelity and privacy per protocol.md)"),
]
for src, name, title in jobs:
    if os.path.exists(src):
        render(tail(src), os.path.join(EV, f"{name}.png"), title)
        shutil.copy(src, os.path.join(EV, f"{name}.log"))

for f in ("splits_report.json", "generator_runs.json", "dataset_check.json",
          "bench_cpu.json", "bench_stage2.json"):
    p = os.path.join(EXP, f)
    if os.path.exists(p):
        shutil.copy(p, os.path.join(EV, f))
        render([l.rstrip() for l in open(p)][:46], os.path.join(EV, f.replace(".json", ".png")),
               f"$ cat {f}")
print("evidence written to", EV)
