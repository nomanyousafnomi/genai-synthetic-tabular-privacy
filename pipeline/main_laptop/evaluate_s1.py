#!/usr/bin/env python
"""S1 (EXPLORATORY, post-hoc): score the log_frequency=False CTGAN variant with
the same metrics, writing to a separate folder so no pre-registered table is
overwritten. See protocol.md, S1."""
import json, os
import evaluate as E
from common import load_split

SUB = os.path.join(E.RES, "sensitivity_s1")
os.makedirs(SUB, exist_ok=True)
E.RES, E.FIG = SUB, SUB
E.FAMS = {"CTGAN log_frequency=False (exploratory)": "ctgan_lf0"}

if __name__ == "__main__":
    member, test = load_split("member"), load_split("test")
    print("S1 EXPLORATORY — post-hoc sensitivity analysis, not pre-registered")
    out = {}
    E.fidelity(member, out)
    E.tstr(member, test, out)
    E.privacy(out)
    json.dump(out, open(os.path.join(SUB, "s1_results.json"), "w"), indent=2, default=str)
    print("\nwrote S1 results to", SUB)
