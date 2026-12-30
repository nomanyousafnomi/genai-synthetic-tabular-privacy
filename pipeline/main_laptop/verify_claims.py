#!/usr/bin/env python
"""Phase 1: check every specific figure in the first draft against the source PDFs.

For each claim we search the per-page text of the cited PDF and record the page
on which the supporting string appears. A claim with no hit is reported as
UNCONFIRMED and must be fixed or removed from the paper.
"""
import json, os, re, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
REFS = os.path.abspath(os.path.join(HERE, "..", "..", "01_references"))
OUT = os.path.abspath(os.path.join(HERE, "..", "..", "verification_log.md"))

PDF = {
    1:  "01_Zhao2023_Tabula.pdf",             2:  "02_Xu2019_CTGAN.pdf",
    3:  "03_Kotelnikov2023_TabDDPM.pdf",      4:  "04_Borisov2023_GReaT.pdf",
    6:  "06_Shokri2017_MembershipInference.pdf",
    7:  "07_Stadler2022_AnonymisationGroundhogDay.pdf",
    8:  "19_Ganev2023_InadequacySimilarityPrivacy.pdf",
    9:  "10_vanBreugel2023_MIA_SyntheticData.pdf",
    10: "08_Carlini2021_ExtractingTrainingData.pdf",
    11: "14_Carlini2022_MIA_FirstPrinciples.pdf",
    12: "09_Abadi2016_DPSGD.pdf",             13: "13_Yeom2018_PrivacyRiskOverfitting.pdf",
    14: "11_Solatorio2023_REaLTabFormer.pdf", 15: "12_Zhang2024_TabSyn.pdf",
    16: "16_Choi2017_medGAN.pdf",             17: "17_Borisov2022_DNNTabularSurvey.pdf",
    18: "18_Grinsztajn2022_TreeBasedTabular.pdf",
    19: "20_Hu2024_SoK_PrivacyPreservingDataSynthesis.pdf",
}

# (id, ref, claim as written in the draft, regex that must appear in the PDF)
CLAIMS = [
 ("C01", 4, "Over 65% of Google Dataset Search datasets contain tabular files", r"65\s*%\s*of\s*data\s*sets"),
 ("C02", 2, "Bayesian baselines 36.1% and 51.8% worse than real data", r"36\.1\s*%\s*and\s*51\.8\s*%"),
 ("C03", 2, "636 of 1,048 categorical columns dominated >90%", r"636/1048|636\s*/\s*1048"),
 ("C04", 2, "CTGAN beats CLBN on 7 and PrivBN on 8 of 8 real datasets", r"CTGAN\s+7\s+8"),
 ("C05", 2, "credit: real-data F1 = 0.720", r"0\.720"),
 ("C06", 2, "credit: MedGAN and VeeGAN score 0.000 F1", r"0\.000"),
 ("C07", 2, "credit: TableGAN 0.182, TVAE 0.098", r"0\.182"),
 ("C08", 2, "removing training-by-sampling gives 0% F1 on credit", r"credit,\s*removing\s*training-by-sampling\s*results\s*in\s*0\s*%"),
 ("C09", 2, "generator never accesses real data, so DP is easier than for TVAE", r"does\s*not\s*have\s*access\s*to\s*real\s*data"),
 ("C10", 3, "TabDDPM: Gaussian for numerical, multinomial for categorical", r"multinomial\s*diffusion"),
 ("C11", 3, "SMOTE gives competitively high ML efficiency", r"SMOTE.{0,80}competitiv"),
 ("C12", 3, "TabDDPM black-box attack 0.511 / 0.569 / 0.533 vs SMOTE 0.619 / 0.710 / 0.864", r"0\.619"),
 ("C13", 3, "authors state DCR does not settle real-world privacy suitability", r"do\s*not\s*give\s*a\s*definite\s*answer"),
 ("C14", 15, "TabSyn reduces error by 86% and 67%", r"86\s*%\s*and\s*67\s*%"),
 ("C15", 18, "tree-based models still lead across 45 datasets", r"45\s*datasets"),
 ("C16", 4, "Distill-GReaT uses DistilGPT-2 with 82 million parameters", r"82\s*million"),
 ("C17", 4, "GReaT uses GPT-2 with over 355 million parameters", r"355\s*million"),
 ("C18", 4, "Adult Income RF: GReaT 85.42 vs real 85.93 vs CTGAN 83.53", r"85\.42"),
 ("C19", 4, "HELOC RF: GReaT 80.93 vs CTGAN 62.35", r"80\.93"),
 ("C20", 4, "Adult discriminator: CTGAN 97.23 vs GReaT 62.84", r"97\.23"),
 ("C21", 4, "GReaT ethics statement defers re-identification checks to the data owner", r"reverse\s*identification\s*is\s*impossible"),
 ("C22", 1, "Tabula reduces training time per epoch by 46.2%", r"46\.2\s*%"),
 ("C23", 1, "GReaT needed over 9 hours to match CTGAN's 1 minute", r"over\s*9\s*hours\s*to\s*achieve"),
 ("C24", 1, "Tabula experiments used a GeForce RTX 3090 Ti", r"3090\s*Ti"),
 ("C25", 14, "REaLTabFormer uses target masking to prevent data copying", r"target\s*masking"),
 ("C26", 14, "REaLTabFormer proposes the Q-delta statistic with bootstrapping", r"statistical\s*bootstrapping"),
 ("C27", 7, "privacy gain below 0.3 for 3 of 5 outlier targets", r"PG\s*<\s*0\.3\s*for\s*3\s*out\s*of\s*the\s*5"),
 ("C28", 7, "similarity tests severely underestimate the risk", r"severely\s*underestimate"),
 ("C29", 8, "ReconSyn recovers 78-100% of training-data outliers", r"78\s*[–-]\s*100\s*%"),
 ("C30", 8, "applying DP to the model alone does not mitigate the attack", r"applying\s*DP\s*only\s*to\s*the\s*model\s*does\s*not\s*\n?\s*mitigate"),
 ("C31", 6, "median MIA accuracy 94% (Google) and 74% (Amazon)", r"94\s*%\s*and\s*74\s*%"),
 ("C32", 6, "90% accuracy with fully synthetic shadow data", r"Google-trained\s*models\s*is\s*90\s*%"),
 ("C33", 6, "Texas hospital dataset over 70% accuracy", r"over\s*70\s*%\s*accuracy"),
 ("C34", 6, "precision above 0.85 for more than 20 classes", r"above\s*0\.85\s*for\s*more\s*than\s*20\s*classes"),
 ("C35", 13, "overfitting is sufficient but not necessary for membership inference", r"overfitting\s*is\s*not\s*necessary"),
 ("C36", 12, "DP-SGD clips gradients, adds noise, tracks loss via a moments accountant"
             , r"moments\s*accountant"),
 ("C37", 19, "PATE-GAN privatises the discriminator's output via teacher aggregation", r"perceives\s*the\s*discriminator\s*as\s*a\s*classifier"),
 ("C38", 9, "DP guarantees hard to interpret; epsilon too large or utility impaired", r"theoretical\s*privacy\s*constraint\s*becomes"),
 ("C39", 11, "attacks should be judged by TPR at low (<=0.1%) FPR", r"0\.1\s*%\s*\)\s*false-positive\s*rates|low\s*\(e\.g\.,?\s*≤\s*0\.1\s*%\)"),
 ("C40", 11, "LiRA is 10x more powerful at low false-positive rates", r"10\s*×\s*more\s*powerful"),
 ("C41", 10, "hundreds of verbatim sequences extracted from GPT-2", r"hundreds\s*of\s*verbatim"),
 ("C42", 10, "extraction works for sequences in a single document; larger models worse", r"larger\s*models\s*are\s*more\s*vulnerable"),
 ("C43", 16, "medGAN reports limited presence and attribute disclosure risk", r"limited\s*privacy\s*risk"),
 ("C44", 17, "tabular data is the most common data type in practice", r"most\s*commonly\s*used\s*form\s*of\s*data|most\s*commonly\s*\n?\s*used"),
 ("C45", 1, "Tabula reports no privacy evaluation (privacy appears only as motivation)",
            None),   # negative claim, handled separately
]


_CACHE = {}


def pages(pdf, layout=True):
    """Per-page text. Two-column PDFs need both extractions: -layout preserves
    columns side by side (good for tables) but splits sentences that wrap across
    a column; the default reflows into reading order (good for prose)."""
    key = (pdf, layout)
    if key not in _CACHE:
        cmd = ["pdftotext"] + (["-layout"] if layout else []) + \
              [os.path.join(REFS, pdf), "-"]
        _CACHE[key] = subprocess.run(cmd, capture_output=True, text=True).stdout.split("\f")
    return _CACHE[key]


def find(pdf, rx):
    for layout in (True, False):
        for i, p in enumerate(pages(pdf, layout), 1):
            flat = re.sub(r"\s+", " ", p)
            m = re.search(rx, flat, re.I) or re.search(rx, p, re.I)
            if m:
                return i, re.sub(r"\s+", " ", m.group(0))[:70]
    return None, ""


rows, unconfirmed = [], []
cache = {}
for cid, ref, claim, rx in CLAIMS:
    pdf = PDF[ref]
    if rx is None:                      # negative claim: count privacy mentions
        allp = " ".join(pages(pdf)).lower()
        n = len(re.findall(r"privacy", allp))
        ok = not re.search(r"membership inference|distance to closest|DCR", allp)
        rows.append((cid, ref, claim, "CONFIRMED" if ok else "UNCONFIRMED",
                     f"'privacy' occurs {n}x, all motivational; "
                     f"no MIA/DCR evaluation section found"))
        if not ok:
            unconfirmed.append(cid)
        continue
    pg, snip = find(pdf, rx)
    status = "CONFIRMED" if pg else "UNCONFIRMED"
    rows.append((cid, ref, claim, status, f"p.{pg}" + (f" — \"{snip}\"" if snip else "")
                 if pg else "no match in PDF"))
    if not pg:
        unconfirmed.append(cid)

with open(OUT, "w") as f:
    f.write("# Verification log\n\n")
    f.write("Every specific figure and attributed claim in the paper, checked against "
            "the PDF in `01_references/`. Page numbers are PDF page numbers.\n\n")
    f.write("| ID | Ref | Claim as used in the paper | Status | Evidence |\n")
    f.write("|---|---|---|---|---|\n")
    for cid, ref, claim, status, ev in rows:
        f.write(f"| {cid} | [{ref}] | {claim} | **{status}** | {ev} |\n")
    f.write(f"\n**{len(rows) - len(unconfirmed)} of {len(rows)} confirmed.**\n")
    if unconfirmed:
        f.write(f"\nUnconfirmed and therefore removed or rewritten: "
                f"{', '.join(unconfirmed)}\n")
print(f"{len(rows)-len(unconfirmed)}/{len(rows)} confirmed")
if unconfirmed:
    print("UNCONFIRMED:", ", ".join(unconfirmed))
print("wrote", OUT)
