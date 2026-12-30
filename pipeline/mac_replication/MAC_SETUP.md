# Setting the project up on an Apple Silicon Mac

How to get this repository working on a fresh Apple Silicon Mac (M1 or later),
rebuild the paper, and run a replication of the experiments without touching
anything that was produced on Linux.

## Ground rules: read these first

1. **The submitted paper must not change.** The file uploaded to Blackboard is
   `05_week4_writeup/submission/rubric_candidate/Yousaf_Noman_B01049710.pdf`,
   recorded in `SUBMISSION_RECORD.md` with its SHA-256 and the tag
   `submitted-2026-11-11`. Never rebuild over it, edit it, or move it. Every
   rebuild on the Mac goes to a path outside `05_week4_writeup/submission/`.
2. **Mac experiments go only in `mac_runs/`.** Every pipeline script writes to
   paths relative to its own folder. If you run them from the repository's own
   `03_week2_methodology/`, they **overwrite the Linux results** in
   `03_week2_methodology/experiments/` and `04_week3_evaluation/`. Section 6
   shows how to run them from a copy inside `mac_runs/`, where every output
   stays inside that folder.
3. **Mac results are a replication, not a replacement.** The paper reports the
   Linux run (Intel i7-4702HQ, CPU only, PyTorch 2.14.1+cpu). Mac numbers are
   expected to differ, because a different CPU architecture, BLAS library and
   PyTorch build change floating-point order and therefore training. They are
   evidence about reproducibility, never a substitute for a figure in the paper.

## 1. Command-line tools and Homebrew

```sh
xcode-select --install          # Apple's command-line tools (includes git)
/bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
# follow the "Next steps" Homebrew prints, which add it to your PATH:
echo 'eval "$(/opt/homebrew/bin/brew shellenv)"' >> ~/.zprofile
eval "$(/opt/homebrew/bin/brew shellenv)"
brew install git python@3.13 poppler
```

`poppler` provides `pdfinfo`, `pdffonts`, `pdftotext` and `pdftoppm`, which the
checks below use.

## 2. Get the repository

The repository is **private** and must stay private: `01_references/` holds 29
papers by other authors, and the splits are derived from a third-party dataset.

```sh
mkdir -p ~/Projects && cd ~/Projects
git clone git@github.com:<your-username>/<private-repo-name>.git dissertation
cd dissertation
git checkout master
git tag                                  # expect: pre-rubric, submitted-2026-11-11
shasum -a 256 05_week4_writeup/submission/rubric_candidate/Yousaf_Noman_B01049710.pdf
```

The hash must equal the one in `SUBMISSION_RECORD.md`
(`f082f730…77c4e9e3`). If it does not, stop: the clone is not the submitted
state.

## 3. Python virtual environment

```sh
cd ~/Projects/dissertation
/opt/homebrew/bin/python3.13 -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -r mac_setup/requirements_mac.txt
.venv/bin/python -c "import torch, ctgan, transformers, docx; print(torch.__version__, torch.backends.mps.is_available())"
```

Use `mac_setup/requirements_mac.txt`, not the top-level `requirements.txt`.
The top-level file pins `torch==2.14.1+cpu`, a Linux and Windows build that does
not exist for macOS. `.venv/` is ignored by git, so it is never committed.

## 4. LibreOffice and fonts, for building the PDF

```sh
brew install --cask libreoffice
brew install --cask font-liberation        # Liberation Serif, as used on Linux
```

The `soffice` command lives inside the app bundle:

```sh
SOFFICE=/Applications/LibreOffice.app/Contents/MacOS/soffice
"$SOFFICE" --version
```

**A font note that matters for the page count.** The paper requests
*Times New Roman*. Linux had no Times New Roman, so LibreOffice substituted
Liberation Serif, and that is what the submitted PDF embeds. macOS ships Times
New Roman, so the Mac build will use it instead. Liberation Serif is
metric-compatible with Times New Roman (same character widths), so the layout
should match, but this must be checked, not assumed (section 5).

## 5. Rebuild the paper (to a scratch location only)

The paper can be rebuilt from tracked files alone: the build scripts in
`05_week4_writeup/_build/`, the figures in `04_week3_evaluation/figures/`, the
numbers in `05_week4_writeup/_build/paper2_results.py`, and `references.bib`.
It needs **no** raw data, cache or model. This was verified on Linux from a
fresh clone at tag `submitted-2026-11-11`: the rebuilt text matched the
submitted PDF on all 8 pages.

```sh
cd ~/Projects/dissertation/05_week4_writeup/_build
OUT=~/Projects/dissertation/mac_runs/paper_rebuild
mkdir -p "$OUT"
../../.venv/bin/python renumber.py        # regenerates paper2_content.py (should be unchanged)
../../.venv/bin/python render.py "$OUT/paper.docx"
/Applications/LibreOffice.app/Contents/MacOS/soffice --headless --convert-to pdf --outdir "$OUT" "$OUT/paper.docx"
cd ~/Projects/dissertation && git status --short   # must print nothing outside mac_runs/
```

`renumber.py` rewrites `paper2_content.py` and `05_week4_writeup/references_cited.bib`
in place. On an unchanged checkout it writes them byte-identically, so `git
status` stays clean. If it shows a change, run `git diff` to see why, then
`git checkout -- <file>` to restore it. Do not commit it.

### Check the Mac build against the Linux build

```sh
SUB=05_week4_writeup/submission/rubric_candidate/Yousaf_Noman_B01049710.pdf
NEW=mac_runs/paper_rebuild/paper.pdf
pdfinfo "$SUB" | grep Pages          # 8  (Linux build, as submitted)
pdfinfo "$NEW" | grep Pages          # must also be 8
pdffonts "$NEW"                      # every font: emb = yes
for p in 1 2 3 4 5 6 7 8; do
  a=$(pdftotext -f $p -l $p "$SUB" - | shasum); b=$(pdftotext -f $p -l $p "$NEW" - | shasum)
  [ "$a" = "$b" ] && echo "page $p: same text" || echo "page $p: DIFFERENT line breaks or text"
done
```

* **8 pages, all "same text":** the Mac toolchain reproduces the paper.
* **8 pages, some pages "DIFFERENT":** fonts or hyphenation broke lines
  differently. Compare `pdftoppm -r 60 -png` images of both PDFs. The content is
  the same and only the layout moved.
* **More than 8 pages:** the Mac font layout is longer. That does not affect
  the submitted file. To build with exactly the Linux fonts, temporarily disable
  Times New Roman in Font Book so LibreOffice substitutes Liberation Serif, then
  rebuild.

The binary PDF will never be byte-identical (LibreOffice embeds a creation
time). Compare page counts and text, not file hashes.

## 6. Replicating the experiments on the Mac (inside `mac_runs/` only)

`mac_runs/` should be **ignored by git** so that Mac outputs never mix with
the Linux record. Add this line to `.gitignore` before you start (or commit
selected Mac results deliberately later, under `mac_runs/` only):

```
mac_runs/
```

### 6.1 Make an isolated copy of the code

Copy the code, config and protocol only. Do **not** copy `experiments/`, because
`run_generators.py` skips any stage whose synthetic CSV already exists, and a
copied CSV would silently prevent the replication.

```sh
cd ~/Projects/dissertation
R=mac_runs/replication_$(date +%Y%m%d)
mkdir -p $R/03_week2_methodology/experiments $R/04_week3_evaluation/{results,figures,evidence} $R/05_week4_writeup/_build
cp -R 03_week2_methodology/code 03_week2_methodology/config.yaml 03_week2_methodology/protocol.md $R/03_week2_methodology/
rm -rf $R/03_week2_methodology/code/__pycache__
```

All scripts resolve their paths relative to `$R/03_week2_methodology/`, so every
output lands under `$R/`:

| Output | Lands in |
|---|---|
| raw dataset | `$R/03_week2_methodology/data/raw/` |
| splits | `$R/03_week2_methodology/data/splits/` |
| synthetic CSVs, logs, JSON | `$R/03_week2_methodology/experiments/` |
| results CSVs, figures, evidence | `$R/04_week3_evaluation/` |
| `paper2_results.py` (from `make_results.py`) | `$R/05_week4_writeup/_build/` |
| Hugging Face model cache | `$R/.cache/hf/` |

### 6.2 Download the dataset from OpenML and verify it

```sh
V=~/Projects/dissertation/.venv/bin/python
cd ~/Projects/dissertation/$R
$V 03_week2_methodology/code/fetch_data.py      # OpenML data_id 1597; prints VERIFIED (284,807 rows, 492 frauds)
$V 03_week2_methodology/code/make_splits.py     # dedup to 275,663 / 473, disjoint partition
```

Check that the Mac splits equal the Linux ones before training anything:

```sh
for f in member nonmember test shadow0_member shadow0_nonmember shadow1_member shadow1_nonmember; do
  cmp -s 03_week2_methodology/data/splits/$f.csv ~/Projects/dissertation/03_week2_methodology/data/splits/$f.csv \
    && echo "$f: identical" || echo "$f: DIFFERS"
done
```

If a split differs (for example from a different pandas version or a changed
OpenML file), record that. It is a finding of the replication, and it means the
generators are trained on different data.

### 6.3 Train and evaluate

Do not run `bench_cpu.py` on the Mac. It reads `/proc/cpuinfo` and calls
`lscpu`, which exist only on Linux, so it fails on macOS. It only measured
throughput to size the Linux experiment, and its settings are already fixed in
`config.yaml`. Record the Mac hardware instead:

```sh
sysctl -n machdep.cpu.brand_string hw.physicalcpu hw.memsize > 03_week2_methodology/experiments/mac_hardware.txt
```

`config.yaml` keeps `torch_threads: 4`, the Linux setting. Leave it unchanged
for a like-for-like replication.

```sh
$V 03_week2_methodology/code/run_generators.py   # CTGAN x3, DistilGPT-2 x3: the long step
$V 03_week2_methodology/code/evaluate.py
$V 03_week2_methodology/code/run_ctgan_lf0.py    # S1 (exploratory)
$V 03_week2_methodology/code/evaluate_s1.py
$V 03_week2_methodology/code/bootstrap_ci.py
$V 03_week2_methodology/code/memorisation_check.py
```

Do **not** use `run_all.sh`: it changes directory to two levels above itself
and calls `.venv/bin/python` there, which inside `mac_runs/` does not exist.
Keep the Mac plugged in and stop it sleeping during training
(`caffeinate -dims` in a second terminal). `run_generators.py` is resumable.

Training uses the CPU, as on Linux, because the code does not request MPS.
Keep it that way for a like-for-like replication. A GPU (MPS) run would be a
separate experiment in its own `mac_runs/` subfolder.

### 6.4 Compare with the Linux results

```sh
diff <(cat 04_week3_evaluation/results/tstr_results.csv) \
     ~/Projects/dissertation/04_week3_evaluation/results/tstr_results.csv
```

Report the Mac numbers next to the Linux ones and say they come from a
replication. Differences in the language-model results are expected and are
themselves evidence about run-to-run variation (future-work item 1 in the
paper). Never copy a Mac file into `03_week2_methodology/`,
`04_week3_evaluation/` or `05_week4_writeup/`.

## 7. What is not in git (and why that is fine)

| Not tracked | Where it comes from on the Mac |
|---|---|
| `.venv/` | section 3 |
| `03_week2_methodology/data/raw/` (OpenML download, ~208 MB) | `fetch_data.py` (section 6.2), only needed for a replication |
| `.cache/` (Hugging Face DistilGPT-2 weights, ~340 MB) | downloaded automatically on first training run |
| `__pycache__/` | created automatically |
| trained model weights | never kept; regenerated by training |

Rebuilding the paper, its figures and its tables needs none of these.

## 8. Native Mac pipeline (added 2026-11-15; supersedes the copy-based workflow of section 6)

Section 6 replicates by running copies of the Linux scripts inside `mac_runs/`. The native
pipeline replaces that with one device-aware chain that never touches the Linux results:

```sh
cd ~/Projects/dissertation
.venv/bin/pip install -r mac_setup/requirements_mac.txt      # as in section 3
caffeinate -dimsu ./run_all_mac.sh                            # -> mac_native_runs/<timestamp>/
```

What it does, in order: environment capture (`env/`), smoke test, data check (it downloads from
OpenML if the raw CSV is missing), splits check (must be byte-identical to the tracked splits),
3 CTGAN, 3 DistilGPT-2, the pre-registered evaluation, S1, bootstrap intervals, the memorisation
check, and a comparison with Linux and Stage A (`compare_linux_stageA.csv`).

* **Device:** `config_mac.yaml` `device.llm` / `device.ctgan` = `auto | mps | cpu`.
  `PYTORCH_ENABLE_MPS_FALLBACK=1` is set, and every stage logs the device it used.
* **Speed settings only:** threads 4, sklearn `n_jobs` 12, float32, generation batch 32, all
  measured (`mac_native_runs/HARDWARE.md`). No pre-registered hyper-parameter is changed.
* **No hard-coded truncation:** the D2 equal-count is derived from the synthetic files (the Linux
  `bootstrap_ci.py` and `make_results.py` hard-code 932).
* **Resumable:** every step skips finished work. LLM training resumes from
  `.cache/mac_ckpt/<run>/<stage>.pt` (gitignored, one file per stage, overwritten in place).
  Re-run the same command with the run folder to continue.
* **Not bit-identical to Linux:** MPS uses its own random streams, so the generators' outputs
  differ from the Linux run even with the same seeds. Compare by tolerance and across seeds
  (`mac_native_runs/REPORT.md`), never by hash.
