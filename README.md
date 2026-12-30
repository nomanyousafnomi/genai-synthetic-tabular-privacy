# GenAI-Powered Synthetic Tabular Data Generation for Privacy-Preserving Machine Learning

**Noman Yousaf** · MSc Computer Science and Technology, Ulster University
COM748 Masters Research Project · Supervisor: Dr Najm Us Sama

---

## ▶️ Start here: [`Project_Notebook.ipynb`](Project_Notebook.ipynb)

The **whole project is in one notebook**, in the order it was done. Each step has a short explanation, the code and the results:

1. Download the data (ULB Credit Card Fraud, OpenML id 1597)
2. Remove duplicates and split into member / non-member / test / shadow sets
3. Turn table rows into text for the language model
4. Train **CTGAN** and generate synthetic data
5. Fine-tune **DistilGPT-2** and generate synthetic data
6. Check the synthetic data: **realistic?** (KS, correlations) · **useful?** (Train-Synthetic-Test-Real, PR-AUC) · **safe?** (shadow-model membership inference) · **copied?** (memorisation check)
7. Compare with the paper's numbers

The notebook already contains its outputs, so GitHub shows every table and chart. A PDF copy is in [`Project_Notebook.pdf`](Project_Notebook.pdf).

## Main findings

| | CTGAN | DistilGPT-2 | Real data |
|---|---|---|---|
| Fraud detector trained on it (Random Forest PR-AUC) | 0.011 | **0.618** | 0.720 |
| Membership attack AUC (0.5 = coin flip) | 0.526 | 0.541 | – |
| Share of synthetic rows that are fraud (real: 10%) | 41% | 2.6% | – |

*Numbers from the paper's pre-registered run. The notebook's re-run on a MacBook gives close but not identical numbers, and its section 11 compares them.*

- The language model produced far more **useful** fraud data than CTGAN.
- The membership attack was **close to chance** for both. That bounds one attack only; it does not prove the data is safe.
- The language model did **not copy** its training rows.

## Run it

```bash
python3.13 -m venv .venv
.venv/bin/pip install -r requirements.txt ipykernel nbconvert
.venv/bin/jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 Project_Notebook.ipynb
```

About 20–30 minutes on an Apple Silicon Mac (it uses the GPU when one is available). The dataset downloads into `data/`, which is not committed.

## What else is here

| Folder | Contents |
|---|---|
| `pipeline/main_laptop/` | The original pre-registered pipeline (CPU): `fetch_data.py` → `make_splits.py` → `run_generators.py` → `evaluate.py` → `memorisation_check.py`, with `config.yaml` and the evaluation protocol `protocol.md` |
| `pipeline/mac_replication/` | Replication on Apple Silicon and the exploratory robustness tests (11 seeds, up to 100 shadow models, 8–64 epochs, larger training sets, DP-SGD), with their own protocol `protocol_t2.md` |
| `results/main_run/` | Result tables and figures from the pre-registered run |
| `results/mac_robustness/` | Replication report, robustness tables and figure |

The scripts in `pipeline/` are kept as they were run, inside a larger project layout. The notebook is the self-contained version that runs from this folder.

## Recorded deviations

- **D1:** 9,144 exact duplicate rows were removed before splitting, because OpenML's copy has no `Time` column.
- **D2:** a mismatch between the training and generation prefix in the language model was fixed, and all language-model runs were repeated.
- **C1:** CTGAN's 41% fraud share comes from its default `log_frequency=True`.
