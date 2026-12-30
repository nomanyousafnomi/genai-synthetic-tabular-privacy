# Hardware profile and speed tuning (measured 2026-11-15)

## Machine

| | Measured | Source |
|---|---|---|
| Chip | Apple M5 Pro | `sysctl machdep.cpu.brand_string` |
| CPU cores | 18: 6 in performance level 0, 12 in performance level 1 | `sysctl hw.perflevel0/1.physicalcpu` |
| GPU cores | 20, Metal 4 | `system_profiler SPDisplaysDataType` |
| Unified memory | 64 GB (68,719,476,736 bytes) | `sysctl hw.memsize` |
| macOS | 27.2 (26B8119) | `sw_vers` |
| Free disk | 828 GB of 927 GB | `df -h /` |
| Thermal | no thermal or performance warning recorded | `pmset -g therm` |
| Memory pressure | 94% free when idle; 84% free with 3 concurrent training jobs | `memory_pressure` |
| Python / PyTorch | 3.13.18 / 2.14.1 (arm64 PyPI) | |
| transformers / ctgan / scikit-learn / numpy | 5.20.2 / 0.12.1 / 1.9.1 / 2.5.4 | |
| MPS available | True | `torch.backends.mps.is_available()` |

## Speed settings (only those that do not change the experiment)

Raw results are in `tuning/*.json` and `tuning/*.log`, produced by `tuning/tune.py`.

| Setting | Measured | Chosen |
|---|---|---|
| torch threads | MPS LLM training 0.128–0.130 s/step for 2, 4, 6, 12 and 18 threads (insensitive). CTGAN 100 epochs on CPU: 6.99 / **3.63** / 3.96 / 5.19 / 7.03 s for 2 / 4 / 6 / 12 / 18 threads; on MPS 4.5–4.7 s | **4** |
| sklearn `n_jobs` (RF 200 trees, fit on 940 rows, predict 54,430) | 0.31 / 0.15 / 0.14 / **0.13** / 0.16 s for 1 / 4 / 6 / 12 / 18. Predictions identical for every value | **12** |
| Generation batch size (Stage A checkpoint, 512 rows) | 49.6 / 62.8 / 67.8 / 73.3 rows/s for 32 / 64 / 128 / 256. Greedy decoding token-identical to batch 32 at every size. MPS memory 1.1–4.2 GB | **32, unchanged.** Under the pre-registered 12-pass cap, a larger batch generates more raw rows per pass, which changes how often a model is truncated (D2). That is a change to the experiment, not to its speed. The saving would be under 1 min per model. |
| CTGAN device | Same seed, 300 epochs. CPU: fit 12.0 s, fraud share 0.407, KS 0.316, late G/D loss −2.39 / 0.028. MPS: fit 10.5 s, fraud share 0.410, KS 0.338, late G/D loss −2.46 / 0.030. The loss curves track each other (`tuning/ctgan_mps_vs_cpu.png`), and both fraud shares match C1's predicted 0.403. | **MPS (auto)**: behaves correctly; speed is equal within noise |
| Concurrency (200 MPS training steps per job) | 2 jobs one after the other: 60 s wall. 2 at once: 56 s (each job 45–49 s instead of 25 s). 3 at once: 78 s, against 90 s expected sequentially. MPS 6.4–7.6 GB per job | **At most 2 parallel jobs.** The GPU is already saturated; the gain (about 7–13%) comes from overlapping CPU work. |
| dtype (1 epoch, 118 steps, same seed) | float32: 15.1 s, mean loss 1.7607, 14/64 valid rows. bfloat16 autocast: 12.6 s, 1.7636, 12/64, max per-step loss difference 0.0127. float16: 12.2 s, 1.8382, 9/64, max difference 0.2427 | **float32.** float16 clearly differs. bfloat16 is close but not identical, and "if in doubt, float32". |
| MPS memory limit | Not changed; the default high-watermark is kept | — |

The pre-registered hyper-parameters (8 epochs, lr 5e-5, batch 8, CTGAN 300 epochs / batch 500,
top-p 0.95, 12-pass cap) are not tunable for Tier 1 and were not touched.
