# Mac-native runs: final report

*Branch `mac-native`, never pushed. The submitted paper, `config.yaml`, `protocol.md`, the Linux
results and both tags are unchanged. Every number below comes from a file under
`mac_native_runs/`, and each section names its source. Full tables:
`tier2/RESULTS_TABLES.md`.*

**Tier 1 is the pre-registered design re-run natively. Everything in Tier 2 is exploratory and
not part of the original pre-registered design** (`tier2/protocol_t2.md`, committed before any
Tier 2 run).

## 1. Summary: do the paper's findings survive?

| Paper finding | Verdict on this Mac | Evidence |
|---|---|---|
| The language model gives more useful data than CTGAN (RF PR-AUC) | **Mostly, at 940 rows. Reversed at larger member sets.** DistilGPT-2 won 10 of 11 seeds (sign test p = 0.012). The one loss (seed 1) is a 99%-malformed model whose seed unit was truncated to 83 rows. The pre-fixed rule "holds in all seeds" is therefore formally **not met**. With 1,880 and 3,760 member rows, CTGAN wins (0.61 and 0.67 vs 0.39 and 0.20; one seed each). | T2.1, T2.6 |
| The same ordering on MLP PR-AUC | **Not established.** 7 of 11 seeds, p = 0.55. MLP PR-AUC also moves several-fold when 2–40 rows are added to the same synthetic set. | T2.1, `diagnostics/trunc_sensitivity.json` |
| Membership inference near chance | **Holds, and is not a two-shadow artefact.** Every one of 22 seed-level attack AUCs is in [0.465, 0.560]. 100 shadows give the same AUC as 2: CTGAN 0.537 vs 0.533; DistilGPT-2 0.557 vs 0.561, whose intervals still exclude 0.5, so a weak signal remains. Larger member sets: 0.506–0.522. | T2.1, T2.2, T2.6 |
| "A generator that learns little leaks little" | **Not established by the fixed rule.** Attack AUC rose from 8 to 64 epochs in all 3 seeds (+0.011, +0.016, +0.020). ρ(spread ratio, AUC) = 0.54 (p = 0.07; the rule needed p < 0.05); ρ(1 − KS, AUC) = 0.69 (p = 0.013). All intervals overlap. The direction matches the paper's reading, but the size is small and not significant. | T2.3 |
| Memorisation: language model "within chance" (p = 0.31) | **Holds in 10 of 11 seeds.** The Tier 1 seed is the one exception (p = 0.019); the others range p = 0.06–1.0. CTGAN is significant in 7 of 11 seeds, but **in both directions**, with median ratios 0.99–1.02. That is test noise, not memorisation. No row of 22 models is below the floor or an exact duplicate. *(Cross-seed check added after Tier 2 results were seen.)* | Tier 1, `tier2/t21/results/t21_memorisation.csv` |
| CTGAN fraud inflation from `log_frequency` (C1) | **Holds exactly.** 0.411 (Tier 1) and 0.412 ± 0.039 over 11 seeds, against a prediction of 0.403. | Tier 1, T2.1 |
| The language model's weaknesses are undertraining | **Supported for fidelity.** Mean over 3 seeds at 64 epochs vs 8 epochs: KS 0.08 vs 0.18, spread ratio 0.76 vs 0.47. Malformed 9–13% (vs 9–99% at 8 epochs). MLP PR-AUC 0.24–0.62. | T2.3 |

**Timeline.**
* Tier 1: 16.5 min.
* Tier 2: about 11.3 h of compute (plan 12.9 h). It ran from 12:48 on 15 Nov to 04:49 on 16 Nov;
  4.7 h of that was idle after the ε = 3 overrun.
* Per experiment:

| Experiment | Time |
|---|---|
| T2.1 | 29 min |
| T2.2 | 88 + 182 min |
| T2.3 | 88 min |
| T2.4 | 13 min |
| T2.5 | 27 min |
| T2.6 | 41 min |
| T2.7 | 47 min (ε = 8) + 117 min (ε = 3 rerun) |

There were no thermal warnings at any point.

## 2. Hardware and device per stage

Apple M5 Pro: 18 CPU cores (6 + 12), 20-core GPU, 64 GB unified memory, macOS 27.2. Python
3.13.18, PyTorch 2.14.1, transformers 5.20.2, ctgan 0.12.1, scikit-learn 1.9.1; Opacus 1.6.0 for
T2.7 only (`mac_setup/requirements_mac_dp.txt`). `HARDWARE.md` has the measurements behind each
setting.

| Stage | Device |
|---|---|
| DistilGPT-2 fine-tuning and sampling (all tiers; DP-SGD too) | MPS GPU, float32 |
| CTGAN (all tiers) | MPS GPU (behaves like CPU: `tuning/ctgan.json`) |
| Evaluation (KS, TSTR RF/MLP, attack, bootstrap, memorisation) | CPU; RF `n_jobs` 12 |

Speed settings only: threads 4, generation batch 32 (kept for the 12-pass cap), at most 2
parallel jobs, float32. No pre-registered hyper-parameter was changed.

## 3. Tier 1: the pre-registered chain, natively

`VERIFY_REPORT.md` and `20261115_045804/compare_linux_stageA.csv` have the details.
`./run_all_mac.sh` took 16.5 min, including the smoke test.

* **Identical:** splits; real-data references (RF 0.7198, MLP 0.7281).
* **CTGAN** output is **byte-identical** to Stage A's.
* **DistilGPT-2 target** shares 899 of its 908 rows with Stage A's.
* **D2 truncation:** 908, derived from the files.
* **CTGAN:** fraud share 0.411, RF PR-AUC 0.052, MLP 0.232.
* **DistilGPT-2:** fraud share 2.1%, RF PR-AUC 0.659, MLP 0.184.
* **Attack AUC:** 0.533 [0.513, 0.555] (CTGAN) and 0.560 [0.540, 0.579] (DistilGPT-2). Both
  overlap the Linux intervals.
* **S1** is identical to Stage A (RF 0.0015).
* **Memorisation:** as in §1.
* **New:** the PR-AUC changes against Stage A are evaluation-side. The same CTGAN data truncated to
  900–940 rows gives RF 0.035–0.107 and MLP 0.035–0.264. DistilGPT-2 RF is stable (0.659–0.672).

## 4. Tier 2 results (exploratory)

### T2.1: 11 seeds per family (`tier2/t21/results/`)

| metric | CTGAN mean ± SD [min, max] | DistilGPT-2 mean ± SD [min, max] |
|---|---|---|
| RF PR-AUC | 0.044 ± 0.075 [0.001, 0.262] | **0.406 ± 0.150 [0.177, 0.659]** |
| MLP PR-AUC | 0.036 ± 0.071 [0.001, 0.232] | 0.164 ± 0.135 [0.002, 0.402] |
| fraud share | 0.412 ± 0.039 [0.378, 0.518] | 0.021 ± 0.034 [0.001, 0.121] |
| KS mean | 0.324 ± 0.027 | 0.187 ± 0.015 |
| spread ratio | 1.43 ± 0.10 | 0.40 ± 0.10 [0.29, 0.64] |
| malformed rate | 0 | **0.386 ± 0.329 [0.061, 0.992]** |
| attack AUC, overall | 0.539 ± 0.009 [0.525, 0.555] | 0.532 ± 0.024 [0.465, 0.560] |
| TPR at 1% FPR | 0.042 ± 0.007 | 0.055 ± 0.022 |

* **Ordering:** RF 10 of 11 (p = 0.012), MLP 7 of 11 (p = 0.55). All attack AUCs are in the band.
* **The Tier 1 seed (42) has the highest DistilGPT-2 RF PR-AUC of the 11.** The paper's 0.618 sits
  in the upper part of this distribution.

### T2.2: shadow count (`tier2/t22/results/`)

Targets: Tier 1's CTGAN and DistilGPT-2. Shadows nested (0 … k−1), with 1,000 bootstrap resamples.

**Exclusions and truncation** (rule fixed in advance):
* 12 of 100 DistilGPT-2 shadows had fewer than 900 valid rows and were excluded (shadows 15, 20,
  23, 25, 43, 45, 52, 53, 60, 72, 94, 97). So k = 30 used 26 shadows and k = 100 used 88.
* No CTGAN shadow was excluded.
* The DistilGPT-2 unit was truncated once to 902 rows; CTGAN kept 940.

| k shadows | CTGAN AUC overall [95% CI] | TPR at 1% / 0.1% FPR | DistilGPT-2 AUC overall [95% CI] | TPR at 1% / 0.1% FPR |
|---|---|---|---|---|
| 2 | 0.533 [0.514, 0.553] | 0.035 / 0.003 | 0.561 [0.542, 0.583] | 0.057 / 0.007 |
| 5 | 0.535 [0.516, 0.555] | 0.034 / 0.003 | 0.565 [0.546, 0.586] | 0.052 / 0.007 |
| 10 | 0.535 [0.516, 0.555] | 0.033 / 0.004 | 0.563 [0.543, 0.584] | 0.055 / 0.007 |
| 30 | 0.536 [0.517, 0.556] | 0.034 / 0.004 | 0.558 [0.537, 0.579] (26 used) | 0.063 / 0.007 |
| 100 | 0.537 [0.516, 0.556] | 0.034 / 0.004 | 0.557 [0.536, 0.578] (88 used) | 0.062 / 0.007 |

* **Subgroups at k = 100:**
  * Non-fraud AUC: 0.507 [0.485, 0.526] for CTGAN; 0.522 [0.502, 0.543] for DistilGPT-2.
  * Fraud AUC: 0.539 [0.463, 0.625] and 0.536 [0.466, 0.612]; 0.1% FPR is not resolvable.
* **Secondary, across all 11 T2.1 seed targets:**
  * CTGAN: mean AUC 0.540 with 2 shadows vs 0.539 with 100.
  * DistilGPT-2: 0.539 vs 0.538. Ranges 0.525–0.561.
* **Pre-fixed verdict: "the near-chance result is NOT an artefact of two shadows".**
  * For neither family does the k = 100 interval lie above the k = 2 interval.
  * TPR at 0.1% FPR at k = 100 is 0.004 and 0.007, below the 0.01 threshold.
* **Reading:** a 50× better-calibrated attack of this design finds no more leakage. The weak but
  non-zero signal of DistilGPT-2 (its intervals exclude 0.5) is stable, not an artefact. A
  stronger attack family (e.g. likelihood-based, which needs model access) could still differ.

### T2.3: training budget, DistilGPT-2 (`tier2/t23/results/`)

This is a separate experiment from the 8-epoch run. Means over seeds 42, 1 and 2; the per-point
values are in `t23_budget.csv`.

| epochs | train loss | malformed | spread | KS | RF PR-AUC | MLP PR-AUC | attack AUC (seeds 42 / 1 / 2) |
|---|---|---|---|---|---|---|---|
| 8 | 1.648 | 0.09–0.99 | 0.42–0.58 | 0.16–0.20 | 0.17–0.59 | 0.04–0.32 | 0.537 / 0.539 / 0.541 |
| 16 | 1.594 | 0.35–0.59 | 0.40–0.60 | 0.15–0.17 | 0.59–0.64 | 0.46–0.56 | 0.542 / 0.536 / 0.532 |
| 32 | 1.422 | 0.05–0.45 | 0.64–0.73 | 0.09–0.11 | 0.63–0.66 | 0.60–0.71 | 0.543 / 0.531 / 0.550 |
| 64 | 0.868 | 0.09–0.13 | 0.75–0.77 | 0.07–0.09 | 0.66–0.68 | 0.24–0.62 | **0.548 / 0.555 / 0.561** |

* **Pre-fixed analysis:** ρ(spread, AUC) = 0.54 (p = 0.07); ρ(1 − KS, AUC) = 0.69 (p = 0.013);
  ρ(MLP PR-AUC, AUC) = 0.31; ρ(RF PR-AUC, AUC) = 0.38. AUC(64) − AUC(8) = +0.011, +0.016 and
  +0.020. **Verdict: "not established".**
* **The 64-epoch AUCs still sit inside a near-chance band** (largest: 0.561 [0.541, 0.580]).
* **Low-FPR rates are only a few members at chance level.** TPR at 0.1% FPR ranges
  0.002–0.025; at 0.1% FPR there are about 9 false positives among 9,400 non-members.
* **Training loss fell to 0.87 by 64 epochs.** Fidelity kept improving, but the model may be
  starting to fit the 940 rows more closely. The attack rose only slightly, so this is not
  evidence of large leakage.

### T2.4: pretrained vs randomly initialised (`tier2/t24/results/`)

| seed | init | valid rows (D2) | malformed | train loss (epoch 1 → 8) | RF PR-AUC | MLP PR-AUC | KS |
|---|---|---|---|---|---|---|---|
| 42 | pretrained | 908 | 0.799 | 1.761 → 1.647 | 0.659 | 0.184 | 0.203 |
| 42 | random | 908 | **0.032** | 3.257 → 1.635 | 0.663 | 0.513 | 0.168 |
| 1 | pretrained | 83 | 0.992 | → 1.647 | 0.177 | 0.219 | 0.178 |
| 1 | random | 83 (940 before D2) | **0.045** | 3.199 → 1.637 | 0.374 | 0.058 | 0.179 |
| 2 | pretrained | 940 | 0.077 | → 1.648 | 0.484 | 0.303 | 0.164 |
| 2 | random | 940 | **0.058** | → 1.636 | 0.614 | 0.423 | 0.134 |

* **Pre-fixed verdict: "random init is at least as good".** It had the higher RF PR-AUC in all 3
  seeds, and much lower malformed rates.
* The random models really did start from random weights (epoch-1 loss 3.2–3.3, against 1.76 for
  pretrained), then reached a lower loss by epoch 7.
* Attack on the random-init seed-42 target: 0.535 [0.515, 0.555].
* **Reading:** with this all-numeric serialisation, pretraining gives no advantage at 8 epochs, and
  its English prior may cause the malformed rows. This is on the side of Tabula's premise over
  GReaT's, at this scale. Three seeds; the seed-42 RF difference is negligible (0.663 vs 0.659).

### T2.5: decimals (`tier2/t25/results/`)

| dp | tokens / epoch | KS mean (3 seeds) | quantisation floor | malformed | RF PR-AUC |
|---|---|---|---|---|---|
| 2 | 98,158 | 0.188 ± 0.019 | 0.0096 | 0.62 ± 0.48 | 0.39 ± 0.20 |
| 3 | 102,926 (+4.9%) | 0.184 ± 0.027 | 0.0035 | **0.98 ± 0.01** | 0.27 (2 seeds defined) |
| 4 | 124,734 (+27%) | 0.171 ± 0.006 | 0.0021 | 0.44 ± 0.19 | 0.30 (2 seeds defined) |

* Going from 2 to 4 decimals removes **8.7%** of the 2-dp KS on average. The pure rounding floor
  is **5.1%** of it.
* **Reading:** quantisation is a small part of the language model's distributional distance. Most
  of the KS gap comes from what the model learned, not from rounding.
* The 3-dp models were 96–98% malformed, which I can't explain and report as observed. Seeds whose
  set held a single class have undefined PR-AUC.

### T2.6: larger member sets (`tier2/t26/results/`; seed 42; fraud fixed at 94 rows)

| member rows (fraud share) | family | RF PR-AUC | MLP PR-AUC | synthetic fraud share | attack AUC [95% CI] |
|---|---|---|---|---|---|
| 940 (10%) | CTGAN / DistilGPT-2 | 0.052 / 0.659 | 0.232 / 0.184 | 0.411 / 0.021 | 0.533 / 0.560 (Tier 1) |
| 1,880 (5%) | CTGAN | **0.608** | 0.138 | 0.387 | 0.512 [0.499, 0.526] |
| 1,880 (5%) | DistilGPT-2 | 0.386 | 0.180 | 0.005 | 0.522 [0.507, 0.537] |
| 3,760 (2.5%) | CTGAN | **0.666** | 0.318 | 0.373 | 0.510 [0.499, 0.521] |
| 3,760 (2.5%) | DistilGPT-2 | 0.200 | 0.001 | **0.0005** (2 rows) | 0.506 [0.495, 0.517] |
| real reference (TRTR) | | 0.781 / 0.786 | 0.750 / 0.705 | | |

* **Reading (one seed):** with more rows, CTGAN learns the fraud contrast (magnitude contrast 3.9
  against the real 4.8) and **overtakes the language model.** The language model nearly stops
  generating fraud as the share falls.
* Attack AUCs move closer to 0.5 as the member set grows.
* Epochs were fixed, so optimisation steps grew with size. That confound is not removed.

### T2.7: DP-SGD (`tier2/t27/`)

| target ε | ε spent (δ = 1e-5) | noise multiplier | valid rows (target / shadow0 / shadow1) | utility | attack |
|---|---|---|---|---|---|
| 8 | 7.99 | 0.587 | **0 / 1 / 0** (100% malformed) | undefined: no data | undefined |
| 3 | 3.00 (2.997) | 0.814 | **0 / 0 / 0** (100% malformed) | undefined: no data | undefined |

* DP-SGD at the pre-registered learning rate (5e-5), 8 epochs, clip 1.0 and Poisson q = 8/940 left
  the model unable to emit a valid row. The training loss stayed around 2.0, against 1.65 without DP.
* **Reading:** at this scale, formal privacy at ε = 8 and at ε = 3 costs all utility under the
  pre-registered settings. Not one valid row came from 6 DP models. No setting was tuned to rescue it.
* **Final training loss:** about 2.0 at ε = 3 (target 1.995), against 1.65 without DP.
* **Run times:** the ε = 3 models took 53, 31 and 33 min. The target's late epochs slowed to
  13–20 min each (seen in both ε = 3 target runs). This is unexplained; system memory fell to 49%
  free, and there was no thermal warning.

## 5. Decisions made on your behalf

1. **Branch.** Created `mac-native` from `mac-runs`. Committed after every step; never pushed.
2. **Speed settings, by measurement (`HARDWARE.md`):**
   * threads 4, sklearn `n_jobs` 12, float32;
   * at most 2 parallel jobs;
   * CTGAN on MPS (it behaves like CPU);
   * **generation batch kept at 32.** Batch 256 is 1.48× faster, but it would change how often the
     pre-registered 12-pass cap truncates output.
3. **Evaluation code.**
   * `evaluate_mac.py` imports the tracked `evaluate.py` unchanged. Only paths, the split folder,
     RF `n_jobs` and (Tier 2) the shadow count are redirected.
   * `bootstrap_mac.py` and `memorisation_mac.py` are generated from the tracked scripts by
     asserted string replacements (`code_mac/_build_ports.py`).
4. **Checkpoints.** One file per worker slot (`.cache/mac_ckpt/<exp>_slot<k>.pt`), overwritten in
   place. Per-stage checkpoints would have left about 120 GB.
5. **Tier 2 derived splits.** Kept in gitignored `.cache/t2_splits/` (0.64 GB, regenerable with
   `code_mac/t2_splits.py`), not committed. The 100-shadow splits come from the **unchanged**
   `make_splits.py` and a derived config. All 7 tracked splits were reproduced byte-identically.
6. **Run order.** T2.2 ran in two halves (shadows 2–29, then T2.3–T2.7, then 30–99), as you approved.
7. **T2.5 length caps.** Scaled by the original margins (`max_new_tokens = longest + 8`,
   `max_length = longest + 16`). This was measured before any run; at 3 dp the original cap of 120
   would have cut rows short.
8. **T2.6 design.** The member fraud count stays 94 (only 473 unique frauds exist), so the fraud
   share falls to 5% and 2.5%. Shadows come from an enlarged, disjoint pool.
9. **T2.7 DP code.**
   * Installed Opacus 1.6.0 (+ `opt_einsum`; no other pin changed;
     `mac_setup/requirements_mac_dp.txt`).
   * A per-sample token-mean loss, summed over the batch, so one record cannot rescale another's
     gradient before clipping.
   * Two code fixes were needed: training mode before `make_private`, and per-sample position ids.
   * Empty Poisson batches are skipped (probability about e⁻⁸ per step).
10. **T2.7 ε = 3.** Re-run unchanged with a 60-min limit per model, since you delegated the choice
    (`COMPUTE_PLAN.md`, amendment). No DP setting was tuned.
11. **Raw-data symlinks.** Stopped tracking two symlinks whose targets contain your home path. They
    remain in commit `f50dc5f`; history was not rewritten.
12. **Docs.** `README.md` and `mac_setup/MAC_SETUP.md` gained **appended** sections only. The new
    files are `config_mac.yaml`, `code_mac/`, `run_all_mac.sh`, `run_tier2_mac.sh`,
    `run_t27_eps3.sh` and `tier2_autocommit.sh`.
13. **While you were offline,** `tier2_autocommit.sh` committed each finished step (never pushed).
14. **Nothing was deleted.** The 6.5 GB of old Stage A/B checkpoints in `mac_runs/` remain.

## 6. Failures and problems

* **Disk guard.** The first Tier 1 launch failed in seconds: GNU `df` on the PATH rejects `-g`.
  Switched to `/bin/df`, re-run, and the failed log was kept.
* **DP feasibility.** Opacus failed twice (model in eval mode; GPT-2's shared [1, T] position ids).
  Both were code fixes; no setting changed.
* **ε = 3 overrun.** The ε = 3 target stopped at its 36-min limit at 19:03 (epoch 7 of 8, ε spent
  2.88). The limit was mine and set wrongly, below the 45-min sampling guard. About 4.7 h passed
  idle before you returned.
  * The unchanged rerun with a 60-min limit completed all 3 models (02:51–04:49). Its losses were
    identical to the stopped run's.
  * Epoch 7 of that run took 13 min, against about 45 s for the others. This is unexplained; there
    was no thermal warning.
* **ε = 8 produced no data:** 0, 1 and 0 valid rows (100% malformed). Reported, not rescued.
* **Seed 1 (T2.1 and T2.4)** produced a 99.2%-malformed DistilGPT-2 (83 valid rows). Under D2, its
  whole seed unit was truncated to 83 rows.
* **Shadow exclusions.** 12 of 100 DistilGPT-2 shadows had fewer than 900 valid rows and were
  excluded by the pre-fixed rule.
* **T2.5 at 3 dp** was 96–98% malformed in all 3 seeds. This is unexplained.
* **Small script slips, all fixed:**
  * `progress.sh` first used GNU `date`;
  * one `sed` in `RESUME_NOTES` used GNU syntax;
  * three report numbers were mistyped in the draft, then checked against the files and corrected.

## 7. Paper sentences and numbers that would change if revised

| Paper says | Mac evidence (Tier 1 native + Tier 2 exploratory) |
|---|---|
| "DistilGPT-2 and CTGAN were each trained once, with one seed" (Abstract, III); "the utility ordering is a single-run observation until it holds across seeds" (Future work) | Over 11 seeds, DistilGPT-2 RF PR-AUC is **0.406 ± 0.150 (0.177–0.659)** against CTGAN **0.044 ± 0.075 (0.001–0.262)**. DistilGPT-2 is ahead in **10 of 11** seeds (sign test p = 0.012). The single-run **0.618 lies in the upper part** of the distribution. |
| PR-AUC 0.618 [0.506, 0.733] vs 0.011 [0.007, 0.024]: test-set bootstrap intervals | These intervals understate uncertainty. Seed-to-seed spread is larger, and the same CTGAN data truncated to 900–940 rows gives RF 0.035–0.107. |
| MLP PR-AUC 0.349 vs 0.043 | **Not robust:** DistilGPT-2 is ahead in 7 of 11 seeds (p = 0.55). Re-truncating identical data moves MLP PR-AUC several-fold (DistilGPT-2 0.12–0.40). |
| Malformed rows "from 16.7% to 72.0% across three … models" | Across 11 seeds of the same target: **6.1%–99.2%** (mean 38.6%). |
| "eight epochs on 940 rows … is not enough" | **Supported.** At 64 epochs: KS 0.08 (8 epochs: 0.18), spread ratio 0.76 (0.47), malformed 9–13%. |
| Memorisation: "ratio 0.96 …, two-sided binomial p = 0.31" | Over 11 seeds the language model's ratio is 0.92–1.01, with p < 0.05 in 1 of 11 (the Tier 1 seed: 0.019). The claim **holds across seeds**, but a single-seed p value is unstable. CTGAN's p is significant in 7 of 11 seeds in both directions (ratio about 1.0), so the binomial test is noise-sensitive. No copying in any of 22 models. |
| Attack AUC 0.541 [0.522, 0.562] and 0.526 [0.505, 0.547]; "both intervals exclude 0.5, so a weak signal is present" | Holds. Native Tier 1: 0.560 [0.540, 0.579] and 0.533 [0.513, 0.555]. Over 11 seeds: 0.532 ± 0.024 and 0.539 ± 0.009. |
| "a two-shadow attack … is best read as a lower bound"; with more shadows "0.541 becomes an estimate rather than a lower bound" | 100 shadows: **0.557 [0.536, 0.578]** (DistilGPT-2), **0.537 [0.516, 0.556]** (CTGAN), the same as 2 shadows. The near-chance result is **not** a two-shadow artefact for this attack design. |
| "a generator that learns little has little to leak, so low measured leakage is partly a by-product of low fidelity" (V) | Not established by the fixed rule. From 8 to 64 epochs fidelity rises sharply, while attack AUC rises only +0.011 to +0.020 (ρ = 0.54, p = 0.07) and stays ≤ 0.561. **Higher fidelity did not bring much more measured leakage.** |
| CTGAN "never learned what separates a fraud row from a normal one" (contrast 1.05) | True at 940 rows across 11 seeds (contrast 0.98–1.19). At **1,880 / 3,760** member rows (one seed): contrast **3.9 / 3.8**, RF PR-AUC **0.61 / 0.67**, ahead of DistilGPT-2 (0.39 / 0.20). The ordering depends on member-set size. |
| "neither method yields synthetic fraud data fit to replace the real thing" | Still true (real 0.78 at 3,760 rows), but CTGAN at 3,760 rows reaches 0.67, much closer than any 940-row result. |
| GReaT / Tabula premise (II): pretrained knowledge | At this scale a randomly initialised DistilGPT-2 is **at least as good**: higher RF PR-AUC in 3 of 3 seeds, malformed 3–6% vs 8–99%. |
| Quantisation cost of 2 dp (protocol §1) | Small. 4 dp removes 8.7% of the KS; the rounding floor is 5.1% of it. |
| Future work: DP variant | ε = 8 and ε = 3 (DP-SGD, pre-registered lr): **0 valid rows from all 6 models**. Utility and attack are undefined. |
