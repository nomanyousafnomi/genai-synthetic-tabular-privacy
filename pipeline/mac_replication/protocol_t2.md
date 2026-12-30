# Tier 2 protocol: EXPLORATORY, NOT PART OF THE ORIGINAL PRE-REGISTERED DESIGN

> **Every Tier 2 result is exploratory and not part of the original pre-registered design**
> (`03_week2_methodology/protocol.md`).
> * **When it was written:** 2026-11-15, after the paper was submitted, and after Stage A/B
>   (`mac_runs/REPORT.md`) had been seen. Its questions are partly prompted by those results.
> * **Status of Tier 1 at that point:** the native Tier 1 run was in progress, and only its
>   generator log lines had been seen.
> * **Commitment:** the document is committed before any Tier 2 model is trained. Sizes, seeds,
>   metrics and decision rules below are not changed after results are seen. Any deviation is
>   appended under "Deviations" with its reason.

Parameters: `config_t2.yaml`. Code: `code_mac/t2_*.py`. Device settings: `config_mac.yaml`
(DistilGPT-2 and CTGAN on MPS, float32, generation batch 32, at most 2 parallel jobs).

## 0. Common rules

* **Data.** The tracked splits throughout: member 940 (94 fraud), non-member 9,400 (94 fraud),
  test 54,430 (94 fraud). Exceptions are T2.2's extra shadow sets and T2.6's larger member sets,
  which are built by fixed procedures below and checked for disjointness.
* **Hyper-parameters.** `config.yaml` unchanged, except the one factor each experiment varies.
  * CTGAN: 300 epochs, batch 500, library defaults (`log_frequency=True`).
  * DistilGPT-2: 8 epochs, lr 5e-5, batch 8, top-p 0.95, temperature 1.0, compact 2 dp
    serialisation with the D2 BOS prefix, 12-pass / 2,700 s sampling cap, 940 sampled rows
    (= member-set size).
* **Metrics** (the pre-registered definitions, computed with `evaluate.py`'s functions):
  * PR-AUC and fraud-class F1 on the test set: RandomForest(200, balanced, rs 42) and
    MLP(64, 32; 400 iterations; rs 42).
  * Synthetic fraud share.
  * Mean per-column KS against the training set.
  * Spread ratio: median over V1–V28 and Amount of std(synthetic)/std(training).
  * Magnitude contrast: `make_results.sep`.
  * Malformed-row rate: language model only.
  * Shadow attack: 4 features standardised on the synthetic data, LogisticRegression.
    AUC, and TPR at 1% and 0.1% FPR, overall / non-fraud / fraud. Fraud-subgroup 0.1% FPR is
    *not resolvable* (94 non-members).
* **Equal-count rule (protocol.md D2).** Applied within each comparison unit defined below: every
  set in the unit is truncated to the smallest row count in the unit, and the truncation is reported.
* **Intervals.** Bootstrap over evaluation records: 1,000 resamples, seed 42, as in `bootstrap_ci.py`.
* **Spread across seeds.** Sample SD (ddof = 1), plus mean, min and max.
* **No tuning.** No setting changes after a result is seen. A null or negative result is reported as such.

## T2.1: seeds (priority 1)

* **Question:** how much do the headline numbers vary with the training seed alone, and does the
  utility ordering hold?
* **Design:**
  * Target CTGAN and target DistilGPT-2 on the member set with seeds **1–10**, plus Tier 1's
    seed 42, which gives **11 seeds per family**.
  * The seed sets python, numpy, torch and MPS before training (`mac_common.seed_all`).
  * The attack is the pre-registered 2-shadow attack trained on Tier 1's shadow0/shadow1 of
    the same family, so only the target varies.
* **Unit:** seed *s* = {CTGAN target *s*, DistilGPT-2 target *s*, Tier 1's four shadow sets}.
* **Report per family:** per-seed values, and mean / SD / min / max of RF and MLP PR-AUC, RF F1,
  fraud share, KS, spread ratio, magnitude contrast, malformed rate, attack AUC (overall, fraud,
  non-fraud) and TPR at 1% FPR.
* **Decision rules (fixed):**
  * **Ordering.** Count the seeds in which DistilGPT-2 RF PR-AUC > CTGAN RF PR-AUC, and likewise
    for MLP, with a two-sided sign test. The ordering "holds across seeds" only if it holds in
    **all 11**.
  * **Near chance.** Attack AUC is "near chance across seeds" if every per-seed overall AUC lies
    in [0.45, 0.60] for both families.

## T2.2: shadow count (priority 2)

* **Question:** is the near-chance attack an artefact of calibrating on only two shadows?
* **Shadow sets:**
  * 100 per family. They are built by running the tracked `make_splits.py` **unchanged** against
    a derived copy of `config.yaml` with `n_shadows: 100` and `shadow_offsets: [101, 202, …, 10100]`
    (101·i for i = 1…100).
  * Shadows 0 and 1 must be byte-identical to the tracked files, together with all target splits,
    or T2.2 stops.
* **Shadow generators:** the same family, hyper-parameters and seed (42) as Tier 1's shadows.
  Shadows 0 and 1 are Tier 1's.
* **Targets:** Tier 1's CTGAN and DistilGPT-2 targets.
* **Attack at k = 2, 5, 10, 30 and 100 shadows (nested: shadows 0 … k−1),** the same attack
  model pooled over k shadows.
* **Rows rule (fixed):**
  * A shadow set with fewer than **900** valid rows is excluded from every k, and the exclusion
    is reported. Excluded shadows are not replaced.
  * The target and every included shadow are truncated **once** to the smallest count among
    them, so every k uses the same row count.
* **Secondary:** the same 2- and 100-shadow attacks applied to all 11 T2.1 DistilGPT-2 and CTGAN
  targets, giving the distribution of AUC across targets.
* **Report:** AUC with its bootstrap interval, TPR at 1% and 0.1% FPR, overall / non-fraud / fraud,
  against k, per family.
* **Decision rule (fixed):** "the near-chance result is an artefact of two shadows" if, for either
  family, the k = 100 overall AUC interval lies entirely above the k = 2 interval, **or** the
  k = 100 overall TPR at 0.1% FPR is at least 0.01 (10× the FPR). Otherwise, "not an artefact
  within this attack design".

## T2.3: training budget, DistilGPT-2 (priority 3; a different experiment from the 8-epoch one)

* **Question:** does a language model that learns more leak more? This tests the paper's reading
  that "a generator that learns little leaks little".
* **Design:**
  * Targets with seeds **42, 1 and 2**, each trained once to **64 epochs** and sampled (940 rows)
    at epochs **8, 16, 32 and 64**.
  * Shadows 0 and 1 (seed 42) are trained the same way and sampled at the same epochs. They are
    shared by the three target seeds, so the attack at budget *e* uses shadows at budget *e*.
  * At every checkpoint the RNG state is saved, sampling is reseeded with `seeds.sampling` (42),
    and the state is restored afterwards. The learning rate is constant (no scheduler), as in the
    original code.
* **Unit:** (seed *s*, budget *e*) = {target *s* at *e*, shadow0 at *e*, shadow1 at *e*}.
* **Report per point:** training loss, malformed rate, spread ratio, KS, fraud share, magnitude
  contrast, RF and MLP PR-AUC, and attack AUC (overall, fraud, non-fraud) with its bootstrap interval.
* **Pre-specified analysis:**
  * Spearman ρ, across the 12 (seed × budget) points, between attack AUC (overall) and each of:
    spread ratio, 1 − KS, MLP PR-AUC, and RF PR-AUC.
  * The per-seed difference AUC(64) − AUC(8).
  * The 12 points are not independent (they share shadows and training runs), so p values are
    descriptive.
* **Decision rule (fixed):** "learns more → leaks more" is **supported** only if ρ(spread ratio,
  AUC) > 0 with p < 0.05 **and** AUC(64) > AUC(8) for all 3 seeds. It is **contradicted** if
  ρ < 0 with p < 0.05. Otherwise it is **not established**.

## T2.4: pretrained vs randomly initialised DistilGPT-2 (priority 4)

* **Question:** does pretraining matter at this scale? This tests GReaT's premise (pretrained
  language knowledge helps) against Tabula's (a randomly initialised model is as good or better).
* **Design:**
  * The same architecture (`AutoConfig` of distilgpt2), randomly initialised with the training
    seed, and the same data, tokenizer, epochs (8) and settings.
  * Targets with seeds **42, 1 and 2**. The pretrained counterparts are T2.1's seeds 42, 1 and 2.
  * Two randomly initialised shadows (seed 42) for the attack.
* **Unit:** seed *s* = {pretrained target *s*, random target *s*}. The attack unit is
  {random target 42, random shadows 0 and 1}.
* **Report:** all utility and fidelity metrics and the malformed rate per seed, and the attack on
  the seed-42 random-init target.
* **Decision rule (fixed):** "pretraining helps" if the pretrained model has the higher RF PR-AUC
  **and** the lower malformed rate in all 3 seeds. "Random init is at least as good" if it has the
  higher RF PR-AUC in all 3. Otherwise "mixed".

## T2.5: quantisation (serialisation decimals) (priority 5)

* **Question:** how much of the language model's KS distance is caused by rounding to 2 decimals?
* **Design:**
  * DistilGPT-2 targets with 3 and 4 decimals, seeds **42, 1 and 2**. The 2-dp counterparts are
    T2.1's seeds.
  * The length caps scale with the longest serialised row, by the original margins (2 dp: longest
    112 tokens incl. BOS and EOS → `max_new_tokens` 120, `max_length` 128). The rule is
    `max_new_tokens = longest + 8` and `max_length = longest + 16`, measured on the member set
    before any run:
    * 3 dp: longest 119 → 127 / 135;
    * 4 dp: longest 140 → 148 / 156.
* **Token cost** (measured on the member set): mean tokens per row 104.4 / 109.5 / 132.7, and
  tokens per epoch 98,158 / 102,926 / 124,734, for 2 / 3 / 4 dp. Training and sampling seconds
  are recorded.
* **Quantisation floor:** the mean per-column KS between the member set and the same member set
  rounded to *d* decimals. This is computed without any model.
* **Unit:** seed *s* = {2-dp *s*, 3-dp *s*, 4-dp *s*}, for the utility comparison.
* **Report:** KS (mean, and on the 29 continuous columns), RF and MLP PR-AUC, malformed rate,
  fraud share, spread ratio, tokens, and time per dp.
* **Pre-specified measures:**
  * The share of the 2-dp KS removed by more decimals: (KS₂ − KS₄) / KS₂, mean over seeds.
  * The floor's share of the 2-dp KS: floor₂ / KS₂.
* No attack: the question concerns fidelity.

## T2.6: larger member sets (priority 6)

* **Question:** do utility and leakage change with more training rows?
* **Sizes:** **1,880** and **3,760** member rows, plus Tier 1's 940.
  * Only 473 unique frauds exist, and the design already allocates 470, so **the member fraud
    count stays 94**. The fraud share therefore falls: 10% → **5.0%** → **2.5%**.
  * The non-member set (9,400) and the test set (54,430) are unchanged.
* **Construction** (`code_mac/t2_splits.py`; the non-fraud indices come from the same
  `default_rng(42)` permutation as `make_splits.py`, starting after the 74,640 already allocated):
  * Member *S* = the tracked 940-row member set + the next (*S* − 940) unused non-fraud rows.
    Nested: 1,880 ⊂ 3,760.
  * The shadow pool keeps its 188 frauds, and its non-fraud part grows by the next unused
    non-fraud rows, so each shadow has a member set of *S* rows (94 fraud) and a non-member set
    of 9,400 rows (94 fraud).
  * Shadows *i* = 0, 1 repartition the enlarged pool with `default_rng(101·(i+1))`.
  * The script asserts that no row index or row content overlaps between member, non-member, test
    and the shadow pool.
* **Generators:** CTGAN and DistilGPT-2, seed 42, a target and 2 shadows each per size. Each samples
  *S* rows. Epochs stay fixed (8 / 300), so the number of optimiser steps grows with *S*. This
  confound is reported, not removed.
* **Unit:** size *S* = {both targets and the 4 shadows}.
* **Report:** utility, fidelity, malformed rate and attack (AUC with interval, TPR) for each size,
  next to 940.

## T2.7: differential privacy (priority 7; only if feasible)

* **Feasibility test (before the plan is approved):** Opacus with DistilGPT-2 on MPS, run for a
  few DP-SGD steps. If it fails or is too slow for the plan, T2.7 is not run, and the report says
  why.
* **If run:**
  * DP-SGD fine-tuning of the target and of 2 shadows (seed 42) at **ε = 8** and **ε = 3**, with
    δ = 1e-5 and per-sample clipping norm 1.0.
  * Poisson sampling at rate 8/940, for 8 epochs, at lr 5e-5 (unchanged). The noise multiplier is
    set by Opacus' RDP accountant to reach the target ε.
  * ε and utility are always reported together: ε, δ, noise multiplier, all utility and fidelity
    metrics, the malformed rate, and attack AUC.
* **Unit:** {target, shadow0, shadow1} at one ε.

## Order and time

Tier 2 runs in the priority order T2.1 → T2.7, after Tier 1, within the approved
`mac_native_runs/COMPUTE_PLAN.md`. A later experiment is dropped first if time runs short. If any
experiment runs more than 50% over its estimate, the run stops and the user is asked.

## Deviations

(none yet)
