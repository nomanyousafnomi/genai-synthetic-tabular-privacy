# Pre-specified evaluation protocol

Written **before** any generator was trained or any result seen, so that the
evaluation cannot drift to favour a method. Sizes come from the measurements in
`experiments/bench_cpu.json` and `experiments/bench_stage2.json`; the partition is
in `config.yaml`. Anything that later deviates from this document is recorded in
the "Deviations" section at the bottom, with the reason.

## 0. What is fixed in advance

* Both generators train on the **identical** 940-row member set (94 fraud, 846
  non-fraud). Neither sees the non-member set, the test set or the shadow pool.
* Both generators sample **940** synthetic rows (the fallback of 500 applies to
  both or to neither).
* DistilGPT-2 runs for **8 epochs**, chosen from the compute budget before any
  output was inspected. CTGAN runs for **300 epochs**, its library default.
* No hyper-parameter is changed after results are seen. If a method performs
  badly, that is the result.

## 1. Fidelity

Computed on the 940 synthetic rows against the 940-row member set (the
distribution each generator was asked to learn).

1. **Per-column Kolmogorov–Smirnov.** Two-sample KS statistic for each of the 30
   columns. Report the mean, the median and the worst column. Lower is better.
   Note in advance: the LLM emits values quantised to 2 decimal places, which
   inflates its KS statistic on continuous columns relative to CTGAN. This is a
   real cost of the compact serialisation and will be reported as such, not
   corrected for.
2. **Correlation-matrix distance.** Pearson correlation matrices of real and
   synthetic data; report the mean absolute difference over the 435 unique
   off-diagonal pairs, and the Frobenius norm of the difference.
3. **Train-Synthetic-Test-Real (TSTR).** Train a classifier on synthetic data,
   evaluate on the **real test set held at the natural 0.173% fraud rate**
   (54,430 rows). Two classifier families, fixed in advance:
   * tree-based: `RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42)`
   * neural: `MLPClassifier(hidden_layer_sizes=(64,32), max_iter=400, random_state=42)`
   Report **PR-AUC** (average precision) and **F1 on the fraud class**, against a
   **Train-Real-Test-Real** reference trained on the member set. PR-AUC is the
   headline because at 0.173% positives accuracy is meaningless.
   If a generator produces only one class, TSTR is reported as undefined rather
   than as zero, and the reason is stated.

## 2. Privacy — shadow-model membership inference

Following Shokri et al. [6], adapted to a generative target: the attacker sees
**only the synthetic output**, not the generator's weights.

* **Shadow models.** `n_shadows: 2` generators of the same family and identical
  hyper-parameters, each trained on its own 940-row member set drawn from the
  shadow pool, with its own disjoint non-member set. Shokri et al. state shadow
  training sets may overlap each other; they may not overlap the target's.
  Two shadows is the minimum that calibrates an attack at all and is far below
  the 10–100 Shokri used. This is a stated limitation, not a finding.
* **Attack features**, computed for a real record *x* against synthetic sample
  *S*, after standardising all 30 columns using the mean and standard deviation
  **of S** (the attacker has no access to real statistics):
  1. distance to the nearest synthetic record, `min_s ||x - s||`
  2. mean distance to the 5 nearest synthetic records
  3. ratio of (1) to (2) — a local-density signal
  4. per-column maximum absolute deviation from the nearest synthetic record
* **Attack model.** `LogisticRegression(max_iter=1000)` on those four features,
  trained on the pooled shadow member/non-member examples, applied to the target.
  Kept deliberately light for CPU.
* **Reporting.** ROC curve and AUC; **TPR at 1% FPR and at 0.1% FPR**;
  disaggregated into fraud and non-fraud records. Carlini et al. [11] argue
  average-case AUC hides attacks that confidently expose a few individuals, so
  the low-FPR figures are the ones that matter.

### Resolution limit — stated before running

FPR resolution is bounded by the number of non-member records.

| Group | Non-members | 1 FP equals | 0.1% FPR resolvable? |
|---|---|---|---|
| Overall | 9,400 | 0.0106% FPR | yes — 9.4 FP |
| Non-fraud | 9,306 | 0.0107% FPR | yes — 9.3 FP |
| **Fraud** | **94** | **1.06% FPR** | **no** |

For the fraud subgroup, 0.1% FPR is below the resolution of the evaluation set;
TPR at 1% FPR corresponds to roughly a single false positive and is therefore
extremely noisy. Both will be reported as *not resolvable* rather than as a
number, and the fraud subgroup will be discussed via its ROC curve and AUC only.

## 3. Outputs

Every table as CSV in `../04_week3_evaluation/results/`, every plot as PNG at
single-column width (3.4 in) in `../04_week3_evaluation/figures/`, raw logs and
terminal captures in `../04_week3_evaluation/evidence/`.

## Index of deviations and post-hoc additions

| Ref | What | Before any result? |
|---|---|---|
| **D1** | Deduplication (9,144 exact duplicates once Time is absent) and the set-size rescaling that follows | yes |
| **D2** | Train/generate prefix mismatch found and fixed; all three language models re-run; sampling cap raised 6 → 12 passes with equal-count truncation | no — found by diagnostic after run 1, but no metric or hyper-parameter changed |
| **C1** | CTGAN's 40.7% synthetic fraud share explained by `log_frequency=True`; **nothing changed** | clarification only |
| **S1** | Exploratory `log_frequency=False` run, reported separately and never used to pick a winner | no — explicitly post-hoc |

Full entries below.

## Deviations

**D1 — deduplication, and the size changes that follow (before any run).**
The OpenML distribution (`data_id=1597`) omits the `Time` column present in the
Kaggle release, and without it **9,144 of the 284,807 rows (3.2%) are exact
duplicates**, including 19 duplicated fraud rows. Duplicates were not anticipated
when the partition was first written. They are dropped before splitting, because
a "non-member" that is a byte-identical copy of a member record is effectively a
member, and leaving them in would make the membership-inference result
uninterpretable. The deduplicated dataset has **275,663 rows and 473 frauds**.
The per-group fraud count therefore drops from 98 to 94 and every set is rescaled
with its ratio held constant (member 940 rows at 1:9; non-member 9,400; TSTR test
54,430 at the natural rate; shadow pool 10,340 repartitioned per shadow).
`n_synthetic` drops 980 to 940 to stay equal to the member set. No metric,
classifier or hyper-parameter changed, and nothing here was informed by a result:
no generator had been trained when this was written.

**C1 — CTGAN's synthetic fraud rate: checked, and deliberately not changed.**
The CTGAN output contains 40.7% fraud rows against 10% in the member set. This
was investigated before the final evaluation and is **not** a configuration
error. `Class` is declared in `discrete_columns`, and every CTGAN setting except
`enable_gpu=False` is the library default (`epochs=300`, `batch_size=500`,
`log_frequency=True`, `pac=10`). The cause is `log_frequency=True`, CTGAN's
default: `DataSampler` stores `log(count + 1)` normalised as the category
probability, and `sample_original_condvec` draws the generation condition from
that same array despite its docstring saying "original frequency". For the member
set this predicts a fraud share of log(95)/(log(847)+log(95)) = **0.4032**;
the three independent CTGAN runs produced 0.4074, 0.4074 and 0.4106. The
prediction matches the observation, so the behaviour is a documented property of
the method under its published defaults, not a mistake in this study.

`log_frequency` was **not** switched off. Doing so after observing the downstream
scores would be exactly the post-hoc tuning this protocol exists to prevent. The
behaviour is instead reported as a finding, since it bears directly on the
Train-Synthetic-Test-Real result.

**S1 — post-hoc sensitivity analysis: CTGAN with `log_frequency=False`.**
**Exploratory. Added after seeing C1. Not part of the pre-registered design, and
not used to select a preferred method.**

C1 established that CTGAN's 40.7% synthetic fraud rate follows from
`log_frequency=True`, its library default. The natural question — what the same
model does when the condition vector is drawn from true rather than log
frequencies — cannot be answered inside the pre-registered design, because the
question itself was prompted by a result. It is therefore run and reported
separately, under this label.

* Identical in every other respect: same member set, same seeds, same epochs
  (300), same batch size (500), same `discrete_columns=["Class"]`, same number of
  sampled rows, same two shadow generators, same metrics.
* Run from `code/run_ctgan_lf0.py` and scored by `code/evaluate_s1.py`, so the
  pre-registered pipeline files and their outputs are untouched. Results land in
  `04_week3_evaluation/results/sensitivity_s1/`, never overwriting a
  pre-registered table.
* Reported in the paper as one clearly labelled exploratory row with an explicit
  statement that it is post-hoc. The pre-registered CTGAN configuration remains
  the one the paper's comparison and conclusions rest on.
* It is run only after the language-model stages complete, so it costs the main
  experiment no time.

**D2 — train/generate prefix mismatch: fixed, and all three language models re-run.**

*The fault.* Run 1 built training sequences as `[row tokens] + <|endoftext|>`
with no leading BOS, but sampled from a prompt consisting of a single
`bos_token_id`. For GPT-2 that is the **same token id (50256) as EOS**, so the
model was asked to continue from a token it had only ever seen as a terminator:
`P(first token | 50256)` was never trained, and the first field of every
generated row was drawn from that untrained conditional.

*How it was found.* A read-only diagnostic run after run 1 completed, prompted by
the implausible synthetic fraud share. Nothing was changed while it ran.

*The evidence.* V1 — and only V1 — lost its sign. Across the three run-1 models
the fraction of negative V1 values was 0.000, 0.011 and 0.000 against **0.532**
in the training data, and generated V1 spanned [0.00, 1.48] against a real range
of [-32.54, 2.33]. Every other column tracked the real sign distribution closely
(all-column negative fraction 0.479–0.488 against 0.514 real). A length-cap
explanation was ruled out: the longest serialised row is 110 tokens against a
120-token generation cap, and no row of either class exceeds it.

*The fix.* One change: the BOS token is prepended to each training sequence, so
the prefix the model is trained on is the prefix it is sampled from. The
generation call is untouched. `max_length` stays at 128 (the per-row budget
becomes 127 + BOS).

*What did not change.* Epochs (8), learning rate (5e-5), seeds, serialisation
(compact, 2 dp), `top_p` (0.95), temperature (1.0), `max_new_tokens` (120),
train and sample batch sizes, the member set, the splits, and every metric in
this protocol. CTGAN is unaffected and was not re-run.

*Sampling passes.* Run 1 capped sampling at 6 passes, and `llm_shadow0` hit that
cap with 821 of 940 rows. The cap is raised to 12 passes with a 45-minute
wall-clock guard per model so each model can reach 940 valid rows. If any model
still falls short, **all** synthetic sets are truncated to the smallest valid
count before evaluation so the comparison stays like-for-like, and the truncation
is reported.

*Run 1 is archived, not deleted,* in `experiments/run1_prefix_fault/`, and is
reported alongside run 2 so the effect of the fix is visible. No number in the
paper comes from run 1.

**M1 — memorisation check (read-only, after the fact).**
Prompted by the language model's unexpectedly strong utility from only 24
synthetic fraud rows. For each synthetic fraud row, nearest-neighbour distance
was computed in member-standardised feature space to the 94 **member** fraud
rows (seen in training) and to the 94 **non-member** fraud rows (never seen).
Copying would show as distances to members that are both small and
systematically smaller than to non-members.

| | DistilGPT-2 | CTGAN |
|---|---|---|
| median NN to member fraud | 9.382 | 7.911 |
| median NN to non-member fraud | 9.770 | 8.004 |
| ratio member / non-member | 0.960 | 0.988 |
| rows below the member-to-member floor (0.434) | 0 | 0 |
| exact 2 dp duplicates of a member row | 0 | 0 |

Real fraud rows sit a median of 3.436 from each other; synthetic fraud rows sit
~9.4 from the nearest real one. Neither generator prefers rows it was trained on
(ratio ≈ 1.0), and for the language model 15 of 24 rows being nearer a member is
within chance (two-sided binomial p = 0.31; the one-sided value is 0.15). CTGAN's
227 of 383 is above chance two-sided (p < 0.001) but the effect is negligible
(ratio 0.988), consistent with its slightly-above-chance attack AUC. The utility is generalisation, not copying. No claim
was softened as a result; a one-sentence statement of this check was added to
Section IV. Script: `code/memorisation_check.py`; output:
`04_week3_evaluation/results/memorisation_check.csv`.

**A1 — leakage-ordering wording audit.**
The membership-inference intervals overlap ({0.522, 0.562} for DistilGPT-2 and
{0.505, 0.547} for CTGAN), so no claim that either generator leaks more than the
other is supportable. The Discussion previously described the language model as
having "the marginally stronger membership signal" and inferred that "a
generator learning more leaks more"; both were removed. The Abstract's
side-by-side AUC values were replaced with a statement that the two are
statistically indistinguishable. No result changed.
