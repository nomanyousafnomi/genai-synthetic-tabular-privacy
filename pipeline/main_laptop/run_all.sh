#!/usr/bin/env bash
# Run 2: the whole remaining pipeline as one job.
#   1. three DistilGPT-2 generators with the D2 prefix fix
#   2. the pre-registered evaluation
#   3. the S1 exploratory CTGAN variant and its evaluation
#   4. evidence capture
#
# Resumable: a generator stage whose synthetic CSV already exists is skipped,
# and inside a stage a checkpoint is written every epoch. If this dies, just
# run it again - it continues from the last completed epoch.
set -uo pipefail
cd "$(dirname "$0")/../.."                 # dissertation root
V=.venv/bin/python
E=03_week2_methodology/experiments

step () { echo ""; echo "[$(date '+%F %H:%M:%S')] ===== $* ====="; echo ""; }
die  () { echo "[$(date '+%F %H:%M:%S')] *** FAILED at: $* ***"; exit 1; }

step "1/5 DistilGPT-2 x3 with the D2 prefix fix"
$V -u 03_week2_methodology/code/run_generators.py --only llm || die "run_generators"

step "2/5 pre-registered evaluation (protocol.md)"
$V -u 03_week2_methodology/code/evaluate.py 2>&1 | tee "$E/evaluate.log"
[ "${PIPESTATUS[0]}" -eq 0 ] || die "evaluate"

step "3/5 S1 exploratory: CTGAN with log_frequency=False"
$V -u 03_week2_methodology/code/run_ctgan_lf0.py || die "run_ctgan_lf0"

step "4/5 S1 evaluation"
$V -u 03_week2_methodology/code/evaluate_s1.py 2>&1 | tee "$E/evaluate_s1.log"
[ "${PIPESTATUS[0]}" -eq 0 ] || die "evaluate_s1"

step "5/5 evidence capture"
$V -u 03_week2_methodology/code/capture_evidence.py || die "capture_evidence"

echo ""
echo "[$(date '+%F %H:%M:%S')] PIPELINE COMPLETE"
