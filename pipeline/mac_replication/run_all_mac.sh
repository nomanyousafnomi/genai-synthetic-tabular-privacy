#!/usr/bin/env bash
# Mac-native full chain (Tier 1: the pre-registered design, unchanged hyper-parameters).
#   ./run_all_mac.sh                 -> new run in mac_native_runs/<timestamp>/
#   ./run_all_mac.sh <existing_run>  -> resume that run (every step skips work already done)
# Steps: env capture, smoke test, data check, splits check, 3 CTGAN, 3 DistilGPT-2, evaluation,
# S1, bootstrap intervals, memorisation check, tables and plots. Never writes outside the run
# folder except gitignored checkpoints in .cache/mac_ckpt/<run>/. Wrap in caffeinate -dimsu.
set -uo pipefail
REPO="$(cd "$(dirname "$0")" && pwd)"
V="$REPO/.venv/bin/python"
C="$REPO/code_mac"
RUN="${1:-$REPO/mac_native_runs/$(date +%Y%m%d_%H%M%S)}"
RUN="$(mkdir -p "$RUN" && cd "$RUN" && pwd)"
export MAC_RUN_DIR="$RUN" PYTORCH_ENABLE_MPS_FALLBACK=1 HF_HOME="$REPO/.cache/hf"
RID="$(basename "$RUN")"
mkdir -p "$RUN/logs"
step () { echo ""; echo "[$(date '+%F %H:%M:%S')] ===== $* ====="; }
die  () { echo "[$(date '+%F %H:%M:%S')] *** FAILED at: $* ***"; exit 1; }
disk () {
  local free; free=$(( $(/bin/df -k "$REPO" | awk 'NR==2{print $4}') / 1048576 ))
  echo "[$(date '+%H:%M:%S')] disk free: ${free} GB"
  [ "$free" -ge 10 ] || die "free disk ${free} GB < 10 GB"
}
run () {  # run <log> <python script> [args]: one step, its own log, fails the chain on error
  local lg="$1"; shift
  "$V" -u "$@" 2>&1 | grep --line-buffered -v -E "^W[0-9]{4} |Redirects are currently|Loading weights|requires_grad=True to a scalar|Consider using tensor.detach" | tee -a "$RUN/logs/$lg.log"
  return "${PIPESTATUS[0]}"
}
cd "$C"

step "0/10 environment capture  (run: $RUN)"
disk
"$V" -c "import mac_common as M; e=M.capture_env('$RUN'); print('devices', e['devices'], '| thermal:', e['thermal'].splitlines()[0])" 2>&1 | grep -v -E "^W[0-9]{4} |Redirects" || die "env capture"

step "1/10 smoke test"
if grep -q '"SMOKE": "PASS"' "$RUN/smoke/smoke_result.json" 2>/dev/null; then echo "skip (passed)"; else
  run smoke smoke_mac.py || die "smoke test (see $RUN/smoke/)"; fi

step "2/10 data check + splits check (must equal the tracked splits)"
if grep -q '"all_identical": true' "$RUN/data_and_splits_check.json" 2>/dev/null; then echo "skip (passed)"; else
  run data_check data_check_mac.py || die "data/splits check"; fi

step "3/10 CTGAN x3"
disk
for st in target:member shadow0:shadow0_member shadow1:shadow1_member; do
  run generators generators_mac.py "$RUN" "ctgan_${st%%:*}" "${st##*:}" --family ctgan || die "ctgan ${st%%:*}"
done

step "4/10 DistilGPT-2 x3"
disk
for st in target:member shadow0:shadow0_member shadow1:shadow1_member; do
  run generators generators_mac.py "$RUN" "llm_${st%%:*}" "${st##*:}" --family llm --run-id "$RID" || die "llm ${st%%:*}"
done

step "5/10 pre-registered evaluation (protocol.md)"
[ -f "$RUN/results/all_results.json" ] && echo "skip (done)" || { run evaluate evaluate_mac.py || die "evaluate"; }

step "6/10 S1 exploratory: CTGAN log_frequency=False x3"
for st in target:member shadow0:shadow0_member shadow1:shadow1_member; do
  run generators generators_mac.py "$RUN" "ctgan_lf0_${st%%:*}" "${st##*:}" --family ctgan --lf0 || die "s1 ${st%%:*}"
done

step "7/10 S1 evaluation"
[ -f "$RUN/results/sensitivity_s1/s1_results.json" ] && echo "skip (done)" || { run evaluate_s1 evaluate_mac.py --s1 || die "evaluate s1"; }

step "8/10 bootstrap intervals"
[ -f "$RUN/results/counts_and_intervals.csv" ] && echo "skip (done)" || { run bootstrap bootstrap_mac.py || die "bootstrap"; }

step "9/10 memorisation check"
[ -f "$RUN/results/memorisation_check.csv" ] && echo "skip (done)" || { run memorisation memorisation_mac.py || die "memorisation"; }

step "10/10 tables and plots (comparison with Linux and Stage A)"
run compare compare_mac.py "$RUN" || die "compare"

echo ""; echo "[$(date '+%F %H:%M:%S')] RUN_ALL_MAC COMPLETE: $RUN"
