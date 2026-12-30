#!/usr/bin/env bash
# Tier 2 (EXPLORATORY, not part of the original pre-registered design): runs the approved
# mac_native_runs/COMPUTE_PLAN.md in order. Resumable: re-run to continue (finished jobs skip).
# Each experiment runs under a hard time limit = 1.5 x its estimate; on overrun it stops (rc 3).
# Usage: caffeinate -dimsu ./run_tier2_mac.sh      (optional: ONLY="t24 t25" to run a subset)
set -uo pipefail
REPO="$(cd "$(dirname "$0")" && pwd)"
V="$REPO/.venv/bin/python"; C="$REPO/code_mac"; T2="$REPO/mac_native_runs/tier2"
export PYTORCH_ENABLE_MPS_FALLBACK=1 HF_HOME="$REPO/.cache/hf"
LOG="$T2/run_tier2.log"; mkdir -p "$T2"
cd "$C"
say () { echo "[$(date '+%F %H:%M:%S')] $*" | tee -a "$LOG"; }
lim () {  # lim <minutes> <name> <cmd...>: run with a hard limit; stop the whole run on overrun/failure
  local m="$1" n="$2"; shift 2; local t0; t0=$(date +%s)
  say "START $n (limit ${m} min, disk free $(( $(/bin/df -k "$REPO" | awk 'NR==2{print $4}') / 1048576 )) GB)"
  timeout --kill-after=60 "$((m * 60))" "$@" >> "$T2/${n}.log" 2>&1; local rc=$?
  local dt=$(( ($(date +%s) - t0) / 60 ))
  if [ $rc -eq 124 ] || [ $rc -eq 137 ]; then
    pkill -f "generators_mac.py|t2_dp.py run" 2>/dev/null
    say "OVERRUN $n after ${dt} min (limit ${m}): stopped, ask the user"; exit 3
  fi
  [ $rc -eq 0 ] || { say "FAILED $n rc=$rc after ${dt} min (see $T2/${n}.log)"; exit 1; }
  say "DONE $n in ${dt} min"
}
want () { [ -z "${ONLY:-}" ] || [[ " $ONLY " == *" $1 "* ]]; }
ev () { lim "$1" "eval_$2" "$V" -u t2_eval.py "$2"; }

want t21 && { lim 66 t21_train "$V" -u t2_driver.py t21; ev 20 t21; }
want t22 && lim 165 t22_train_shadows_2-29 "$V" -u t2_driver.py t22 --range=2-29
want t23 && { lim 156 t23_train "$V" -u t2_driver.py t23; ev 20 t23; }
want t24 && { lim 60 t24_train "$V" -u t2_driver.py t24; ev 20 t24; }
want t25 && { lim 42 t25_train "$V" -u t2_driver.py t25; ev 20 t25; }
want t26 && { lim 102 t26_train "$V" -u t2_driver.py t26; ev 20 t26; }
if want t27; then
  for e in 8 3; do for st in target:member shadow0:shadow0_member shadow1:shadow1_member; do
    lim 36 "t27_eps${e}_${st%%:*}" "$V" -u t2_dp.py run "$e" "llm_dp_eps${e}_${st%%:*}" "${st##*:}"
  done; done
  ev 20 t27
fi
want t22 && { lim 411 t22_train_shadows_30-99 "$V" -u t2_driver.py t22 --range=30-99; ev 40 t22; }
say "TIER 2 COMPLETE"
