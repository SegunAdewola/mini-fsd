#!/usr/bin/env bash
# ShellCheck 0.11 reports every call as SC2218 ("only defined later") in
# this file, though each function is defined above main, which runs last;
# a cut-down copy of wait_until_quiet alone triggers it. A false positive.
# shellcheck disable=SC2218
#
# The overnight batch: the stack's cool and hot latency, the drops runs, two
# repeats of the safety-monitor runs, the perception-fault runs, then the
# floor models and detectors on the real val photos. About 6 hours, with
# nobody at the Mac.
#
# Usage, from the repo root, plugged in, other apps closed:
#   caffeinate -i bash scripts/overnight.sh 2>&1 | tee runs/overnight.log
# caffeinate keeps the Mac awake while the screen sleeps. A step that fails
# is logged and the batch moves on, so one crash can't cost the night.

set -uo pipefail

readonly MAX_LOAD="${MAX_LOAD:-2.5}"
readonly COOL_SECONDS="${COOL_SECONDS:-60}"
# Give up waiting for a quiet machine after this long and run anyway; the
# log says so, and the step's numbers are read with that in mind.
readonly MAX_WAIT_SECONDS="${MAX_WAIT_SECONDS:-1200}"
readonly LOOP="runs/closed_loop"
readonly REAL_VAL_OUT="runs/harness/real-val.jsonl"
# Floor models and detectors on floor 15 (real-val), for the Real Photos
# table: the floor baseline, the two v10 retrains, DINOv2 at the robot's
# 196 px too, and the two detectors on the hand-drawn boxes. The 196 px
# model is the ONNX one the robot runs through CoreML; the PyTorch candidate
# floor-dinov2-s-v10 has a fixed 322 x 238 input and refuses --input-size.
readonly REAL_VAL_RUNS="
floor-classical
floor-segformer-b0-v10
floor-dinov2-s-v10
floor-dinov2-s-v10-coreml --input-size 196
detect-yolo26n
detect-rfdetr-nano
"
# The perception-fault cells: each fault on from the start of the run, and
# one depth scale below 1 (false obstacles) and one above (obstacles pushed
# away), as found while building minifsd.faults.
readonly F2_FAULTS="
blackout
delay --fault-delay 0.8
drop --fault-drop-rate 0.5
depth_scale --fault-scale 0.8
depth_scale --fault-scale 1.25
"

log() {
  echo "[$(date '+%H:%M:%S')] $*"
}

load_1m() {
  sysctl -n vm.loadavg | awk '{print $2}'
}

# Succeeds while the 1-minute load is at or over MAX_LOAD.
is_busy() {
  awk -v load="$(load_1m)" -v max="${MAX_LOAD}" 'BEGIN { exit (load < max) }'
}

# Waits for a quiet machine (at most MAX_WAIT_SECONDS), then cools.
wait_until_quiet() {
  local waited=0
  while ((waited < MAX_WAIT_SECONDS)) && is_busy; do
    sleep 15
    waited=$((waited + 15))
  done
  if ((waited >= MAX_WAIT_SECONDS)); then
    log "load still $(load_1m) after ${waited} s; running anyway"
  else
    log "load $(load_1m); cooling ${COOL_SECONDS} s"
    sleep "${COOL_SECONDS}"
  fi
}

# Runs one step and logs how it ended; never stops the batch.
step() {
  local name="$1"
  shift
  log "== ${name}"
  if "$@"; then
    log "== ${name}: done"
  else
    log "== ${name}: FAILED (exit $?); moving on"
  fi
}

run_closed_loop() {
  pixi run python tools/closed_loop.py --conditions model "$@"
}

main() {
  if ! pmset -g batt | grep -q "AC Power"; then
    log "On battery: plug in first (macOS throttles on battery)."
    exit 1
  fi
  log "start, load $(load_1m)"

  wait_until_quiet
  step "E6.4 cool" pixi run python -m minifsd.eval.stack \
    --variant picked --label e6.4-cool
  # Hot straight after cool, without a rest: heating is the point.
  step "E6.4 hot" pixi run python -m minifsd.eval.stack \
    --variant picked --label e6.4-hot --heat 600

  # The drops runs go before the monitor repeats. They are new, while the
  # repeats firm up a number already in the report, so a short night
  # should cut the repeats. Two openings per floor, the monitor off and
  # on, the monitor runs' seeds.
  wait_until_quiet
  step "S5c drops" run_closed_loop --monitor off on --drops 2 \
    --out "${LOOP}/s5.jsonl"

  local repeat
  for repeat in 2 3; do
    wait_until_quiet
    step "S3 repeat ${repeat}" run_closed_loop --monitor off on \
      --out "${LOOP}/s3-r${repeat}.jsonl"
  done

  local fault settings flags
  while read -r fault settings; do
    [[ -z "${fault}" ]] && continue
    flags=()
    read -r -a flags <<<"${settings}"
    wait_until_quiet
    # macOS bash 3.2 treats an empty array as unset under set -u, hence
    # the guarded expansion (blackout has no settings).
    step "F2 ${fault} ${settings}" run_closed_loop --monitor off on \
      --seeds 0 1 2 --fault "${fault}" ${flags[@]+"${flags[@]}"} \
      --out "${LOOP}/f2.jsonl"
  done <<<"${F2_FAULTS}"

  local candidate sizing
  while read -r candidate sizing; do
    [[ -z "${candidate}" ]] && continue
    flags=()
    read -r -a flags <<<"${sizing}"
    wait_until_quiet
    step "real-val ${candidate} ${sizing}" pixi run -e cv python \
      -m minifsd.eval.harness --candidate "${candidate}" \
      --dataset real-val --out "${REAL_VAL_OUT}" ${flags[@]+"${flags[@]}"}
  done <<<"${REAL_VAL_RUNS}"

  log "all done, load $(load_1m)"
}

main "$@"
