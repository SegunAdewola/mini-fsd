#!/usr/bin/env bash
#
# Times every report candidate in one cool session (T4, E1, E3, E4).
#
# The fanless M1 slows down as it heats, and background work skews p50, so
# the report takes latency only from runs/harness/latency.jsonl (see
# minifsd.eval.report.with_latency). This script fills that log: before
# each run it waits for the machine to go quiet, then lets it cool for a
# fixed pause. Accuracy is logged too but the report ignores it here.
#
# Usage, from the repo root, plugged in, with other apps closed:
#   bash scripts/latency.sh          the report's candidates, 2 threads
#   bash scripts/latency.sh e6       E6.3: each ONNX variant at 1, 2, 4 threads
#   bash scripts/latency.sh e6-size  E6.5: the CoreML floor model at each size
# About 30, 75 and 10 minutes. COOL_SECONDS and MAX_LOAD override the defaults.

set -euo pipefail

readonly OUT="runs/harness/latency.jsonl"
readonly COOL_SECONDS="${COOL_SECONDS:-60}"
# An idle M1 with VS Code open sits near a load of 2 (8 cores), and runs at
# that load matched the earlier clean numbers; 1.5 waited forever.
readonly MAX_LOAD="${MAX_LOAD:-2.5}"
readonly NYU="nyuv2-val"
readonly SIM="coco:data/sim/v10/val"

# candidate and dataset, one pair per line. Each table reads latency from
# one dataset: floor and depth from nyuv2-val, detection from v10 val.
readonly REPORT_RUNS="
floor-classical ${NYU}
floor-segformer-b0 ${NYU}
floor-segformer-b0-v10 ${NYU}
floor-dinov2-s ${NYU}
floor-dinov2-s-v10 ${NYU}
detect-yolo26n ${SIM}
detect-rfdetr-nano ${SIM}
depth-anything-v2-small ${NYU}
depth-student ${NYU}
hydra-floor ${NYU}
hydra-depth ${NYU}
hydra-detect ${SIM}
hydra-all ${NYU}
"

# E6.3: the picked models as ONNX FP32, INT8 and CoreML (E6.2), each at
# every thread cap (ADR 0009). Accuracy comes from the same runs.
readonly E6_RUNS="
floor-dinov2-s-v10-onnx ${NYU}
floor-dinov2-s-v10-int8 ${NYU}
floor-dinov2-s-v10-coreml ${NYU}
depth-student-onnx ${NYU}
depth-student-int8 ${NYU}
depth-student-coreml ${NYU}
detect-yolo26n ${SIM}
detect-yolo26n-int8 ${SIM}
detect-yolo26n-coreml ${SIM}
"
readonly E6_THREADS="1 2 4"

# E6.5: the CoreML floor model at full size and at each smaller input (the
# input's short side). CoreML's time doesn't change with the thread cap
# (E6.3), so 2 threads only.
readonly E6_SIZES="full 196 168 126"

# Prints one "candidate dataset threads [size]" line per run in the named
# set.
runs_for() {
  local candidate dataset threads
  case "$1" in
    report)
      while read -r candidate dataset; do
        [[ -z "${candidate}" ]] && continue
        echo "${candidate} ${dataset} 2"
      done <<<"${REPORT_RUNS}"
      ;;
    e6)
      for threads in ${E6_THREADS}; do
        while read -r candidate dataset; do
          [[ -z "${candidate}" ]] && continue
          echo "${candidate} ${dataset} ${threads}"
        done <<<"${E6_RUNS}"
      done
      ;;
    e6-size)
      local size
      for size in ${E6_SIZES}; do
        echo "floor-dinov2-s-v10-coreml ${NYU} 2 ${size/full/}"
      done
      ;;
    *)
      echo "unknown set '$1': use report, e6 or e6-size" >&2
      return 1
      ;;
  esac
}

# Prints the 1-minute load average.
load_1m() {
  sysctl -n vm.loadavg | awk '{print $2}'
}

# Succeeds while the 1-minute load is at or over MAX_LOAD (awk does the
# float comparison, which bash can't).
is_busy() {
  awk -v load="$(load_1m)" -v max="${MAX_LOAD}" 'BEGIN { exit (load < max) }'
}

# Waits until the machine is quiet, then COOL_SECONDS more.
wait_until_quiet() {
  while is_busy; do
    echo "  load is $(load_1m), over ${MAX_LOAD}; waiting"
    sleep 15
  done
  sleep "${COOL_SECONDS}"
}

main() {
  if ! pmset -g batt | grep -q "AC Power"; then
    echo "On battery: plug in first (macOS throttles on battery)." >&2
    exit 1
  fi
  mkdir -p "$(dirname "${OUT}")"
  local plan
  plan="$(runs_for "${1:-report}")"
  local candidate dataset threads
  local size
  while read -r candidate dataset threads size; do
    echo "== ${candidate} on ${dataset}, ${threads} threads ${size}"
    wait_until_quiet
    # macOS bash 3.2 treats an empty array as unset under set -u, hence
    # the guarded expansion.
    local sized=()
    [[ -n "${size}" ]] && sized=(--input-size "${size}")
    pixi run -e cv python -m minifsd.eval.harness \
      --candidate "${candidate}" --dataset "${dataset}" \
      --threads "${threads}" --out "${OUT}" ${sized[@]+"${sized[@]}"}
  done <<<"${plan}"
  echo "done; lines in the log now:"
  wc -l "${OUT}"
}

main "$@"
