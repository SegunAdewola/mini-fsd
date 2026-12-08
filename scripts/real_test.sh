#!/usr/bin/env bash
#
# The real test photos, scored once per floor (P5a). The model list was
# fixed on 2026-12-07, before any test photo was scored, and is the same
# for every floor: the real-val list in overnight.sh, plus the floor model
# trained with openings (S5f) as an ablation.
#
# Usage, from the repo root, with the floor frozen and the manifest
# committed:
#   bash scripts/real_test.sh 14 2>&1 | tee runs/real-test-14.log
#
# Refuses a floor already scored: test photos are used once. If a run
# crashes partway, delete that floor's rows from the jsonl by hand and say
# so in the report.

set -uo pipefail

readonly MANIFEST="docs/real-photo-manifest.json"
readonly OUT="runs/harness/real-test.jsonl"
# The same flags as the real-val runs, so the two tables compare.
readonly RUNS="
floor-classical
floor-segformer-b0-v10
floor-dinov2-s-v10
floor-dinov2-s-v10-coreml --input-size 196
floor-dinov2-s-v10-drops-coreml --input-size 196
detect-yolo26n
detect-rfdetr-nano
"

die() {
  echo "real_test: $*" >&2
  exit 1
}

main() {
  local floor="${1:-}"
  case "${floor}" in
    14 | 02) ;;
    *) die "usage: real_test.sh 14|02" ;;
  esac
  git ls-files --error-unmatch "${MANIFEST}" >/dev/null 2>&1 ||
    die "${MANIFEST} isn't committed; freeze the floor and commit it first"
  git diff --quiet HEAD -- "${MANIFEST}" ||
    die "${MANIFEST} has uncommitted changes; commit them first"
  local dataset="real-test:${floor}"
  if [[ -f "${OUT}" ]] && grep -q "\"dataset\": \"${dataset}\"" "${OUT}"; then
    die "${dataset} is already in ${OUT}; test photos are used once"
  fi

  local candidate sizing failed=0
  local -a flags
  while read -r candidate sizing; do
    [[ -z "${candidate}" ]] && continue
    flags=()
    read -r -a flags <<<"${sizing}"
    echo "== ${candidate} ${sizing} on ${dataset}"
    # macOS bash 3.2 treats an empty array as unset under set -u, hence
    # the guarded expansion.
    if ! pixi run -e cv python -m minifsd.eval.harness \
      --candidate "${candidate}" --dataset "${dataset}" --out "${OUT}" \
      ${flags[@]+"${flags[@]}"}; then
      echo "real_test: ${candidate} failed" >&2
      failed=1
    fi
  done <<<"${RUNS}"
  return "${failed}"
}

main "$@"
