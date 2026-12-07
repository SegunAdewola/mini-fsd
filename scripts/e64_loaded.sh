#!/usr/bin/env bash
# ShellCheck 0.11 reports calls to in_ros as SC2218 ("only defined later")
# though it is defined above them, as in overnight.sh. A false positive.
# shellcheck disable=SC2218
#
# E6.4 loaded: the perception stack's latency while the demo's other load
# runs beside it. That load is the sim, Nav2 driving a mission, RViz and a
# screen recording. The launch uses perception:=truth, so the robot's own
# perception node doesn't run the models a second time; the timed stack
# (minifsd.eval.stack, as for cool and hot) stands in for it.
#
# Usage, from the repo root, plugged in:
#   1. start a screen recording (Cmd+Shift+5, record the whole screen);
#   2. bash scripts/e64_loaded.sh
# It waits for Nav2, sends a mission to the far end of the hallway, times
# the stack with label e6.4-loaded, then stops the launch. The recording
# can double as an M6.3 clip.

set -uo pipefail

readonly SEED="${SEED:-0}"
readonly ROOM="${ROOM:-108}" # seed 0's farthest room: the longest drive
readonly NAV2_WAIT=120       # seconds
readonly LOG="runs/e64-loaded-launch.log"
readonly ROS="source ros2_ws/install/setup.bash"

log() {
  echo "[$(date '+%H:%M:%S')] $*"
}

in_ros() {
  pixi run bash -c "${ROS} && $*"
}

stop_launch() {
  if [[ -n "${launch_pid:-}" ]] && kill -0 "${launch_pid}" 2>/dev/null; then
    log "stopping the launch"
    # Ctrl-C to ros2 launch, which passes it on to each node.
    kill -INT "${launch_pid}"
    wait "${launch_pid}" 2>/dev/null
  fi
}

nav2_active() {
  in_ros "ros2 lifecycle get /bt_navigator" 2>/dev/null | grep -q active
}

main() {
  mkdir -p runs
  pixi run build >/dev/null || exit 1
  log "starting the sim, Nav2 and RViz (log: ${LOG})"
  in_ros "ros2 launch mini_fsd_bringup nav.launch.py seed:=${SEED} \
    perception:=truth rviz:=true people:=2" >"${LOG}" 2>&1 &
  launch_pid=$!
  trap stop_launch EXIT

  local waited=0
  until nav2_active; do
    if ((waited >= NAV2_WAIT)); then
      log "Nav2 didn't come up in ${NAV2_WAIT} s; see ${LOG}"
      exit 1
    fi
    sleep 5
    waited=$((waited + 5))
  done
  log "Nav2 active after about ${waited} s; sending go to room ${ROOM}"
  in_ros "ros2 topic pub --once /mission std_msgs/String \
    \"data: 'go to room ${ROOM}'\"" >/dev/null

  log "timing the stack, loaded"
  pixi run python -m minifsd.eval.stack --variant picked --label e6.4-loaded
  log "done; stop the screen recording"
}

main "$@"
