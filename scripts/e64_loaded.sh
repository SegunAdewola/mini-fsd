#!/usr/bin/env bash
# ShellCheck 0.11 reports calls to in_ros as SC2218 ("only defined later")
# though it is defined above them, as in overnight.sh. A false positive.
# shellcheck disable=SC2218
#
# E6.4 loaded: the perception stack's latency while the demo's other load
# runs beside it. That load is the sim, Nav2 driving a mission and RViz, as
# when the robot runs. The launch uses perception:=truth, so the robot's own
# perception node doesn't run the models a second time; the timed stack
# (minifsd.eval.stack, as for cool and hot) stands in for it. No screen
# recording: at the demo the clips are played, not recorded (decided
# 2026-12-07), and recording would add load the robot never has.
#
# Usage, from the repo root, plugged in, other apps closed:
#   bash scripts/e64_loaded.sh
# It waits until Nav2 accepts goals, sends a mission to the far end of the
# hallway, checks that Nav2 accepted it, times the stack with label
# e6.4-loaded while the robot drives, then stops the launch.

set -uo pipefail

readonly SEED="${SEED:-0}"
readonly ROOM="${ROOM:-108}" # seed 0's farthest room: the longest drive
readonly NAV2_WAIT=120       # seconds
readonly MISSION_WAIT=30     # seconds for Nav2 to accept the goal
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
    # Ctrl-C to ros2 launch itself, which passes it on to each node.
    # launch_pid is the background subshell around it, and bash makes a
    # background job ignore SIGINT, so signalling that pid does nothing.
    pkill -INT -f "ros2 launch mini_fsd_bringup"
    wait "${launch_pid}" 2>/dev/null
  fi
}

# True once the lifecycle manager has brought up all of Nav2's servers.
# bt_navigator alone goes active a few seconds earlier, and a goal sent then
# is rejected.
# ros2 service call waits forever for a service that isn't there yet, so it
# checks the service list first.
nav2_active() {
  local service="/lifecycle_manager_navigation/is_active"
  in_ros "ros2 service list | grep -qx ${service} && \
    ros2 service call ${service} std_srvs/srv/Trigger" 2>/dev/null |
    grep -q "success=True"
}

# Waits for the mission node's answer in the launch log. Succeeds on
# "accepted: room N"; fails on "failed: room N" or after MISSION_WAIT.
mission_accepted() {
  local waited=0
  while ((waited < MISSION_WAIT)); do
    if grep -q "\[mission\]: accepted: room ${ROOM}" "${LOG}"; then
      return 0
    fi
    if grep -q "\[mission\]: failed: room ${ROOM}" "${LOG}"; then
      return 1
    fi
    sleep 1
    waited=$((waited + 1))
  done
  return 1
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
  # A rejected goal leaves the robot parked, and a timing taken then isn't
  # the loaded case; stop before it logs a row.
  if ! mission_accepted; then
    log "Nav2 didn't accept go to room ${ROOM}; see ${LOG}. No timing taken"
    exit 1
  fi

  log "mission accepted; timing the stack, loaded"
  pixi run python -m minifsd.eval.stack --variant picked --label e6.4-loaded
  log "done"
}

main "$@"
