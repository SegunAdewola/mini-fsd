# ADR 0010: Let the safety monitor drive only onto floor it has seen

- Status: Accepted
- Date: 2026-11-29

## Context

The safety monitor reads the floor mask instead of depth, because the first
closed-loop runs showed model depth failing up close: on seed 4 a box came out
23 cm too far and the detector lost it. The first design checked that the image
pixels showing the robot's stopping path were floor.

The robot's camera can't see that path. It sits at the robot's centre, 0.5 m up,
level, with a 50 degree vertical field of view. Its lowest ray points 25 degrees
down and meets the floor 1.07 m ahead. The robot's front edge is at 0.2 m, so
the floor from 0.2 to 1.07 m ahead is never in view. The stopping path at the
top speed (0.5 m/s, 126 ms perception latency from E6, MPPI's 3 m/s^2 braking,
0.1 m margin) is about 0.2 to 0.4 m ahead, inside that strip. The same strip
explains part of seed 4: once the box's bottom edge left the image, the
perception pipeline could no longer place the box on the floor.

## Decision

The monitor keeps a short memory of the floor. A grid of 5 cm cells in the
odometry frame, out to 2.5 m around the robot, and holds each cell's last
sighting: floor, not floor, or never seen. Each frame marks the cells the image
covers, placed on the floor with `ground.floor_points` and the robot's true pose
(ADR 0004); the newest sighting wins, so a cell a walker covered reads as floor
again once the walker has gone. At start, the cells within 1.2 m of the robot
are marked floor, the camera's blind 1.07 m plus a margin. Clutter keeps 1 m
clear around the spawn, as a real robot would be switched on standing on clear
floor, and the first frame overwrites the part of the rest it can see. Without
this, the robot could never move, since the floor right in front of it is in the
blind strip whichever way it turns.

Forward motion is allowed only when every cell of the stopping path was last
seen as floor. Sightings don't expire: whatever moves into the blind strip is
out of view there, so a timeout would catch nothing, and it would strand the
robot whenever Nav2 pauses to replan. Turning in place is always allowed. A
frame older than about 0.5 s stops forward motion, as planned. The logic stays
ROS-free in `minifsd.safety` (ADR 0003).

## Consequences

- The robot drives only onto floor it has actually seen. This is the design's
  first negative-obstacle option, so the stairwell openings (ADR 0011) need no
  extra logic: a hole is never seen as floor.
- The robot and the first closed-loop baseline don't change, so the monitor's
  closed-loop test compares like with like. (Amended 2026-12-04: no longer true.
  The first closed-loop runs used the models as FP32 on the CPU, about 262 ms a
  frame, and the perception node now runs the E6 picks in parallel. The
  monitor's test reruns the model condition on the new node as its baseline, and
  the first runs stay in the report as the slow-perception row.)
- Anything that enters the blind strip after its floor was seen, a walker
  stepping in for example, gets through. The fault-injection runs measure how
  often, and the report says so.
- The grid needs the robot's pose with each frame. In the sim that is the true
  pose; a real robot would need odometry good over a few metres.
- Reversing isn't checked: there is no rear camera.

## Alternatives considered

- **Check the image pixels of the stopping path, as first planned.** They are
  never in view.
- **Check the band just past the blind strip, 1.07 m out.** Simple, but the
  robot would stop about 1 m from anything ahead, including the wall behind a
  goal, and it still misses whatever enters the strip.
- **Tilt the camera down about 25 degrees.** The nearest visible floor moves to
  0.42 m, which just covers the stopping path, and the sim's training data
  already includes that tilt. But the robot changes, so the first closed-loop
  runs would need repeating with both conditions, and the models would need
  checking at the new tilt: several machine hours on top of the monitor's own
  runs.
