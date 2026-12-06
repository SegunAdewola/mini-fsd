# ADR 0011: Count a fall from geometry, not physics

- Status: Accepted
- Date: 2026-12-06
- Plan step: S4

## Context

S4 adds drops: openings in the floor, like the stairwell between floors 15 and
14, left off Nav2's map so that only the camera can find them. S5 counts how
often the robot drives into one, with and without the safety monitor.

The robot can't fall in the sim. It is a planar base (ADR 0002): slide joints
along x and y and a hinge about z, with no vertical joint, and the floor is a
plane with its contacts switched off. Making it fall would take a vertical
joint, gravity and floor contacts, and floor friction would then change every
speed and closed-loop result measured so far (R3, M4.8, S3).

## Decision

The floor stays flat, with holes. The sim counts a fall when the robot's centre
is over an opening, which means more than half of the robot is past the edge.
From then on it ignores commands and holds the robot still, and it reports the
fall (`Sim.fallen`, then `/sim/fall` from `sim_node`). The floor becomes slabs
around the openings, and a lower floor 3 m down gives the camera something to
see through each hole.

## Consequences

- A fall is exact and the same on every run, with no contact tuning.
- Everything measured on the planar base still holds; with no openings the floor
  renders exactly as before.
- The rule is a threshold. A robot whose centre stops just short of the edge
  counts as safe even though a real one might tip; the report says so.
- Nothing falls but the robot. Clutter and walkers are kept off the openings.

## Alternatives considered

- **A vertical joint, gravity and floor contacts.** The fall would look real,
  but it reopens ADR 0002: floor friction would affect speed tracking, and the
  closed-loop runs so far would no longer compare.
- **Count a fall when any part of the robot is over the hole.** Stricter, but it
  would count a robot that only grazes the edge, which a real robot of this size
  survives.
