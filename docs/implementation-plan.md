# Mini FSD implementation plan

The build order. Follow it top to bottom. Each numbered step is one commit.

<!-- toc -->

## Contents

- [How to use this](#how-to-use-this)
- [Milestones](#milestones)
- [Testing ladder](#testing-ladder)
- [When surprises happen](#when-surprises-happen)
- [M0 Bootstrap](#m0-bootstrap)
- [M1 Walking skeleton](#m1-walking-skeleton)
- [M2 Data engine and real data](#m2-data-engine-and-real-data)
- [M3 Model comparison E1 to E3](#m3-model-comparison-e1-to-e3)
- [M4 Model perception in the loop, E4 and E5](#m4-model-perception-in-the-loop-e4-and-e5)
- [M5 Edge and safety](#m5-edge-and-safety)
- [M6 Report and demo](#m6-report-and-demo)
- [Later](#later)
- [Open follow-ups](#open-follow-ups)
- [Hours log](#hours-log)
- [Decisions and changes log](#decisions-and-changes-log)

<!-- tocstop -->

## How to use this

- Work one step at a time, in order within a track. A step is done when its test
  is green, lint and types pass, and it is committed.
- Declare a learning mode at the start of each step: A (I write, Claude
  coaches), B (Claude writes the failing test and a skeleton, I fill the holes),
  or C (Claude writes boilerplate, I explain it back). Default for core logic is
  B; boilerplate is C.
- TDD always: write the failing test named in the step, watch it fail for the
  right reason, then implement.
- One step is one commit, using the message shown. Mention the step in the
  commit body, for example "Implements step V1".
- Tags: `[CV]` computer vision, `[R]` robotics, `[infra]` repo and tooling. Log
  hours per tag in the [hours log](#hours-log). The course asks for about 50%
  CV.
- Check off a step (`- [x]`) in the same commit that completes it.

## Milestones

| Milestone                       | Goal                                                         | Target date                       |
| ------------------------------- | ------------------------------------------------------------ | --------------------------------- |
| M0 Bootstrap                    | Mature repo: env, tooling, CI, GitHub                        | Nov 22                            |
| M1 Walking skeleton             | Every box exists in thin form, data flows end to end         | Nov 24 (progress update, halfway) |
| M2 Data engine and real data    | 10k randomized sim frames, real val/test photos, calibration | Nov 28                            |
| M3 Model comparison E1 to E3    | Detection, floor segmentation, depth picked on real val      | Dec 2                             |
| M4 Model perception in the loop | Chosen model feeds the Nav2 costmap; E4 and E5               | Dec 5                             |
| M5 Edge and safety              | E6 latency table, safety monitor, drops, fault injection     | Dec 7                             |
| M6 Report and demo              | IEEE report and code (Dec 8), demo script (Dec 15)           | Dec 8 / Dec 15                    |

M1 runs two tracks side by side. The CV track (V steps) needs no ROS, so it
fills the time when the robot track (R steps) is blocked, for example during
`pixi install`.

## Testing ladder

What "tested" means at each level:

1. **Unit.** Pure logic in `src/minifsd`, no ROS, no files. `pytest`.
1. **Property.** Invariants that must hold for any input, checked with
   Hypothesis on hundreds of generated cases. Used wherever a rule is easier to
   state than a list of examples: generator invariants, round trips (pixel to
   floor to pixel), metric properties (IoU is symmetric and in [0, 1]).
1. **Node smoke.** One ROS node runs in-process for a couple of seconds and
   publishes what it should. Lives in each ROS package's `test/`.
1. **Launch integration.** The full launch comes up and topics flow at the
   expected rates (`ros2 topic hz`). Run by hand at milestone ends; scripted
   later if time allows.
1. **End to end.** A recorded sim run that reaches a typed room goal, and the
   demo script on a folder of images.

Floats are compared with `pytest.approx` or `numpy.testing.assert_allclose`,
with a tolerance that has a stated reason.

## When surprises happen

The plan is a living document. If reality diverges (an assumption breaks, a
better approach appears, a library misbehaves):

1. Stop. Do not silently deviate.
1. Discuss and decide with Claude in plan mode.
1. Update the affected steps here and add a dated entry to the
   [decisions and changes log](#decisions-and-changes-log).
1. If it changes the design, write an ADR in `docs/decisions/`.
1. Commit the doc update as its own `docs:` commit before resuming code.

## M0 Bootstrap

- [x] 0.1 `[infra]` docs: implementation plan, repo map, docs index, ADR
  template and ADRs 0003 to 0006. Test: links resolve; markdownlint clean after
  0.2.
- [x] 0.2 `[infra]` Rename the repo to `~/Downloads/mini-fsd`, create the public
  GitHub repo `SegunAdewola/mini-fsd`, push `main`. Done before any pixi
  install, because pixi environments store absolute paths. To move it later,
  clone fresh and run `pixi install` there. Test: `git remote -v` shows the
  repo; README renders on GitHub.
- [x] 0.3 `[infra]` chore: Google style toolchain (ruff, mypy, mdformat,
  markdownlint, Vale, shellcheck, shfmt, yamllint, actionlint), pixi lint
  environment and tasks, one-time markdown reflow, README, LICENSE, PR template.
  Test: `pixi run -e lint lint` clean.
- [x] 0.4 `[infra]` build: pixi env and `pixi.lock`; spike checks. Test:
  talker/listener talk; `rviz2` opens; Nav2 is installed; MuJoCo renders
  offscreen inside the env. Write ADR 0001 with measured env size and versions.
  (The `map_server` check moved to R8, which serves the real map.)
- [x] 0.5 `[infra]` build: `src/minifsd` package (hatchling, editable install
  through pixi), `tests/`, Hypothesis. Test: `pixi run test` passes a smoke test
  that imports `minifsd`.
- [x] 0.6 `[infra]` ci: GitHub Actions lint and test jobs on `macos-26`. Tests
  run in a ROS-free pixi `core` environment, so a ROS import in `src/minifsd`
  fails CI. No branch protection (solo project, direct pushes to `main`). Test:
  `actionlint` passes; the first push goes green.

## M1 Walking skeleton

Goal: every box in the architecture exists in a thin form and data flows end to
end. Big integration problems show up now, not in December.

### CV track

- [x] V1 `[CV]` feat(eval): `minifsd.eval.metrics` with `floor_iou`, `abs_rel`
  and `delta1`. Test: hand-computed cases, plus properties: IoU is in [0, 1],
  symmetric, and 1 for identical masks; `abs_rel(x, x) == 0`;
  `delta1(x, x) == 1`; both depth metrics ignore invalid (zero or non-finite)
  ground truth.
- [x] V2 `[CV]` feat(data): `minifsd.data.nyuv2` loader for the NYU Depth V2
  labeled set (images, depth, floor mask from the class named "floor", looked up
  in the file) with the official 795/654 split. Test: a tiny synthetic `.mat`
  fixture with known values; shapes, dtypes and the floor mask match.
- [x] V3 `[CV]` feat(perception): `minifsd.perception.floor_classical`, region
  growing from a bottom-center seed with an edge stop. Test: a synthetic image
  with a known floor region gives IoU above 0.95; the mask is empty or contains
  the seed (property); nothing above the horizon (property). Tune on NYUv2
  train, report floor IoU on NYUv2 test once.
- [x] V4 `[CV]` feat(geometry): `minifsd.geometry.camera` checkerboard
  calibration (OpenCV): `find_corners` (9 x 6 inner corners, sub-pixel) and
  `calibrate` (intrinsics, distortion, rms). The pinhole model came with R10.
  Changed 2026-11-26: tests use generated boards with a known truth, not
  OpenCV's sample images (not shipped with pip OpenCV) or MuJoCo renders (the
  sim has no place in a geometry test). Test: noiseless corners projected from a
  known camera give it back within 1% (property); corners on a warped board
  image are found within 0.5 px; a blank image finds none. The real camera is
  checked in P2.
- [x] V4b `[CV]` feat(geometry): the ground-plane mapping from a floor pixel to
  metres. Moved to M4.1 (2026-11-26), where the per-frame depth scale needs it.
- [x] V5 `[CV]` feat(perception): zero-shot Depth Anything V2 Small on NYUv2
  test, with metric scale from a least-squares fit (report both) and M1 latency.
  Needs the pixi `cv` environment (torch, transformers); discuss before adding.
  Test: output shape and dtype on one image; AbsRel below a loose bound on 20
  images.
- [x] V6 `[CV]` feat(eval): `minifsd.eval.harness` CLI. Any candidate on any
  split gives accuracy plus p50 and p95 latency and peak memory under a thread
  cap. Test: a fake candidate with known output and a fixed sleep gives the
  expected metric and a latency within tolerance.
- [x] V7 `[CV]` feat(data): `minifsd.data.datagen` renders RGB, floor mask and
  depth from the sim (needs R3), split by floor-plan seed. Test: no seed in two
  splits (property); mask and depth line up with the RGB frame.
- [x] V8 `[CV]` feat(demo): `minifsd.demo` CLI, folder of images in, overlay
  images out (classical floor baseline for now). Test: two input images give two
  output files of the same size.
- [x] V9 `[CV]` feat(perception): input-size sweep for Depth Anything V2 Small
  through the harness (`--input-size`), the first accuracy vs latency curve.
  Added after V6 showed the model at 20 times the budget. Test: any multiple of
  14 works as the short side and keeps the aspect ratio (property); the size
  shows in the candidate's name.

### Robot track

- [x] R1 `[R]` feat(world): `minifsd.world.floor_plan.generate_floor_plan`, a
  seeded hallway with numbered rooms. Test (properties over seeds): room numbers
  unique; door gaps open; hallway closed elsewhere; spawn clear of walls; same
  seed gives the same layout; `rooms_per_side=0` raises `ValueError`.
- [x] R2 `[R]` feat(world): `minifsd.world.mjcf.build_mjcf`, a planar base (ADR
  0002\) with a front camera. Test: compiles; named joints, actuators and camera
  exist; the camera looks along +x at 0.5 m; one sign plate per room.
- [x] R3 `[R]` feat(world): `minifsd.world.sim.Sim` with unicycle drive, command
  watchdog, clamping and RGB plus depth rendering. Test: drives 0.5 m in 1 s;
  turns 1 rad in 1 s; stops within 0.5 s of the last command; clamps at 3 m/s;
  walls block it; depth to the end wall is right within 5 cm; `body_to_world`
  keeps speed (property).
- [x] R4 `[R]` feat(geometry): `minifsd.geometry.frames`, quaternions, the
  optical frame rotation and camera intrinsics from field of view. Test: optical
  axes map to base axes; fy for 240 px at 50 degrees; quaternions stay unit
  length and yaw round-trips (property).
- [x] R5 `[R]` feat(sim): ROS package `mini_fsd_sim` with `sim_node` publishing
  `/clock`, `/odom`, `/tf`, `/tf_static`, camera, depth and camera info;
  subscribes `/cmd_vel`. Test: in-process smoke test receives odom and an image,
  and odom x grows after a forward command.
- [x] R6 `[R]` feat(bringup): `mini_fsd_bringup` launch file, RViz config,
  `pixi run sim` and `pixi run teleop`. Test (by hand): RViz shows the camera;
  teleop drives; walls stop the robot; closing teleop stops it. Record the Week
  9 video.
- [x] R7 `[R]` feat(world): `minifsd.world.occupancy`, layout to occupancy grid
  (PGM plus YAML for `map_server`). Test: wall cells occupied, door cells free
  (property).
- [x] R8 `[R]` feat(bringup): Nav2 on the generated map with ground-truth pose
  (ADR 0004), Smac 2D planner and MPPI controller. Test (by hand): a goal
  clicked in RViz reaches the target.
- [x] R9 `[R]` feat(mission): `minifsd.mission.goals.parse_goal` ("go to room
  103" to a pose in front of that door) and `mission_node` sending
  `NavigateToPose`. Test: every room in a layout resolves (property); unknown
  rooms raise.
- [x] R10 `[R]` feat(perception): `perception_node` stub, depth image to
  PointCloud2 in the robot frame, into the local costmap. Reuses V4's
  projection. Test: a pixel's point projects back to that pixel (property);
  obstacles appear in the costmap in RViz.

## M2 Data engine and real data

Scope: domain randomization (textures, lighting, camera height 0.3 to 1.6 m,
distractors, blur, noise), sign text, COCO boxes, about 10k frames split by
seed; real photos from one building, labeled with SAM 2 help (floor 15 = val,
floors 14 and 2 = test, decided 2026-11-22); Pixel 8a calibration. Domain
randomization came first (D1 to D6). Sign text and boxes follow (D7 to D9). The
real-photo steps (P1 to P5) wait for the photos, which are not taken yet.

- [x] D1 `[CV]` feat(world): camera height 0.3 to 1.6 m, pitch 0 to 25 degrees
  down and roll within 5 degrees, sampled per frame by the data engine.
  `Sim.set_camera` moves the camera without rebuilding the model; the robot's
  body is hidden from its own camera; meta.jsonl records the camera pose. The
  ROS sim keeps its fixed level camera at 0.5 m. Test: rendered floor pixels
  back-project to the floor plane (z = 0) for several heights, pitches and
  rolls, using camera math written independently in the test.

- [x] D2 `[CV]` feat(world): vertical field of view 50 to 75 degrees per frame,
  with intrinsics recorded per frame. Test: the recorded intrinsics match the
  rendered geometry.

- [x] D3 `[CV]` feat(world): floor, wall and ceiling appearance per plan (flat,
  tiles, speckled carpet) from MuJoCo's built-in procedural textures, no new
  dependency. Test: floor labels are the same under any texture; the same seed
  gives the same pixels and another seed different ones.

- [x] D3b `[CV]` feat(world): glass room fronts, as in the campus building.
  About half the plans get glass on a share of the hallway-facing wall segments;
  end and back walls stay solid. Glass is labelled as the wall it is: no floor
  behind it, depth to the glass, since the robot can't drive through. Test: with
  glass, the floor mask and depth match the solid wall while the RGB changes;
  only hallway fronts turn to glass.

- [x] D4 `[CV]` feat(world): lighting per plan (intensity, direction, ambient).
  Test: image brightness stays in range, never black or blown out.

- [x] D5 `[CV]` feat(data): camera effects after rendering (blur, sensor noise,
  exposure and gamma, JPEG artefacts) in a pure OpenCV module. Test: shape and
  dtype kept, labels untouched, same rng gives the same output (properties).

- [x] D6 `[CV]` data: generate v8, about 10k frames split by seed; record time
  and disk size; harness sanity run. Test: the split check from V7. Also count
  frames with almost no floor in view (a camera facing a wall from 0.35 m) and
  bias poses toward open views if they are common.

- [x] D7 `[CV]` feat(world): room numbers on the sign plates. Each sign gets a
  texture drawn with OpenCV (`putText`: the room number, a random Hershey font,
  dark on light or light on dark, sometimes a short word such as "Lab" above),
  written into the compiled model's texture memory before the first render. The
  sign reader (M5) runs off-the-shelf OCR on sign crops, so the sim needs
  readable numbers for it to be tested on. No new dependency. Test: each sign's
  texture holds its own room number (drawn again in the test and compared); a
  camera facing a sign renders it with contrast; signs stay visual only.

- [x] D8 `[CV]` feat(data): 2D boxes per frame for obstacles (clutter), doors
  and room signs, from the renderer, written as one COCO JSON per split, with
  four categories in a fixed order: obstacle, door, room_sign, person (person
  boxes come from COCO, D10; sim frames have none). Boxes are modal: the tight
  extent of what is visible, as COCO does it, dropped under a minimum pixel
  count. Each door gets a visible frame (jambs and head, a match for real door
  frames) plus a thin panel across the opening in a geom group the camera never
  draws; a label-only render with the panels on gives the door's visible extent,
  opening included. Obstacles seen through glass get boxes too, from a label
  render with the glass hidden. Test: a sign's box matches its projected
  corners; a door's box spans jamb to jamb; a box behind glass exists; a fully
  hidden object has none; boxes lie inside the image (property); the COCO file
  loads with the categories in order.

- [x] D9 `[CV]` data: generate v9 with signs and boxes, same split sizes and
  seeds as v8. Test: the split check; box counts per class per split recorded
  here; harness sanity run.

- [x] D10 `[CV]` data: COCO person subset for the detector's person class
  (decided 2026-11-25, option 3): COCO 2017 images that hold a person of at
  least 32 x 32 px, about 5k train and 500 val, from the full instances files.
  People keep their boxes, and COCO's furniture and floor clutter (chair, couch,
  bench, bags, suitcase, plant, bed, table, fridge, bicycle) become obstacle
  (option a), so a real chair is never learned as background. Doors and signs
  have no COCO category; training must treat them as unlabeled on COCO images
  (T3). Test: kept annotations are people or mapped obstacles in our category
  ids; unmapped categories are dropped; image ids are unique; the subset is
  reproducible from a seed; the obstacle names are checked against the real
  file.

- [x] D11 `[CV]` feat(world): furniture with raised surfaces (added 2026-11-25
  after E2a). SegFormer trained on v9 scores 0.99 on sim val but marks real
  counters, desks, beds and sofas as floor on nyuv2-val (precision 0.42): v9 has
  no tables, and its boxes are flat colours while its floors are textured.
  Clutter gains kinds: tables (top on four legs, floor visible underneath) and
  desks (top on two side panels) beside the solid boxes, which stand in for
  counters, beds and sofas. Tops and boxes get textures from the floor's own
  families (checker, tiles, carpet, plain), sometimes the floor's exact look, so
  texture alone can't tell floor from furniture. The default stays plain boxes,
  so v9 and the ROS world are unchanged. Test: default clutter is the same as
  before (pinned); every kind appears and stays reachable; a table is a top and
  four legs that label as one obstacle; tops use their surface's material;
  furniture looks are drawn after every other look value.

- [x] D12 `[CV]` data: generate v10 with furniture, same split sizes and seeds
  as v9. Test: the split check; box counts per class; harness sanity run.

Real photos, once they are taken (protocol: docs/real-photo-protocol.md):

- [ ] P1 `[CV]` feat(data): `minifsd.data.real` import check: count per floor
  and height block (from the card photos), resolution, EXIF focal length
  present, card photos removed. Test: on a small fixture folder of generated
  JPEGs with and without EXIF.
- [ ] P2 `[CV]` data: Pixel 8a calibration with V4's code on the checkerboard
  photos (same lens and settings as the protocol). Record fx, fy, cx, cy,
  distortion and the reprojection error here. Test: reprojection error under 1
  px; the intrinsics agree with the EXIF focal length within 5%.
- [ ] P3 `[CV]` feat(data): the labelling tool, floor masks and boxes in one
  pass per photo (decided 2026-11-26). SAM 2.1 small through transformers,
  already in the `cv` env, so no new dependency (SAM 3 takes text prompts but
  its weights are gated, as DINOv3's were). Left-click marks floor, right-click
  not-floor, and SAM redraws the mask; boxes are dragged by hand (doors and
  signs are rectangles) and given a class by key. Saved next to each photo: a
  full-size binary `.floor.png` and a `.boxes.json` of D8's `Box2D` fields, so
  P5 builds the COCO file with `boxes.to_coco`. Logic in
  `minifsd.data.real_labels`, the window and SAM calls in `tools/label_real.py`.
  Test: undo and reset of clicks; window to photo coordinates round-trip; a drag
  in any direction gives a box clipped to the photo; the best of SAM's proposals
  is kept; masks are binary and the photo's size; labels round-trip; finished
  photos are skipped on resume.
- [ ] P4 `[CV]` data: label every real photo with the P3 tool, floor 15 first
  (model choice needs val). Every mask and box is checked by eye; the report
  says SAM helped.
- [ ] P5 `[CV]` data: freeze the real split. A manifest with each photo's
  SHA-256, floor and height; floors 14 and 2 are test, used once for the final
  numbers. Test: the loader refuses a test photo whose hash is not in the
  manifest.

## M3 Model comparison E1 to E3

Scope: train and compare the candidates for floor segmentation (E2), detection
(E1) and depth (E3) on Colab's free tier (ADR 0007), and score every one through
the harness, so accuracy and latency come from the same code. Ordered by what
the report needs most: E2 first (it carries the floor IoU success criterion),
then E1, then E3. The real photos aren't taken yet, so models are picked on sim
val (v9) plus an NYUv2 val subset (from NYUv2 train, so NYUv2 test stays clean),
and real floor 15 confirms the pick once P3 is done. If behind, the design's
rule holds: 2 candidates per experiment.

- [x] T1 `[CV]` feat(eval): detection metrics in the harness: mAP at IoU 0.5 per
  class and averaged, written in our code (VOC-style all-point interpolation)
  rather than adding pycocotools. Crowd regions are ignored, as in COCO. Test:
  perfect boxes give 1.0; boxes shifted past IoU 0.5 give 0; a missed object
  lowers recall by its share (properties); a crowd match is neither a hit nor a
  false alarm.

- [x] T2 `[CV]` build: training on Colab's free tier (ADR 0007; Explorer is the
  fallback). `minifsd.train.pack` zips a dataset folder uncompressed for Google
  Drive; a thin notebook mounts Drive, installs the repo from GitHub at a pinned
  commit, copies and unzips the data, and calls `minifsd.train` modules;
  checkpoints go to Drive every epoch and runs resume from them. Test: a pack
  and unpack round trip keeps every file byte for byte; a training module's
  smoke run on 20 images on CPU (the `cv` environment) writes a checkpoint and
  resumes from it.

- [x] T3 `[CV]` feat(train): dataset adapters from v9 and COCO people to each
  trainer's format: YOLO txt labels, RF-DETR's COCO folders, and floor-mask
  pairs for segmentation. Furniture on COCO images is labeled obstacle (D10,
  option a); unlabeled doors and signs on COCO images are settled at E1a, since
  the adapters are the same either way. Test: a box survives the round trip to
  each format and back to pixels; every image keeps its labels; class ids match
  `boxes.CATEGORIES`.

- [x] E2a `[CV]` exp: SegFormer-B0 (ImageNet-pretrained, Hugging Face) for floor
  segmentation on v9 train. Score floor IoU on v9 val and the NYUv2 val subset,
  and latency at the camera's size, through the harness. Test: the harness
  candidate loads a checkpoint and returns a (H, W) bool mask; results logged to
  runs/harness/results.jsonl.

- [x] E2b `[CV]` exp: frozen DINOv3 ViT-S/16 with a light head, same data and
  scoring. Weights are gated; if access hasn't come through, DINOv2 ViT-S/14
  (open) stands in and the report says so. This tests the design's hypothesis
  that foundation features cross the sim-to-real gap better. DINOv3 access never
  came, so DINOv2 ViT-S/14 ran (2026-11-25).

- [x] E2c `[CV]` exp: both floor models retrained on v10 (D12), with the E2a and
  E2b recipes unchanged, scored on v9 val, v10 val and nyuv2-val (changed
  2026-11-25 from "the better of the two": a run costs 10 to 25 minutes of free
  GPU). SegFormer on v10 asks whether furniture in the sim fixes its false floor
  on counters and beds (nyuv2-val precision 0.42); DINOv2 on v10 asks whether
  the winner of E2 gains too. Pick the floor model by nyuv2-val IoU within the
  latency budget, with precision as the tie-breaker (false floor is the unsafe
  error). Test: none new; the E2a and E2b tests cover the code.

- [x] E1a `[CV]` exp: YOLO26n (ultralytics 8.4.214, AGPL-3.0, ADR 0008)
  fine-tuned on v10 train plus COCO people train, at 320 px (the camera's
  width), scored by T1's mAP on v10 val and COCO people val, plus latency.
  Changed 2026-11-25: v10 rather than v9 (it is v9 plus furniture, so strictly
  more obstacles), and COCO's unlabeled doors and signs accepted for the first
  run (pseudo-label later only if door AP on real photos is low). ultralytics
  runs on Colab only: it pulls in pip OpenCV, which would clash with conda's in
  the local environments. Training exports ONNX, and the harness scores that on
  the M1 (needs onnxruntime in the `cv` env, asked at E1a). Test: the training
  module's dataset and resume logic (ultralytics itself is not run locally); the
  harness candidate turns ONNX output into `detection.Detection` boxes in image
  pixels.

- [x] E1b `[CV]` exp: RF-DETR Nano (rfdetr 1.12.1, Apache-2.0, Colab only like
  ultralytics), same data, same 320 px input and same scoring as E1a. Exported
  to ONNX and scored through the same `detect_onnx` runtime, with RF-DETR's own
  input (stretched, ImageNet-normalised) and output (normalised boxes, per-class
  sigmoid logits) read from rfdetr 1.12.1's export code. Test: the training
  module's dataset, resume and export flow (fake `rfdetr`); decoding maps boxes
  to photo pixels and keeps two classes for one query.

- [x] E3a `[CV]` exp: Depth Anything 3 Small zero-shot, next to V5's Depth
  Anything V2 Small, on NYUv2 test, nyuv2-val and v9 val, with the same
  per-image and global scale fits. Changed 2026-11-25 (option chosen: Colab-only
  accuracy): DA3's package (depth-anything-3 0.1.1) pins numpy\<2 and imports
  trimesh, moviepy and evo on load, so it can't share our environments.
  `minifsd.eval.precomputed` exports the exact images the harness would use,
  named by a hash of their pixels; `minifsd.train.da3_predict` runs DA3 on them
  in a throwaway Colab virtual environment; the harness candidate
  `depth-da3-small` looks the depth maps up, untimed (no M1 latency; the report
  says why). Test: the key follows the pixels; export is lossless and skips
  repeats; predictions come back as 1/depth by key; an untimed candidate logs
  NaN latency, which the report shows as "—" and keeps off the front.

- [x] E3b `[CV]` exp: a small distilled depth network. Changed 2026-11-26: the
  student is SegFormer-B0 with one output channel (relative disparity) at 160 x
  120, a quarter of E2a's pixels, aiming at the 50 ms budget; no new dependency
  (transformers has the MiT-b0 encoder; torchvision isn't installed). It learns
  from v10's exact depth (as 1 / depth) and from Depth Anything V2-Small's
  disparity (the E3a pick, as teacher) on the 495 NYUv2 train images left after
  removing nyuv2-val and nyuv2-fit; no human depth labels on real images. The
  teacher set is repeated to half of each epoch. Loss: MiDaS's scale-and-shift
  invariant loss (each map shifted by its median and divided by its mean
  absolute deviation, then mean absolute error), which keeps the sign; a
  least-squares align does not (see the log, 2026-11-26). Metric scale from the
  floor plane at run time is left as future work. Test: the loss is 0 for any
  positive scale and any shift of the target (property), an inverted map scores
  worse than a flat one (property), and it ignores invalid pixels; the teacher
  set never takes a nyuv2-val or nyuv2-fit image; training writes a checkpoint
  and resumes; the harness candidate returns (H, W) disparity.

- [x] T4 `[CV]` feat(eval): results table and accuracy against latency plot
  (Pareto front) from results.jsonl, one per experiment, for the report. Test: a
  fixture log gives the expected table rows and front.

- [x] T5 `[CV]` docs: pick the winner of each experiment by the design's rule
  (most accurate inside the latency budget) and record the numbers and reasons
  here. Real floor 15 confirms or overturns the floor pick once labeled. Changed
  2026-11-26: read strictly, the rule picks almost nothing. The 50 ms budget is
  for the whole stack, and only YOLO26n (21 ms) and the classical floor (3 ms)
  fit inside it. So the pick is the most accurate model for each task, kept only
  if E6 can bring the stack it makes inside the budget:

  - Floor: DINOv2-S v10 (nyuv2-val IoU 0.516, 80 ms).
  - Boxes: YOLO26n (v10 val mAP 0.933, 21 ms). RF-DETR Nano is better on real
    people (0.806 against 0.655 AP) but 246 ms on its own.
  - Depth: the E3b student (86 ms), if the retrain keeps its accuracy. V2-Small
    (841 ms) stays the teacher and the accuracy reference.
  - Not HydraNet-lite: 96 ms for all three heads, but its box and depth heads
    are too weak (E4).

  The picked stack is 187 ms, so E6 must make it about 3.7 times faster. INT8
  and ONNX Runtime alone usually give 2 to 3 times on a CPU, so E6 also needs
  one of: smaller inputs, depth at a lower rate than floor and boxes (the
  costmap tolerates older depth more than the floor mask does), or the floor and
  depth models sharing a backbone. If that still misses, the fallback is a lower
  perception rate, and the report says so. Ticked once the student retrain is
  scored.

## M4 Model perception in the loop, E4 and E5

The chosen model replaces the R10 stub. E5 (sim only vs sim plus DR vs sim plus
DR plus 50 real images) waits for the real photos. Moving person-sized obstacles
in the sim, so the navigation loop has to avoid people (decided 2026-11-25).
Steps written 2026-11-26 for E4; the rest when the photos are in.

- [x] H1 `[CV]` feat(perception): CenterNet-style box targets and decoding
  (`minifsd.perception.centernet`): per-class Gaussian heatmaps, box size and
  centre offset on a stride-7 grid; decoding by 3x3 max-pool peaks. Test: a box
  encoded and decoded comes back within a pixel (property); the heatmap peaks at
  1 on each box's centre cell; two classes on one spot both decode.
- [x] H2 `[CV]` feat(train): E4 losses: focal loss on heatmaps with a per-class
  mask (COCO images leave door and sign out, so their doors aren't learned as
  background), L1 on size and offset, cross-entropy on floor, scale-invariant
  log loss on depth (Eigen et al.). Test: each loss is 0 (or its floor) for a
  perfect prediction; the depth loss ignores a global scale (property); masked
  classes add nothing.
- [x] H3 `[CV]` feat(perception): `HydraNet` on frozen DINOv2-S: the E2b floor
  probe, a two-layer depth decoder and the CenterNet head, all on one forward
  pass; save and load like `DinoFloor`. Test: output shapes; backbone frozen; a
  reloaded model gives the same outputs.
- [x] H4 `[CV]` feat(train): `minifsd.train.hydra`, joint training on v10
  (floor, depth, boxes) plus COCO people (boxes only), with resume. Test: a CPU
  smoke run on generated frames writes a checkpoint and resumes; the loss falls;
  COCO samples add no floor or depth loss.
- [x] H5 `[CV]` feat(eval): harness candidates `hydra-floor`, `hydra-detect`,
  `hydra-depth`, plus `hydra-all` (all heads, one forward, timed) for E4's
  latency question. Test: each returns its task's output; the shared forward
  runs once per image.
- [x] E4 `[CV]` exp: train HydraNet-lite on Explorer; score each head on its
  task's sets; compare against the specialists (E1, E2, E3 winners) on accuracy
  and on summed against shared latency.

Steps written 2026-11-26 for perception in the loop (options chosen: ONNX
Runtime for every model, depth scale fitted per frame on the floor, boxes into
the costmap). The ROS env has no torch, and `pixi.toml` keeps it that way, so
the models run as ONNX there, the runtime E6 times anyway. The student gives
relative depth; a global fit from NYUv2 is wrong for the sim and leaves AbsRel
near 0.24 even on real rooms. The floor fixes both: the camera's height and
pitch (TF) give every floor pixel a known depth, so each frame fits its own
scale and shift on the pixels the floor model marks.

- [x] M4.1 `[CV]` feat(geometry): `minifsd.geometry.ground`, where a pixel's ray
  meets the floor (V4b): optical-axis depth and the point in base_link, from
  intrinsics and the camera's pose. Test: a level camera sees row v at H fy / (v
  \- cy); pixel to floor to pixel round-trips for any height and downward pitch
  (property); a pixel at or above the horizon meets no floor.
- [x] M4.2 `[CV]` feat(perception): metric depth from relative disparity, scale
  and shift fitted per frame on floor pixels against M4.1's floor depth, with a
  global sim fit as the fallback when too little floor is in view. Test: a
  synthetic room whose disparity is any positive scale and shift of the truth
  comes back within 1% (property); too few floor pixels uses the fallback.
- [x] M4.3 `[R]` build: `onnx` and `onnxscript` in `cv` (export only) and
  `onnxruntime` in the ROS env (the same 1.32 conda-forge build as `cv`). Test:
  both envs solve; `import onnxruntime` works in the ROS env.
- [x] M4.4 `[CV]` feat(perception): ONNX export of the DINOv2 floor model and
  the depth student, and ONNX Runtime wrappers with the same interface. Test:
  ONNX and torch outputs agree within tolerance on random images.
- [x] M4.5 `[CV]` feat(perception): `minifsd.perception.pipeline`, RGB to floor
  mask, boxes and metric depth, then obstacle points; person and obstacle boxes
  add a column of points where their bottom edge meets the floor. ROS-free.
  Test: with fake models, a box becomes points at its floor position; floor
  pixels never become obstacles.
- [x] M4.6 `[R]` feat(perception): `perception_node` takes `source:=model` or
  `truth`; in model mode it reads the RGB image, runs the pipeline, and also
  publishes the floor mask and boxes for RViz. Test: ROS smoke test, an image in
  gives a cloud out in both modes.
- [x] M4.7 `[R]` feat(world): moving person-sized obstacles in the sim. Test:
  they move, stay on the floor and never enter a wall.
- [x] M4.8 `[R]` exp: closed loop, the same missions with true depth and with
  model perception (decided 2026-11-26). 5 seeds x 4 rooms, both with
  `clutter:=6 people:=2`, 40 missions; one launch per seed and condition with
  the 4 missions in turn, so Nav2 starts 10 times, not 40. Per mission: the
  outcome (succeeded, failed, or timed out at 120 s), the time, and collisions,
  any contact between the robot and anything but the floor (walkers yield, so
  every contact is the robot's). Code: `Sim.robot_contacts()` and
  `/sim/contacts` from `sim_node`; `minifsd.eval.closed_loop` for the table
  (success rate, collision-free success rate, median time per condition);
  `tools/closed_loop.py` to run it all headless. Test: the robot pushed into a
  wall reports a contact and standing on the floor reports none; a fixture of
  mission records gives the expected table; a dry run of one seed and one room
  writes a record. Walkers are not rendered as people, so the person detector is
  not tested here; the real photos test it.

## M5 Edge and safety

Steps written 2026-11-26 at the end of M4. The picked stack takes about 262 ms
in ONNX Runtime (floor 225, boxes 21, depth 16) against a 50 ms budget, so E6 is
mostly about the DINOv2 floor model. M4.8 showed where camera-only depth fails:
up close, a large box came out 23 cm too far and the detector lost it. A safety
stop that trusts the same depth would be fooled the same way, so the monitor
reads the floor mask instead: the camera's pose fixes which pixels show the
floor in the robot's path, and if they aren't floor, something is there.

Cut or shrunk to protect the report and the photos (decided 2026-11-26): the
Docker budget profiles become thread caps (ADR 0009); the speed-vs-latency sweep
is a stretch, only if S3 is done by about Dec 3; sign reading (OCR) and fault
injection are cut, since goals come from the map and S1's staleness check covers
the main fault.

Revised 2026-11-29: negative obstacles (S4, S5) and fault injection (F1, F2) are
back in, and both are musts now. Each one builds on the safety monitor, so they
come after S3. The speed sweep stays cut. Everything else that was cut or asked
about is in [Later](#later), with its cost.

E6 also gets a sustained run. The comparison tables time each candidate on a
cool, idle M1 (`scripts/latency.sh`), so the order of runs can't decide the
ranking. The robot runs hot: the picked stack (floor, boxes, depth) runs for 10
minutes without a break on the sim camera, p50 is logged each minute, and the
report gives the settled value next to the cool one. The 50 ms budget is checked
against the settled value.

- [x] E6.1 `[CV]` feat(perception): INT8 versions of the floor, depth and box
  models with ONNX Runtime's `quantize_dynamic`, made offline in the `cv` env
  (no new dependency). Test: on a tiny exported model the INT8 file loads and
  its output stays close to FP32's; on the real models, INT8 floor masks agree
  with FP32 on at least 98% of nyuv2-val pixels.
- [x] E6.2 `[CV]` feat(eval): harness candidates for each variant, FP32 and INT8
  on the CPU and through CoreML (FP16 only means something there: ONNX Runtime's
  ARM CPU kernels don't speed it up), and thread caps of 1, 2 and 4. Test: each
  candidate loads and returns its task's output.
- [x] E6.3 `[CV]` exp: accuracy and latency of every variant in one cool
  `latency.sh` session; per model, keep the fastest variant that loses at most
  0.01 of its metric. Report the stack's latency at each thread cap.
- [ ] E6.5 `[CV]` feat(perception): the floor model at smaller inputs (decided
  2026-11-29, after E6.3 left it at 100 of the stack's 126 ms). The head reads
  each patch on its own, so it runs on any patch grid without retraining: export
  at 196 x 266, 168 x 224 and 126 x 168 (266, 192 and 108 patches against 391),
  as CoreML candidates `floor-dinov2-s-v10-coreml@196` and so on, timed and
  scored in one cool session. Keep the smallest within 0.01 IoU; if none is,
  retrain the head at the most promising size on Colab (backbone frozen, about
  an hour). Test: the export has the asked size and its mask comes back at the
  photo's size; a size that isn't a multiple of 14 is refused.
- [ ] E6.6 `[R]` feat(perception): the three models at the same time, so the
  stack takes about as long as its slowest model instead of the sum. Threads in
  `Pipeline`; depth on the CPU if two CoreML models slow each other down. Test:
  the same outputs as one after another; with fake models that sleep, the time
  is near the longest sleep, not the sum.
- [ ] E6.4 `[CV]` exp: the sustained run on the kept variants.
- [x] S1 `[R]` feat(safety): `minifsd.safety`, ROS-free, a floor memory (ADR
  0010; the camera can't see the floor nearer than 1.07 m, where the robot
  stops). A grid in the odometry frame, 5 cm cells out to 2.5 m around the
  robot, keeps each cell's last sighting (floor, not floor, or never seen; the
  newest wins); each frame marks the cells in view with `ground.floor_points`
  and the robot's pose. At start the cells within 1.2 m are floor (the camera's
  blind 1.07 m plus a margin), or the robot could never move. Forward motion is
  allowed only when every cell of the stopping path (v times the perception
  latency, plus v^2 / 2a with MPPI's 3 m/s^2, plus a 0.1 m margin, as wide as
  the robot) was last seen as floor; sightings don't expire (ADR 0010). A frame
  older than about 0.5 s also stops forward motion; turning in place is always
  allowed. Test: never allows forward motion onto a cell whose last sighting
  isn't floor; always allows it on remembered clear floor; the robot can leave
  its spawn; turning is always allowed; stale perception stops (all properties
  where they can be); a floor seen from 2 m back is remembered after driving 1 m
  towards it.
- [ ] S2 `[R]` feat(safety): `safety_monitor` node between Nav2 and the sim,
  with Nav2's cmd_vel remapped through it; logs and counts stops. Test: ROS
  smoke test, a blocked view stops a forward command and a clear one passes.
- [ ] S3 `[R]` exp: M4.8's model condition again with the monitor; success,
  collisions and stops against M4.8.
- [ ] S4 `[R]` feat(world): drops. Openings in the floor, like the stairwell
  between floors 15 and 14, placed by the generator and left off Nav2's map (as
  clutter is), so only the camera can find them. The floor plane becomes slabs
  around each opening. Test: an opening never covers the spawn, a doorway or the
  only way into a room (property); the robot driven over the edge drops below
  the floor and the sim reports it as a fall; S1 stops forward motion before the
  edge at any approach angle and speed it allows (property).
- [ ] S5 `[R]` exp: missions whose route passes a drop, with and without the
  monitor; falls, success and stops. On the real stair photos (protocol), the
  share of stair pixels the floor model calls floor, which is the real-world
  version of the same failure.
- [ ] F1 `[R]` feat(perception): fault injection. `minifsd.faults`, ROS-free:
  camera blackout, frames delayed by a set time, a wrong depth scale, and frames
  dropped at a set rate, each switched on at a set time in a mission.
  `perception_node` takes `fault:=` and its settings. Test: no fault changes
  nothing (property); each fault changes only what it names, and only after its
  start time.
- [ ] F2 `[R]` exp: each fault with and without the monitor, model perception, 3
  seeds x 4 rooms per cell to fit the machine time; success, collisions, falls
  and stops. The report's question: which faults does the monitor catch, and
  which get through.

## M6 Report and demo

IEEE report and code on Dec 8. Dec 15 demo script (ONNX Runtime CPU, weights
bundled, offline), rehearsal on held-out photos.

## Later

Asked about on 2026-11-29 and not in the plan before the report (Dec 8). Kept
here with the cost and the reasoning, so any of them can be picked up later.

| Item                               | Cost    | Decision and reasoning                                                                                                                                                                                                                                                            |
| ---------------------------------- | ------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Fleet of 3 to 5 robots             | 3+ days | Wanted, after the course. Three Nav2 stacks and MuJoCo won't fit in 8 GB, so it needs either a bigger machine or a ROS-free version: a 2D sim on the occupancy grid, tasks assigned by linear-programming assignment, and hallway deconfliction so robots don't block each other. |
| Sign reading (OCR)                 | 1 day   | Maybe, in the demo week (Dec 9 to 15). The design's demo promises to read clear room-number signs; it needs an off-the-shelf OCR dependency, asked for first.                                                                                                                     |
| Speed vs latency sweep             | 1 day   | Cut. Fault injection uses the same machine hours and says more about the monitor.                                                                                                                                                                                                 |
| C++ Nav2 plugin                    | 2+ days | No. C++ and ament_cmake on RoboStack for something the Python node already does.                                                                                                                                                                                                  |
| ROS launch tests in CI             | 1 day   | No. Every CI run would install the full ROS env, and launch tests are flaky. A local launch smoke test gives most of the value.                                                                                                                                                   |
| AWS Graviton timing and S3 storage | 1/2 day | No. It tests the same system in another environment; ADR 0009's thread caps carry the edge story. Real photos with people in them shouldn't go to the cloud anyway.                                                                                                               |
| LLM instruction parser             | 1/2 day | No. A demo feature for its own sake, and it would need the network in an offline demo.                                                                                                                                                                                            |
| Stereo depth in E3                 | 2 days  | Cut. Added on Nov 10, never planned; the report doesn't claim it.                                                                                                                                                                                                                 |
| Three cameras, 1 vs 3              | 2+ days | Cut. Same as stereo.                                                                                                                                                                                                                                                              |
| Rear sensor, recoveries per run    | 1/2 day | Cut. Nav2's default recoveries are used as they are.                                                                                                                                                                                                                              |
| Campus digital twin                | 2+ days | Stretch after M4, not started. The real photos are the link to the campus.                                                                                                                                                                                                        |

## Open follow-ups

Not decided yet. Each has the step where it must be settled.

- **Real photos depend on campus access** (M2). If campus slips past about Dec
  1, shoot the real set in another indoor building and lean on NYUv2 for the
  public benchmark. Say so in the report.

- **Depth Anything 3 Small gives relative depth only** (V5, M3). Metric scale
  must come from known camera height and the floor plane.

- **DINOv3 weights are gated** under Meta's DINOv3 License (M3). Request access
  early; note the license in the report.

- **EfficientViT is unmaintained** and has no usable B0 segmentation weights
  (M3). Use the timm ImageNet backbone or drop it for SegFormer-B0.

- **CoreML INT8 on an M1 saves size, not time** (M5). The Neural Engine is not
  reachable from Docker. First thing to cut from E6.

- **Explorer limits** (fallback only, ADR 0007): `gpu` partition 8 h max, 1 GPU
  per job; SSH keys required since Nov 6, 2026.

- **YOLO26 is AGPL-3.0** (M3). Decide whether that affects the repo license (ADR
  0006\) or how ultralytics is used.

- **Torch on the M1** (V5). Torch and transformers go in a separate pixi
  environment so the ROS env stays small. Confirm disk space first.

- **The campus floors are open plan, not corridors** (V7, M2). Floors 2, 14 and
  15 are open areas around a central core (8 elevators, 2 stairwells), with desk
  clusters and meeting rooms on the edge. R1 only makes corridors. Add a second
  layout type to the generator: open floor, central core, furniture clusters.
  Plans live in `private/floor-plans/` (never committed).

- **Glass walls** (V7, M3). Most rooms on the campus floors have glass walls and
  doors. Monocular depth tends to see through glass. Render some walls as glass
  in the generator, shoot glass on purpose for the real set, and report it as a
  known failure case.

- **Angled and curved walls** (digital twin, after R8). `Wall` is axis-aligned.
  A twin of a campus floor needs walls with an angle; R2 and R7 change by a few
  lines when that happens.

- **Floor-plan scale** (M2). Done 2026-11-24: an elevator door measured 1.07 m
  against the 1.1 m assumed (3% off), and the lobby between the elevator rows
  2.24 m. Both sit inside the generator's ranges (doors 0.9 to 1.2 m, hallways
  1.8 to 3.0 m). The pixel scale is kept with the plans in `private/`.

- **Render tests on a Linux runner** (M2). GitHub's macOS runners have no GPU,
  so CI deselects the `gl` tests. Add a `linux-64` platform and run them there
  with software rendering (EGL or OSMesa) before the data engine depends on
  rendering.

## Hours log

Add a row at the end of each session.

| Date       | CV hours | R hours | Infra hours | Steps done                    |
| ---------- | -------- | ------- | ----------- | ----------------------------- |
| 2026-11-17 | 0        | 0       | 2           | Study guide, repo conventions |

## Decisions and changes log

- **2026-11-17** pixi instead of conda for the environment (RoboStack is
  conda-only; pixi gives a lockfile and per-project env). Study guide built from
  outside sources, with project reference notes.
- **2026-11-21** Walking skeleton first, with a CV track and a robot track. All
  ROS-free logic in `src/minifsd` (ADR 0003). Google style toolchain (ADR 0005).
  Public repo under Apache-2.0 (ADR 0006). CV work uses NYUv2 and synthetic data
  until real photos are possible.
- **2026-11-22** Spike passed; ADR 0001 records pixi + RoboStack with measured
  numbers (6.4 GB env, 2 ms offscreen render). The `map_server` spike check
  moved from 0.4 to R8, where the real map is served anyway.
- **2026-11-22** CI tests in a ROS-free `core` env; branch protection dropped to
  save time. Real photos: one building, floors 2, 14 and 15, not the 2 to 3
  extra buildings in the proposal. Floors 14 and 15 share a layout, so
  validation is floor 15 and test is floors 14 and 2 (floor 2 is the unseen
  layout). Claims are limited to unseen floors of a known building; NYUv2 test
  covers unseen buildings. R1 renamed from "building" to "floor plan", since it
  makes one floor and "floor" alone already means the floor mask.
- **2026-11-22** V3 evaluates NYUv2 on the Eigen crop (rows 45 to 470, cols 41
  to 600); without it the seed lands on the white border and IoU is 0.01. Only
  about 40% of NYUv2 images have floor at the bottom centre, so the baseline
  reports IoU on all images and on that subset. Settings tuned on train
  (tolerance 2, Canny 80/200, train IoU 0.278).
- **2026-11-23** V3 result, NYUv2 test (654 images, run once): floor IoU 0.236
  overall, 0.440 on the 266 images with floor at the bottom centre; 1.5 ms p50
  on the M1. The worst images are all cases where the seed missed the floor.
- **2026-11-23** R3 render tests fail on CI (`CGLError: invalid pixel format`):
  the macOS runners are VMs with no GPU. Render tests carry a `gl` marker that
  CI deselects; they run locally before each commit. Linux render CI is a
  follow-up.
- **2026-11-23** R5: `colcon build --symlink-install` fails with setuptools 80+
  (`option --editable not recognized`). The build task drops the flag instead of
  pinning an old setuptools; a rebuild takes about 4 s and the ROS tasks rebuild
  first.
- **2026-11-23** R6 done, M1 robot track complete: `pixi run sim` shows the
  camera and depth in RViz, teleop drives the robot and walls stop it. The Week
  9 video is recorded (kept out of git). No teleop stutter with the 0.3 s
  watchdog, so the watchdog stays as it is.
- **2026-11-23** R8 uses a lean Nav2 launch of our own (map_server, planner,
  controller, behaviours, BT navigator, lifecycle manager) instead of
  nav2_bringup's: its collision monitor needs a `/scan` we don't have. Smac 2D
  and MPPI as planned; inflation radius 0.55 m so 0.9 m doors stay cheap. The
  map is written at launch from the sim's seed. Nav2 here drives on the known
  map and the true pose; no perception is in the loop until R10 and M4, and the
  report must say so.
- **2026-11-24** R9: instructions must hold exactly one room number; the rest of
  the text is ignored. `mission_node` takes `/mission` (String), sends
  `NavigateToPose` and reports on `/mission/status`. End-to-end run: "Go to room
  104" succeeded; "go to room 999" was rejected with the list of rooms.
- **2026-11-24** V5 result, NYUv2 test (654 images, run once, Eigen crop): Depth
  Anything V2 Small zero-shot, AbsRel 0.062 and delta1 0.955 with a per-image
  scale and shift fitted on that image's ground truth (the papers' protocol, an
  oracle); AbsRel 0.242 and delta1 0.564 with one scale and shift fitted on 100
  train images (what a robot could use). Latency 524 / 862 ms p50 / p95 on MPS
  at 518 x 686 under heavy swap; edge latency comes from ONNX Runtime in E6.
  Preprocessing is our own (OpenCV), shared with the ONNX path. Weights are
  fetched by hand into `data/models/` (the Hugging Face Xet download stalled)
  and checked by SHA-256.
- **2026-11-24** V7: floor masks come from MuJoCo's segmentation rendering, so
  labels are exact. The model gained a ceiling (without one the camera saw sky
  above the walls beyond about 4 m) and directional, shadowless lights (the old
  lights sat above the new ceiling and left the floor black). A ground-plane
  test checks the floor mask, the depth and the R4 intrinsics against each other
  within 2%. 100 frames take about 8 s and 5.7 MB, so 10k frames is about 15 min
  and 0.6 GB. Many uniform poses face a nearby wall; M2 should bias poses toward
  open views and add ambient light for the ceiling.
- **2026-11-24** R10: the projection half of V4 (`minifsd.geometry.camera`,
  back-project and project) was built here because R10 needs it; V4 keeps the
  calibration. `perception_node` takes intrinsics from CameraInfo and the camera
  pose from TF, so M4 can feed it model depth unchanged. Obstacle points are cut
  to 0.05 to 1.0 m above the floor and 5 m out. With perception on, Nav2's BT
  aborted a goal the robot was about to reach: its 20 ms wait for the controller
  was too short on the loaded 8 GB M1; raised to 200 ms, then two room goals in
  a row succeeded. Avoiding unmapped obstacles needs clutter in the world (next,
  with M2's distractors).
- **2026-11-24** Final environment: the generated floor plans stay the main
  environment for training and every navigation number. The campus twin (floors
  2, 14, 15) is a stretch goal after M4, one floor first; the real photos are
  the link to the campus either way.
- **2026-11-24** Clutter (`minifsd.world.clutter`): furniture-sized boxes that
  are solid in MuJoCo but left off Nav2's map, so only the camera can find them.
  Placement never overlaps walls, keeps 1 m around spawn and keeps every room
  goal reachable with 0.35 m clearance. The data engine uses it as distractors.
  The first dodge run stalled: the global costmap had the static map only, so
  the planner kept a path through a box that MPPI could not bend around. With
  the camera's obstacle layer in the global costmap too, "go to room 108" passed
  two hallway boxes and succeeded in 33 s; closest gap 0.06 m (the box is seen
  late). Limitation for the report: a level camera 0.5 m up can't see the floor
  nearer than about 1.07 m, so low boxes leave view up close.
- **2026-11-24** V6 harness. OpenCV on macOS uses GCD threading, which can only
  run on 1 thread or all of them, so under any thread cap OpenCV runs
  single-threaded (never over budget; the classical baseline goes from 1.5 to
  3.2 ms). The harness reproduces V3's train IoU (0.278). First budget number:
  Depth Anything V2 Small at 518 px on 2 CPU threads takes 992 / 1672 ms p50 /
  p95 and 1.1 GB, about 20 times the 50 ms budget, so E3 and E6 must cut input
  size, export to ONNX and quantise, or use a distilled head. On 50 sim val
  frames (fit on 100 sim train frames): AbsRel 0.050 with the per-image oracle,
  0.357 with one global fit.
- **2026-11-24** V9 input-size sweep, added to the plan after V6. The sim camera
  is 320 x 240, so the default 518 px input upsamples each frame 2.2 times. On
  50 sim val frames, 2 CPU threads, short side vs per-image AbsRel and p50: 518
  px 0.050, 938 ms; 364 px 0.061, 364 ms; 266 px 0.045, 186 ms; 238 px 0.048,
  149 ms; 210 px 0.063, 125 ms; 154 px 0.071, 78 ms. Near native size (238 px,
  17 x 23 patches against 37 x 49) is as accurate as 518 px and 6.3 times
  faster. Differences below about 0.01 are within noise for 50 frames. Even 154
  px misses the 50 ms budget, so size alone won't do it; ONNX, INT8 or a
  distilled head is still needed (E3, E6). The global-fit AbsRel stays near 0.35
  at every size, which is a scale problem, not a resolution one.
- **2026-11-24** V8 demo.
  `python -m minifsd.demo.run --input photos/ --output out/` writes one floor
  overlay per photo at the photo's own size. The models see a copy shrunk to 640
  px on the long side, because the classical baseline's blur, Canny and fill
  settings are in pixels and were tuned on 640 x 480 NYUv2; the mask is scaled
  back with nearest neighbour. 2 to 6 ms a frame after a first-call warm-up. On
  NYUv2 train and sim frames the overlays show the baseline's failures plainly:
  it fills a chair seat or tabletop when the seed lands on one, and in the sim
  it floods the walls, which are a flat grey close to the floor's.
- **2026-11-24** CI went red twice after V6. The cause was not Actions minutes
  (free for public repos, macOS included) but the harness latency test: it
  allowed 15 ms of jitter over a 20 ms sleep, and a shared CI Mac took 51 ms.
  The upper bound now only has to tell one image from the whole run.
- **2026-11-24** D1 camera poses.
  `Sim.set_camera(CameraPose(height, pitch, roll))` edits the compiled model's
  camera in place. MuJoCo's camera frame is the optical frame with y and z
  flipped, so pitch keeps its sign about x and roll flips about z; a test built
  from independent camera math checks that floor pixels land on z = 0 within 3
  cm for five poses. A camera tilted down at robot height saw the robot's own
  top, so the robot body moved to geom group 3, which cameras don't render;
  collisions are unchanged.
- **2026-11-24** D2 field of view, per frame instead of per plan as first
  written: MuJoCo's `cam_fovy` changes at runtime like the camera pose, so each
  plan gets 20 lenses at no cost. `CameraPose` became `CameraSetup`, since it
  now holds a lens property too. `Sim.intrinsics()` reports what the camera
  renders with, and meta.jsonl records each frame's own intrinsics. Check that
  the test bites: rendering at 75 degrees and back-projecting with 50-degree
  intrinsics bends the floor by 0.29 m against the 3 cm bound.
- **2026-11-25** D3 looks per plan: four floor kinds (checker, tiles, carpet,
  plain) from MuJoCo's built-in textures, plus wall and ceiling colours. 80% of
  plans get muted colours (HSV saturation at most 0.3), 20% any colour. The
  floor pattern is now sized in metres (`texuniform`, 0.3 to 2 m per repeat);
  before, it was 8 repeats across the whole floor, so tiles grew with the
  building. The default look keeps the old colours at 1.7 m. Floor masks are
  pixel-identical under every kind, since labels come from geom ids. The side
  walls render almost black; that is lighting, left for D4.
- **2026-11-25** D3b glass room fronts, added after D3 because the campus
  building has glass offices and the photo protocol lists glass as a known
  failure case. Half the plans get glass on 30 to 100% of their hallway-facing
  segments (`GLASS_RGBA`, alpha 0.25). Decision: glass is labelled as a wall,
  not as what lies behind it, since the robot can't drive through. MuJoCo gives
  this for free: a transparent geom still writes the depth buffer and the
  segmentation, so the labels match a solid wall and only the RGB changes.
- **2026-11-25** D4 lighting per plan, as fields on `Appearance` rather than a
  separate class, since lighting is part of how a plan looks and that avoids
  threading a second object through `Sim` and the data engine. Ambient 0.05 to
  0.35 (on one light only; MuJoCo adds up every light's ambient), top light 0.3
  to 0.8, angled light 0.1 to 0.5 from any compass direction at 20 to 70 degrees
  down. The ambient floor above zero fixes the near-black side walls and
  ceilings seen since D3. The default keeps the old lights. Test: 30 sampled
  plans, none with mean grey outside 30 to 225, more than 20% of pixels below
  10, or more than 5% clipped white. That test passed on the old fixed lights
  too, so it guards the new sampling rather than proving it.
- **2026-11-25** D5 camera effects, in `minifsd.data.camera_effects`, applied in
  a camera's order: defocus (half the frames, sigma 0.3 to 1.5 px) and motion
  smear (30%, 1.5 to 6 px), then exposure gain 0.6 to 1.5 and sensor noise up to
  sigma 8, then gamma 0.8 to 1.25, then JPEG at quality 40 to 95 (70%). Every
  value is drawn whether its effect is on or not, so switching one off never
  shifts the others. Effects are per frame, from `rng([seed, 6])`; meta.jsonl
  records them. Labels never pass through the module. The default `Effects()`
  returns the image unchanged.
- **2026-11-25** D6 generated v8: train 450 plans (9,000 frames), val and test
  25 plans each (500 frames), no plan seed in two splits. 10.5 minutes on the M1
  (562 s for train), 1.34 GB. Before the run, trial batches showed 7 to 10% of
  frames with under 2% floor: a camera facing a wall, mostly a tall one held
  level, whose view meets the floor only 2 to 3 m out. A fixed 1 m of free space
  ahead fixed only some of them, so `sample_poses` now takes the cameras and
  needs free space out to where each camera first sees floor, plus 1 m. After
  that: 0 frames under 2% floor in all 10k, 6 under 5%, median floor share 0.35
  (was 0.25). Harness sanity run, classical floor baseline on val: IoU 0.465 on
  v8 against 0.231 on v7-clutter. v8 is not harder for it: floors now differ in
  colour from walls and fill more of the frame, so its region growing floods
  walls less. The two numbers are not comparable; v8 is a new benchmark.
- **2026-11-25** D7 sign text. `minifsd.world.signs` draws each plate with
  OpenCV (150 x 100 texels, 2 mm each) and `Sim` copies the drawings into the
  compiled model before the first render. One style per building, as in real
  ones: plate colour (muted or wild, like the walls), near-neutral text, half
  dark on light and half light on dark, one of 6 Hershey fonts, and a word above
  the number in 40% of plans. Plates are redrawn until the text's brightness
  differs from the plate's by at least 0.4, since HSV value is not brightness as
  seen (a saturated blue at value 0.8 is dark). Surprise: MuJoCo maps a texture
  onto a box face in one fixed direction, so signs on the right-hand wall read
  mirrored; those geoms are turned half round. The test bites: without the turn,
  a right-hand sign correlates 0.74 with its drawing and 0.91 with the mirror
  image. `Sim.render_segmentation` (geom id per pixel) was added for that test;
  D8's boxes will use it. The default look keeps the blue plate and adds white
  numbers, so the ROS sim's signs are now readable too.
- **2026-11-25** People stay in (option 3, not dropped): the robot will meet
  people in the real world. COCO supplies what people look like (D10), since
  synthetic humans look worse than real photos to a detector. Moving
  person-sized obstacles go into the sim at M4, so Nav2 has to avoid them. The
  photo protocol now asks for about 8 photos per floor with people seen from
  behind, side-on or far off, faces blurred or the photo deleted; the per-floor
  target rose from 40 to 50.
- **2026-11-25** D8 boxes. `minifsd.data.boxes` turns a geom-id image into modal
  boxes (visible extent, at least 40 pixels) and writes COCO with categories
  obstacle, door, room_sign, person in that order. Doors got frames (jambs and
  head, 2.1 m, colour per building), the wall closed above them, and a panel
  across each opening in geom group 4, which the camera never draws. Glass moved
  to geom group 1. Each frame has two label renders: groups 0 and 2 for
  obstacles and signs (glass hidden, so a box behind glass is labelled), and the
  same plus group 4 for doors (panels on, so the opening counts as door). Two
  renders, because the panels would hide anything seen through an open doorway.
  Checked that the tests bite: with glass shown in the object pass, the box
  behind glass loses its label; without group 4, the panel test fails. Cost: 20
  plans take 59 s against 32 s before, so v9 should take about 25 minutes. A
  400-frame trial: 557 door, 245 obstacle and 197 sign boxes; 28% of frames have
  none.
- **2026-11-25** D9 generated v9 (signs, door frames, boxes, COCO files): same
  splits and seeds as v8, no plan seed in two splits. 24.5 minutes (1318 s for
  train, 77 and 78 s for val and test), 1.44 GB. Floor still in view everywhere:
  0 frames under 2% floor, 6 under 5%, median share 0.35. Boxes (door / obstacle
  / room_sign): train 11234 / 6064 / 4700, val 698 / 299 / 264, test 524 / 368 /
  233; frames with no box: 25% of train, 26% of val, 27% of test. Harness sanity
  run, classical floor baseline on val: IoU 0.466 (v8: 0.465), so the door
  frames and signs did not change the floor task.
- **2026-11-25** D10 COCO people, option (a): train 5,000 images (19,569 people,
  6,504 obstacles, 791 MB), val 500 (2,096 people, 937 obstacles, 79 MB), seed
  0, from the full instances files. Every image checked: it decodes at the size
  its annotation gives. Surprise: COCO's server reset the connection after 4,063
  train images; the half-file guard held (nothing partial on disk), and
  `download` now retries each image up to 4 times with backoff, then resumed the
  rest. The server answers over HTTP only.
- **2026-11-25** T1 detection mAP in `minifsd.eval.detection`, VOC all-point AP
  at IoU 0.5, crowd regions ignored by COCO's rule (a detection mostly inside
  one is neither hit nor false alarm). The harness has a `detect` task and
  `coco:<folder>` datasets (v9 splits, COCO people). Process note:
  `pixi run lint` is `pre-commit run --all-files`, which skips untracked files,
  so a new file's lint errors showed up only at commit (D301 twice). Hooks now
  run on new files by name before a commit is handed over.
- **2026-11-25** Training moves from Explorer to Colab's free tier (ADR 0007):
  no time to set up the cluster before the report. Data on Google Drive as zips,
  code in `src/minifsd/train`, thin notebook, checkpoints to Drive every epoch.
- **2026-11-25** T3 adapters in `minifsd.train.adapters`: YOLO folders (images
  symlinked, one txt per image, crowd regions dropped), RF-DETR's COCO folders
  (ids renumbered, crowd regions kept), floor (rgb, mask) pairs. Building the
  YOLO set from v9 and COCO people takes about 6 s (14,000 train, 1,000 val).
  `data.yaml` is written as JSON, which YAML reads, so no YAML dependency. The
  question of unlabeled doors and signs on COCO images moved to E1a: it changes
  how the detector trains, not the adapters.
- **2026-11-25** T2 done with E2a's code: `minifsd.train.segformer` trains a
  tiny random SegFormer on 20 generated frames on CPU in the tests, writes
  `last.pt`, `best/` and `log.jsonl`, and a second call resumes after the last
  epoch instead of starting over. The notebook runs from VS Code through the
  Colab extension; `drive.mount` works there. The install cell uses
  `--force-reinstall --no-deps`, so a new commit replaces the old install and
  Colab's numpy is left alone.
- **2026-11-25** `nyuv2-val` in the harness: 200 NYUv2 train images (seed 1),
  never in V5's `nyuv2-fit` sample, for picking floor and depth models; NYUv2
  test stays clean. E3b must leave them out of its training data. Classical
  floor baseline on it: IoU 0.333 (0.512 on images with floor in the bottom
  strip), 3.3 ms p50 on the M1 with 2 threads.
- **2026-11-25** E2a trained on Colab (T4): 20 epochs of v9 train, about 75 s
  each. Val floor IoU 0.977 after epoch 0, best 0.9928 at epoch 17, flat after,
  so no overfitting on sim. Sim val is the same renderer, so this says little
  about real photos; nyuv2-val and real floor 15 decide. Harness scores to
  follow on the M1.
- **2026-11-25** E2b code: the E2a loop moved into `minifsd.train.floor`, and
  each model gives a recipe (build, trained weights, preprocessing, save).
  SegFormer's loss is now computed by the loop, with the same maths as
  transformers' (bilinear upsampling, then cross-entropy). DINOv2 ViT-S/14
  stands in for the gated DINOv3: frozen, with the DINOv2 paper's linear probe
  on its last 4 blocks (6,146 trained weights), at 238 x 322 (17 x 23 patches).
  Rough M1 timing with 2 threads, untrained weights, plain PyTorch: DINOv2 72
  ms, SegFormer-B0 103 ms; the harness measures them properly.
- **2026-11-25** E2a harness scores on the M1 (2 threads): v9 val IoU 0.993;
  nyuv2-val IoU 0.367 (classical 0.333), precision 0.42, recall 0.74, so it
  marks about twice the real floor. Overlays show the extra floor on counters,
  desks, a bed, a sofa and a toilet. Latency p50 134 ms, p95 401 ms, against a
  50 ms budget for the whole stack (E6 must close it). Led to D11, D12 and E2c.
- **2026-11-25** D11 furniture: clutter kinds box, table and desk (`--furniture`
  in datagen), three surfaces per plan from the floor's families, and in a
  quarter of plans one surface is the floor's exact look. The surfaces are drawn
  from a generator spawned off the look's, which leaves the look's own stream
  alone, so every look sampled before D11 is unchanged (a first try that drew
  from the same stream shifted every look after the first). That first try
  turned up one look of 30 whose pale walls clip 5.8% of pixels to white, over
  the D4 test's 5%: D4's lighting can clip slightly on rare draws. Left as is
  and noted here.
- **2026-11-25** E2b trained on Colab (T4): 10 epochs, about 60 s each, best v9
  val IoU 0.956 at epoch 7. Harness on the M1 (2 threads): nyuv2-val IoU 0.467
  against SegFormer's 0.367, precision 0.72 (SegFormer 0.42), recall 0.57
  (0.74); it marks 9% of each image as floor against the true 11%, where
  SegFormer marked 21%. Latency p50 91 ms on nyuv2-val, 76 ms on v9 val. So
  frozen DINOv2 features carry to real rooms better, as the design guessed, and
  err toward missing floor rather than inventing it, which is the safer mistake
  for a robot. Bug found on the way: `head.pt` saved on Colab's GPU held CUDA
  tensors and would not load on the Mac; `DinoFloor` now saves CPU copies and
  loads with `map_location="cpu"`. No failing test came first, as a Mac can't
  produce a CUDA tensor; the real Colab checkpoint is the check.
- **2026-11-25** T4, first half: `minifsd.eval.report` reads the harness log,
  keeps the latest run per candidate and dataset at one thread budget, and
  prints a Markdown table with the Pareto front marked (accuracy on the first
  dataset against p50 latency on a named one, since image size changes latency).
  E2 so far: DINOv2 and classical are on the front; SegFormer is off it, beaten
  by DINOv2 on both nyuv2-val IoU and speed. The plot is the second half; it
  needs matplotlib declared in `pixi.toml` (today it is only there as something
  else's dependency).
- **2026-11-25** D12 generated v10 with `--furniture --clutter 10`, the same
  plans and seeds as v9 (train 450 plans / 9,000 frames, val and test 25 / 500
  each; seed ranges disjoint). Boxes, train: door 11,769, obstacle 9,952 (v9:
  6,064), room_sign 4,806; frames with no box about 20% (v9: 25%). Harness
  sanity: classical floor IoU on v10 val 0.473 (v9 val 0.466). Packed: 30,006
  files, 1,391 MB.
- **2026-11-25** T4 done: `--plot` draws accuracy against p50 latency (log
  scale), front as steps (no model lies between two front points), budget as a
  dashed line, every point named, front filled and the rest hollow so it reads
  in greyscale print. matplotlib-base 3.11 declared in `pixi.toml` (asked and
  agreed): it was already installed, but only as another package's dependency.
- **2026-11-25** E1a code: `minifsd.train.yolo` builds the YOLO folder on the
  session disk with the T3 adapters, trains from `yolo26n.pt` at 320 px into a
  Drive run folder, resumes from `last.pt` when there is one, and exports
  `best.onnx`. ADR 0008 settles the AGPL question left open in ADR 0006:
  ultralytics 8.4.214 on Colab only, ONNX on the M1, repo stays Apache-2.0.
  Tests use a fake `ultralytics` module, so they check our flow, not its
  training.
- **2026-11-25** Surprise: in the default (ROS) env, `test_pack.py` and
  `test_adapters.py` had not run since E2a. ROS's `launch_testing` pytest plugin
  imports every test file in a folder and catches `Exception`, but pytest's skip
  is a `BaseException`, so the module-level `pytest.importorskip("torch")` in
  `test_segformer.py` skipped the whole `tests/train` folder. Both torch test
  files now use a `skipif` mark and import torch only when it is there. The core
  suite went from 359 to 382 tests; nothing that came back fails. Rule from
  here: no module-level `importorskip`.
- **2026-11-25** onnxruntime 1.32 added to the `cv` env (asked and agreed): it
  runs exported detectors on the M1, so both E1 detectors are timed in the same
  runtime, and E6 and the demo need it anyway. No second OpenCV came with it.
  `minifsd.perception.detect_onnx` letterboxes a photo into the export's square
  and maps end-to-end rows (x1, y1, x2, y2, score, class) back to photo pixels;
  the harness candidate is `detect-yolo26n`. The (1, N, 6) output shape is
  YOLO26's documented end-to-end export; the first real export confirms it.
- **2026-11-25** E2c, DINOv2 half: retrained on v10, nyuv2-val IoU 0.516 (v9
  model 0.467), precision 0.747 (0.715), recall 0.625 (0.573); v9 val and v10
  val unchanged (0.956, 0.952). Furniture in the sim helped on real rooms in
  both directions. Harness candidates now load from `data/models/<name>`, so v9
  and v10 runs sit side by side. Latency for this same architecture read 76 to
  91 ms earlier in the day and 111 to 133 ms now: the fanless M1 Air slows as it
  heats, so the report's latencies are to be measured in one session, cool, with
  nothing else running.
- **2026-11-25** E1b code: `minifsd.train.rf_detr` (fake `rfdetr` in tests) and
  RF-DETR decoding in `detect_onnx`; harness candidate `detect-rfdetr-nano`. The
  input and output layout and the class numbering come from reading rfdetr
  1.12.1's source (downloaded, not installed); the first real export confirms
  them.
- **2026-11-25** E2c done. nyuv2-val IoU / precision / recall: SegFormer v9
  0.367 / 0.42 / 0.74, SegFormer v10 0.482 / 0.55 / 0.81; DINOv2 v9 0.467 / 0.72
  / 0.57, DINOv2 v10 0.516 / 0.75 / 0.63. Sim scores barely move (v10 val:
  SegFormer 0.991, DINOv2 0.952). Furniture in the sim (D11) lifted both models
  on real rooms, SegFormer the most (+0.115 IoU, +0.13 precision), but DINOv2 on
  v10 is still the most accurate and the most precise: SegFormer still marks 18%
  of each image as floor against the true 11%. Front: classical, DINOv2 v9 and
  DINOv2 v10 (latencies from different hours of the day; to be remeasured in one
  cool session, see above). Floor pick for T5: DINOv2 v10, pending real floor 15
  and the latency work in E6.
- **2026-11-26** Colab's free quota ran out 14 epochs into E1a. Explorer smoke
  test passed (V100 32 GB, driver CUDA 12.3), so training moves there (ADR 0007
  amended): `scripts/explorer/setup.sh` makes two uv virtual envs in scratch
  (training: CUDA 12.6 torch, which still has V100 kernels, plus our package,
  ultralytics, rfdetr; DA3 on its own with numpy\<2 and xformers left out) and
  `train.sbatch` runs any `minifsd.train` module as a Slurm job. The YOLO run
  restarts rather than resumes: Ultralytics keeps Colab's absolute paths in
  `last.pt`. Bug found writing the job command: `yolo.train` resumed without
  rebuilding the dataset on the session disk, so any resume in a new session
  would have failed; the resume test now checks for the dataset, and `train`
  rebuilds it first. YOLO also takes `--workers` (8 on Explorer).
- **2026-11-26** Floor latencies remeasured in one cool session, nyuv2-val, M1,
  2 threads (p50 / p95 ms): classical 3.3 / 4.3; DINOv2-S v9 81.8 / 86.0, v10
  81.9 / 86.8; SegFormer-B0 v9 134.9 / 156.8, v10 129.7 / 149.5. The two DINOv2
  runs now agree to 0.1 ms and p95 sits within 6% of p50, so the earlier spread
  was heat. These are the report's E2 latencies. Both models are over the 50 ms
  budget, DINOv2 by 1.6x; E6 (ONNX, INT8, smaller input) must close it.
- **2026-11-26** Report: E2 section drafted with its table, the Pareto plot and
  an overlay figure, all generated (`minifsd.eval.report --latex --plot`,
  `tools/report_e2_overlays.py`). Floor runs now log precision and recall. A
  rerun for those gave noisy latencies again (DINOv2 v9 109 ms against v10 89
  ms, same architecture; an upload was running), so the report takes latency
  only from `runs/harness/latency.jsonl`, the clean cool-session runs
  (`--latency-log`); accuracy still comes from the latest run.
- **2026-11-26** Explorer runs. E1a YOLO26n: 40 epochs in 526 s on a V100 (13 s
  an epoch, images cached in RAM, 8 loaders). The export kept YOLO's raw head,
  (1, 8, 2100), not the end-to-end (1, 300, 6) the decoder assumed; the
  real-model test caught it, and `detect_onnx` now reads either layout by shape,
  with class-aware NMS at IoU 0.7 as in Ultralytics' validation. mAP@0.5 on v10
  val 0.933 (door 0.957, obstacle 0.897, sign 0.945); on COCO people val 0.406
  (person 0.655, obstacle 0.158: COCO's furniture looks little like v10's).
  Latency about 26 to 29 ms p50 on the M1 (not yet a clean session), inside the
  50 ms budget. E3a DA3-Small: 1,454 depth maps in 2.5 min on a V100. NYUv2 test
  AbsRel 0.078 / delta1 0.933 per-image fit, 0.262 / 0.527 global fit, against
  V5's V2-Small 0.062 / 0.955 and 0.242 / 0.564: the newer model is slightly
  worse zero-shot here. nyuv2-val 0.078 / 0.930 and 0.258 / 0.505; v9 val 0.136
  / 0.811 and 0.419 / 0.475.
- **2026-11-26** E3a done. AbsRel / delta1, per-image fit then global fit.
  nyuv2-val: V2-Small 0.062 / 0.957 and 0.234 / 0.573; DA3-Small 0.078 / 0.930
  and 0.258 / 0.505. v9 val: V2 0.105 / 0.877 and 0.452 / 0.441; DA3 0.136 /
  0.811 and 0.419 / 0.475. Picked on nyuv2-val, V2-Small stays the depth model
  (and E3b's teacher). DA3 is better only on sim with the global fit. E1b
  RF-DETR Nano finished on Explorer (20 epochs, 34 min); to be scored. H4: the
  E4 training loop (`minifsd.train.hydra`); floor.py's device and checkpoint
  helpers made public for it.
- **2026-11-26** H5: HydraNet harness candidates `hydra-floor`, `-depth`,
  `-detect` (each runs only its own head, so its latency is its own) and
  `hydra-all` (every head, one forward: E4's shared cost). Surprise: rfdetr
  1.12.1 names its export `rfdetr-nano.onnx`, not `inference_model.onnx` as its
  naming code's default suggested, so a resubmitted E1b would have retrained;
  `rf_detr.train` now takes the name `export()` returns and treats any `.onnx`
  in the run folder as done.
- **2026-11-26** E4 trained on Explorer: 12 epochs, 32 s each on a V100 (the
  frozen backbone keeps it cheap). HydraNet-lite heads against the specialists.
  Floor, nyuv2-val IoU 0.499 (precision 0.63, recall 0.70) against DINOv2 v10's
  0.516; v10 val 0.953 against 0.952. Boxes, mAP@0.5 on v10 val 0.646 against
  YOLO26n 0.933 and RF-DETR 0.962; COCO people val 0.288 (person 0.452) against
  0.406 and 0.621. Depth, nyuv2-val AbsRel 0.180 / delta1 0.706 per-image fit
  and 0.299 / 0.457 global, against V2-Small's 0.062 / 0.957 and 0.234 / 0.573.
  So one frozen backbone serves floor at almost no cost, but a light head on
  frozen 14 px patch features is far behind dedicated detectors and depth
  models. Latency (hydra-all against the sum of specialists) waits for the clean
  session. RF-DETR Nano scored: v10 val mAP 0.962, COCO people val 0.621 (person
  0.806, obstacle 0.437), about 245 ms p50, 9 times YOLO's.
- **2026-11-26** E3b trained on Explorer (teacher export 1.5 min, 15 epochs in
  12 min on a V100). Surprise: the student's global fit had a negative scale
  (-0.13; every other model's is positive), and the per-image fit inverted it on
  118 of 120 nyuv2-val images and all 120 of v10 val. The least-squares align in
  the loss picks any sign, so the student learned "larger is farther" by chance
  and nothing pushed back. Its scores (nyuv2-val 0.135 / 0.815 per-image, 0.247
  / 0.549 global) hide this because the harness fit can flip the sign too, but
  the costmap reads larger as closer. The loss is now MiDaS's median and
  mean-absolute-deviation normalisation, which keeps the sign, and E3b is
  retrained. `scripts/latency.sh` added: one cool session timing all 13 report
  candidates into runs/harness/latency.jsonl.
- **2026-11-26** Photo protocol: a per-block shot list and the P2 calibration
  photos (9 x 6 board, shot at home) added. People photos raised from 8 to 12
  per floor, taken from the spares: E1 reports person recall on the real test
  floors, and 16 photos would give only about 30 boxes.
- **2026-11-26** Clean latency session (`scripts/latency.sh`, 13 candidates, M1,
  2 threads, load under 2.5 and a 60 s rest before each). Its first quiet check
  (load under 1.5) never passed with VS Code open; at about 2 the floor models
  matched their earlier clean numbers to 3 ms. p50: classical 3.3, SegFormer-B0
  127, DINOv2-S 80, YOLO26n 21 (not 27), RF-DETR Nano 246, Depth Anything
  V2-Small 841, the E3b student 86, HydraNet-lite floor 80, depth 93, boxes 89,
  all three heads 96. E4's latency answer: one shared pass costs 96 ms against
  942 ms for the three specialists (187 ms with the student for depth), so
  sharing halves the cost even against the cheapest set, but its box and depth
  heads are too weak to replace them. The student at 160 x 120 costs two thirds
  of SegFormer-B0 at 320 x 240 with a quarter of the pixels, so fixed overhead
  dominates at that size; a question for E6. E1a, E1b and E4 done; the report
  has E1 and E4 with these numbers. V4 done: `find_corners` and `calibrate`,
  tested on generated boards.
- **2026-11-26** E3b retrained with MiDaS's normalisation (15 epochs, 13 min on
  a T4; run e3b-student-v2). The sign holds: the per-image fit inverts 1 of 120
  nyuv2-val images and none of v10 val, and the global scale is positive
  (0.068). nyuv2-val: AbsRel 0.137 / delta1 0.811 per image, 0.242 / 0.561
  global, against the teacher's 0.062 / 0.957 and 0.234 / 0.573; v9 val per
  image 0.064 / 0.942 against the teacher's 0.105 / 0.877; 86 ms against 841.
  The first, inverted student is kept as data/models/depth-student-v1. E3b and
  T5 done: the student is the depth pick. The report's E3 section has these
  numbers.
- **2026-11-26** M4.4: the DINOv2 floor model and the depth student export to
  ONNX (torch 2.14's dynamo exporter, fixed input size) and run in ONNX Runtime
  without torch. On 20 nyuv2-val images the ONNX floor masks match torch's on
  every pixel and the disparity differs by at most 2e-6 of its range. Surprise,
  rough timings (not a clean session, 2 threads): the student drops from 82 ms
  in torch to 16 ms in ONNX Runtime, so torch's per-call overhead was most of
  it, but the floor model rises from 72 ms to 225 ms. A ViT is mostly large
  matrix products, and the cv env's torch uses Apple Accelerate (the M1's AMX
  unit) while ONNX Runtime's CPU kernels don't. The CoreML provider gets it to
  126 ms, with logits up to 0.05 off (likely FP16). The loop runs on ONNX anyway
  (A1); bringing the floor model down is E6's first job, with INT8, ONNX
  Runtime's transformer fusions and CoreML as the candidates. The picked stack
  is about 262 ms in ONNX Runtime for now.
- **2026-11-26** M4.6: `perception_node` runs `source:=truth` (R10) or
  `source:=model`: RGB through the ONNX models and the M4.5 pipeline, newest
  frame only (queue depth 1). It also publishes `perception/overlay` (floor
  tinted, boxes drawn; `minifsd.demo.overlay.draw_boxes`, new) and logs how
  often the floor set the depth scale. `pixi run nav` takes `perception:=model`
  (default `truth`, so R8 is unchanged), and RViz has a Perception panel. The
  fallback scale is the student's global fit on 300 v10 train frames, 1 / depth
  = 0.172 d + 0.543 (AbsRel 0.29 on v10 val used alone).
- **2026-11-26** M4.7: walkers (`minifsd.world.people`), mocap capsules 0.5 m
  wide and 1.7 m tall pacing a stretch of hallway at 0.5 to 1.2 m/s, one per
  side of the centre line, clear of walls, boxes and the spawn. They yield: one
  stands still while its next step would bring it within 0.55 m of the robot, so
  a walker never walks into the robot, and any contact in M4.8 is the robot's
  doing. `pixi run nav people:=2`. Boxes can crowd a lane out, so `people:=2`
  may give one. Surprise: `pixi run nav perception:=model` never passed the
  argument on. pixi appends it after the `bash -c` script, where bash takes it
  as the script's name ($0), so M4.6's model mode never ran from the task and
  RViz's Perception panel stayed empty. The tasks now end in `"$@"' nav`, and
  `pixi run nav --show-args` proves the arguments get through.
- **2026-11-26** M4.8, first full run thrown out (records kept as
  runs/closed_loop/results-run1-invalid.jsonl). Two surprises. (1) Seed 0's
  launches in both conditions logged about 22,000 failed DDS writes to
  172.20.10.8, a phone-hotspot address:
  `ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST` limits discovery, but Cyclone still
  sent from the Wi-Fi interface, so when the hotspot dropped the nodes stopped
  hearing each other. `ros2_ws/cyclonedds.xml` now pins Cyclone to lo0 (unicast
  discovery on 127.0.0.1, up to 64 participants), and Cyclone's own start-up
  trace shows "selected interfaces: lo0, ownip 127.0.0.1" with the hotspot up.
  (2) After a timeout the next mission's goal replaces the old one, Nav2 aborts
  the old goal, and the runner took that "failed: room 106" as the new mission's
  end, so each following mission "failed in 0 s". `closed_loop.outcome_of` now
  counts only status lines naming the current room. The whole experiment was
  rerun on the fixed setup.
- **2026-11-26** M4.8 rerun, clean (no DDS errors or tracebacks in any of the 10
  launches; model mode set its depth scale from the floor in 99 to 100% of
  frames). Truth: 20 of 20 rooms reached, all without a collision, median 16 s.
  Model: 17 of 20 reached (85%; about 64 to 95% at 95% confidence with 20
  missions), 14 of 20 without a collision (70%), median 13 s over its successes,
  2.0 collisions per mission. The 40 bumps came from 5 missions, 27 of them on
  seed 4, so a world-specific miss (a box the depth places wrong, or misses) is
  more likely than a general weakness. Next: name what was hit.
- **2026-11-26** M4.8 follow-up, what seed 4 hit. `Sim.robot_touching()` names
  each contact and `sim_node` logs every new bump. A rerun of model seed 4: 22
  bumps into clutter_3, a 1.1 x 1.0 m box near the middle of the hallway, and 20
  into person_0, the one walker, whose lane runs through the 1.15 m gap beside
  it. Rendered from 3 m and 2 m, the model pipeline puts the box's nearest face
  within 5 cm of the truth and YOLO boxes it; from 1.2 m the face comes out 23
  cm too far (0.76 against 0.53 m) and the box overflows the frame, so YOLO
  loses it. The box hides most of the floor, so the scale fit rests on fewer,
  farther floor pixels, and the 160 x 120 depth blurs the near face. The costmap
  clears the correct marks along the new, too-long rays, so the box seems to
  recede as the robot nears. Remedy for M5: a close-range safety stop that
  doesn't trust the costmap.
- **2026-11-26** E6.1: `onnx_export.quantize` (ONNX Runtime's pre-processing,
  then `quantize_dynamic`, INT8 weights) and `onnx_export int8 IN OUT`. On a
  tiny test model the INT8 file came out larger (its scales outweigh its few
  weights), so the test checks the graph for integer products instead of the
  size. Real models (rough timings, not a clean session): DINOv2 floor 218 to
  110 ms and 89 to 23 MB, masks agreeing with FP32 on 98.4% of nyuv2-val pixels
  (worst photo 94.5%); depth student 16 to 15 ms, correlation 0.9986; YOLO26n 21
  to 18 ms. Dynamic INT8 speeds up matrix products, which a ViT is mostly made
  of, and does little for small convolutional nets. The stack falls from about
  255 to about 143 ms, still near three times the budget; torch with Apple
  Accelerate ran the floor model in 72 ms, so CoreML (E6.2) is the next chance.
- **2026-11-27** E6.2: eight harness candidates, one per variant:
  `floor-dinov2-s-v10-` and `depth-student-` with `onnx`, `int8` and `coreml`,
  and `detect-yolo26n-int8` and `-coreml`. The variant is in the name, not in
  `--device`, because the report keys its tables by candidate and dataset.
  CoreML runs the FP32 file, since it has no integer products; ONNX Runtime
  hands CoreML what it can run and keeps the rest on the CPU. Thread caps were
  already `--threads`. `OnnxDetector` now opens its session through
  `onnx_models.session`. Smoke run (20 nyuv2-val or 50 v10 val images, 2
  threads, not a cool session): floor 235 ms FP32, 115 INT8 (IoU 0.322 to 0.308
  on these 20), 106 CoreML with the same IoU; depth 19, 18 and 18 ms; YOLO 24,
  21 and 9 ms, but INT8 loses 0.024 mAP50 against CoreML's 0. CoreML looks like
  the better route for all three; E6.3 decides on the full sets.
- **2026-11-29** Scope, after M4: negative obstacles (S4, S5) and fault
  injection (F1, F2) back in as musts, after the safety monitor they build on.
  The speed sweep stays cut. The fleet is wanted after the course; OCR is a
  maybe for the demo week; the C++ plugin, CI launch tests, AWS and the LLM
  parser are out. All of it, with costs, in [Later](#later). The real photos are
  not taken yet, so stair photos are added to the shot list for S5. M4.3 ticked:
  it was done in M4 but never checked off.
- **2026-11-29** S1 redesigned before any code (ADR 0010): the level camera, 0.5
  m up with a 50 degree vertical view, first sees the floor 1.07 m ahead, and
  the stopping path at 0.5 m/s is about 0.2 to 0.4 m ahead, so the planned check
  of the path's pixels would always look at nothing. The monitor now keeps a
  short floor memory and lets the robot drive only onto floor it has seen.
  Rejected: checking the band past the blind strip, and tilting the camera (M4.8
  would need a rerun).
- **2026-11-29** E6.3: one cool `latency.sh e6` session, 27 runs (each variant
  at 1, 2 and 4 threads, full nyuv2-val and v10 val), and `minifsd.eval.edge`
  for the pick and the stack. INT8 fails the 0.01 rule for the floor model (IoU
  0.516 to 0.489) and YOLO (mAP50 0.933 to 0.912), and only the depth student
  keeps its score. CoreML loses nothing on all three and wins: floor 100 ms
  against 222 ms for FP32 at 2 threads, YOLO 9 against 21, depth 17 against 19.
  Stack 126 ms at 1 and 2 threads, 119 at 4 (ONNX depth at 13 ms); the 50 ms
  budget is missed at every cap, and the floor model is 100 ms of it. CoreML's
  time is flat across caps, since it runs on the GPU or Neural Engine, so the
  thread caps (ADR 0009) bound only the CPU variants; the report says so. Peak
  memory for the depth runs (1.8 GB) is mostly the NYUv2 file, not the model.
  Four rows logged `-dirty`: docs were edited during the session, no code.
- **2026-11-29** E6.5 and E6.6 added before E6.4, so the sustained run times the
  final stack: a smaller floor input, then the models run in parallel. Without
  them the stack stays at 126 ms, and the report gives that.
- **2026-11-30** S1: `minifsd.safety.monitor`. `FloorMemory` keeps each 5 cm
  cell's last sighting in a dict, out to 2.5 m (3 x 3 m reached only 1.5 m, too
  short for the plan's own "seen from 2 m back" test). The spawn seed is 1.2 m,
  not 1 m: the camera first sees floor at 1.07 m, so a 1 m seed left a ring
  never marked, and the robot would have stopped 0.6 m out. A cell any non-floor
  pixel lands in reads as not floor. `see` costs 5.9 ms a frame at stride 2 and
  `path_clear` 0.06 ms. A seed loop stepping in metres skipped cells (7 x 0.05 /
  0.05 is 6.999...); it steps through cell indices now. Known risk for S3: a
  robot that turns towards floor it never saw (beside it, say) can't move
  forward until it backs up or the view changes.
