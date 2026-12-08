# Repository layout

Where things live and why.

```text
mini-fsd/
├── src/minifsd/                 # All ROS-free logic (ADR 0003). Plain Python.
│   ├── world/                   # The simulated world
│   │   ├── floor_plan.py        # Seeded hallway + numbered rooms
│   │   ├── mjcf.py              # Layout -> MuJoCo XML, planar robot
│   │   ├── sim.py               # MuJoCo wrapper: drive, watchdog, render
│   │   ├── clutter.py           # Boxes on the floor as obstacles
│   │   ├── signs.py             # Room numbers drawn on sign plates
│   │   ├── occupancy.py         # Layout -> Nav2 occupancy map
│   │   ├── people.py            # Walkers pacing the hallway
│   │   ├── drops.py             # Floor openings, falls (ADR 0011)
│   │   └── scene.py             # Openings, clutter, walkers for a seed
│   ├── geometry/
│   │   ├── frames.py            # Quaternions, optical frame, intrinsics
│   │   ├── camera.py            # Pinhole model, checkerboard calibration
│   │   └── ground.py            # Where a pixel's ray meets the floor
│   ├── perception/
│   │   ├── floor_classical.py   # Classical floor baseline
│   │   ├── depth_anything.py    # Depth Anything V2 wrapper
│   │   ├── floor_segformer.py   # SegFormer-B0 floor model
│   │   ├── floor_dino.py        # Frozen DINOv2 + floor head
│   │   ├── detect_onnx.py       # YOLO26n / RF-DETR through ONNX Runtime
│   │   ├── depth_student.py     # Distilled SegFormer-B0 depth
│   │   ├── centernet.py         # Box targets and decoding
│   │   ├── hydra.py             # HydraNet-lite, one backbone, three heads
│   │   ├── obstacles.py         # Depth image to costmap points
│   │   ├── metric_depth.py      # Relative depth to metres, from the floor
│   │   ├── onnx_export.py       # Floor and depth models to ONNX, cv env
│   │   ├── onnx_models.py       # Those models in ONNX Runtime, no torch
│   │   ├── pipeline.py          # One frame to costmap points, ROS-free
│   │   └── picks.py             # The models the robot runs, and how
│   ├── eval/
│   │   ├── metrics.py           # IoU, AbsRel, delta1
│   │   ├── detection.py         # mAP at IoU 0.5
│   │   ├── harness.py           # Accuracy + latency CLI for E1-E6
│   │   ├── floor.py             # Floor IoU and latency on a dataset
│   │   ├── depth.py             # Relative depth on NYUv2, both alignments
│   │   ├── depth_align.py       # Relative depth to metres: scale and shift
│   │   ├── precomputed.py       # Models run elsewhere, scored here
│   │   ├── edge.py              # Which variant of each pick to run
│   │   ├── stack.py             # The stack's time per frame
│   │   ├── report.py            # Tables and Pareto fronts for the report
│   │   └── closed_loop.py       # Mission records, tables, sign test
│   ├── data/
│   │   ├── nyuv2.py             # NYU Depth V2 loader
│   │   ├── datagen.py           # Sim frames + labels, split by seed
│   │   ├── camera_effects.py    # Blur, noise, exposure, JPEG on renders
│   │   ├── boxes.py             # Object boxes from renders, COCO files
│   │   ├── coco_people.py       # COCO person subset for detection
│   │   ├── real_labels.py       # Real-photo labelling logic
│   │   └── real.py              # The real split, frozen by hash
│   ├── train/                   # Training code, run on Explorer (ADR 0007)
│   │   ├── pack.py              # Datasets zipped for Google Drive
│   │   ├── adapters.py          # v9 + COCO to YOLO, RF-DETR, floor pairs
│   │   ├── floor.py             # Shared floor training loop, resume
│   │   ├── segformer.py         # SegFormer-B0 floor recipe
│   │   ├── dino.py              # DINOv2 floor-head recipe
│   │   └── ...                  # YOLO26n, RF-DETR, depth student, HydraNet
│   ├── safety/
│   │   └── monitor.py           # Drive only onto floor seen (ADR 0010)
│   ├── faults/
│   │   └── injector.py          # Perception faults from a set time
│   ├── mission/
│   │   └── goals.py             # "go to room 103" -> goal pose
│   └── demo/                    # Folder of photos -> overlays, no ROS
├── tests/                       # pytest + Hypothesis, mirrors src/minifsd
├── notebooks/
│   └── train_colab.ipynb        # Thin Colab runner: Drive, install, train
├── ros2_ws/src/                 # ROS 2 packages: thin shells over minifsd
│   ├── mini_fsd_sim/            # sim_node: clock, odom, TF, camera
│   ├── mini_fsd_bringup/        # Launch files, RViz config, Nav2 params
│   ├── mini_fsd_mission/        # mission_node
│   ├── mini_fsd_perception/     # perception_node
│   └── mini_fsd_safety/         # safety_monitor, Nav2 to the sim
├── tools/                       # Scripts run by hand, not imported
│   ├── closed_loop.py           # Runs the closed-loop missions headless
│   ├── label_real.py            # Labels real photos with SAM 2.1
│   ├── calibrate_phone.py       # Phone intrinsics from checkerboards
│   └── report_*.py              # Report figures and tables
├── scripts/
│   ├── latency.sh               # One cool session timing every candidate
│   ├── overnight.sh             # The unattended batch of long runs
│   ├── real_test.sh             # Scores one real test floor (ADR 0012)
│   └── explorer/                # Training on Northeastern's Explorer (ADR 0007)
│       ├── setup.sh             # One-time venvs, data unpack, GPU check
│       └── train.sbatch         # Slurm job: one minifsd.train module
├── docs/
│   ├── README.md                # Index of all docs
│   ├── design.md                # The design as approved on Nov 10
│   ├── repo.md                  # This file
│   ├── decisions/               # ADRs: why each design choice was made
│   ├── report/                  # IEEE report: main.tex, figures/, tables/
│   ├── labelling-guide.md       # Rules for labelling the real photos
│   ├── real-photo-protocol.md   # How the real photos were taken
│   ├── real-photo-manifest.json # Hashes that freeze the real split
│   └── proposal/                # The Nov 10 project proposal
├── .github/                     # CI workflow and PR template
├── pixi.toml / pixi.lock        # Environment (ADR 0001); lock is generated
├── pyproject.toml               # minifsd package + ruff/mypy/pytest config
├── data/                        # Datasets and renders (gitignored)
├── papers/                      # Paper PDFs (gitignored)
└── private/                     # Campus floor plans, digital twin (gitignored)
```

## Rules of thumb

- New logic goes in `src/minifsd` with a test in `tests/`. A ROS node only wraps
  it.
- `minifsd` never imports ROS.
- Anything large (datasets, renders, checkpoints, videos) goes in `data/` or
  `runs/`, which git ignores. Pre-commit blocks files over 1 MB.
- A choice someone might question gets an ADR in `docs/decisions/`.
