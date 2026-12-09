# Mini FSD

Mini FSD is a simulated indoor robot that drives to a named room ("go to room
103") with one forward camera as its only obstacle sensor. The robot runs three
small models on each camera frame: a floor segmenter (a linear head on frozen
DINOv2-S features), a depth network distilled from Depth Anything V2, and a
YOLO26n detector for people, obstacles, doors and room signs. I trained them
almost entirely on images from my data engine in MuJoCo, then tested them on
real hallway photos. ROS 2 and Nav2 plan and steer, and a safety monitor stops
the robot unless the camera's latest view shows clear floor over the distance
the robot needs to stop. Everything runs on an 8 GB M1 MacBook Air. I built it
as my final project for CS5330 (Pattern Recognition and Computer Vision) at
Northeastern University; the write-up is in
[docs/report/main.pdf](docs/report/main.pdf).

![The robot driving to room 103: its camera, depth and detections on the left, and Nav2's costmap and planned path on the right](docs/images/drive.gif)

| Result                                                      | Value                           |
| ----------------------------------------------------------- | ------------------------------- |
| Floor IoU on the test photos (floor 14)                     | 0.813                           |
| Perception time per frame, all three models, idle M1        | 53 ms (from 290 ms)             |
| Collisions per mission with the safety monitor, 60 missions | 2.32 (5.57 without)             |
| Falls into floor openings with the monitor                  | none (7 in 20 missions without) |
| Tests (pytest and Hypothesis property tests)                | about 720                       |

## Contents

- [Try it](#try-it)
  - [Run the models on your own photos](#run-the-models-on-your-own-photos)
  - [Drive the robot](#drive-the-robot)
  - [Troubleshooting](#troubleshooting)
- [How it works](#how-it-works)
- [Reproducing the results](#reproducing-the-results)
  - [Data](#data)
  - [Training](#training)
  - [Evaluation](#evaluation)
- [Repository layout](#repository-layout)
- [Development](#development)
- [License](#license)

## Try it

You can run the photo demo or drive the robot. The photo demo runs on any
computer with Python 3.12 and takes about five minutes. The robot needs an Apple
Silicon Mac, because ROS 2 installs on macOS only from the RoboStack conda
builds that this project pins.

| Step                                                                          | Download     | Disk         | Time, first run                                               |
| ----------------------------------------------------------------------------- | ------------ | ------------ | ------------------------------------------------------------- |
| Photo demo: pip packages and models                                           | about 250 MB | about 600 MB | 5 min                                                         |
| Robot: `pixi install` (ROS 2, Nav2, MuJoCo)                                   | about 2 GB   | 6.2 GB       | 15 to 30 min on a fast connection, over an hour on a slow one |
| Robot: first launch (builds the ROS packages, compiles the models for CoreML) | none         | small        | about 3 min                                                   |
| Training and evaluation: `pixi install -e cv` (PyTorch)                       | about 1 GB   | 2.2 GB       | 10 min                                                        |

### Run the models on your own photos

Any OS, Python 3.12:

```shell
git clone https://github.com/SegunAdewola/mini-fsd.git
cd mini-fsd
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e .
curl -LO https://github.com/SegunAdewola/mini-fsd/releases/download/v1.0/models-demo.zip
unzip models-demo.zip            # writes data/models/
python -m minifsd.demo.run --input path/to/photos --output runs/demo --variant fp32
```

For each photo the demo writes `<name>_overlay.png`, with the floor tinted green
and the detector's boxes drawn, and `<name>_depth.png`, with nearer surfaces
brighter. It reads JPEG and PNG, and phone photos come out upright. Expect about
a second per photo on a laptop CPU:

```text
  hallway.jpg: 1003 ms, 3 boxes
  office.jpg: 949 ms, 0 boxes
2 photos, results in runs/demo/
```

On an Apple Silicon Mac, leave out `--variant fp32` to run the robot's
configuration (CoreML, with the floor model at 196 px). The first run spends
about 90 s compiling the models. After that the models take about 95 ms per
photo. The time that the demo prints also includes resizing the photo and
drawing the overlays, so a 12 MP phone photo shows 0.5 to 1 s.

### Drive the robot

Apple Silicon Mac, macOS 14 or later. Install [pixi](https://pixi.sh) first:

```shell
curl -fsSL https://pixi.sh/install.sh | sh     # then open a new terminal
git clone https://github.com/SegunAdewola/mini-fsd.git
cd mini-fsd
pixi install                                   # the long step, see the table above
curl -LO https://github.com/SegunAdewola/mini-fsd/releases/download/v1.0/models-demo.zip
unzip models-demo.zip
pixi run test                                  # optional: about 720 tests, ends "passed"
```

Start the simulator, Nav2, the camera models and the safety monitor:

```shell
pixi run nav perception:=model monitor:=true
```

RViz opens with the map on the right and the camera, perception overlay and
depth on the left. **Wait until the terminal prints
`running the picked models from ...`.** On the first launch this takes about 90
s while CoreML compiles the models; after that it takes about 20 s. A mission
sent before then fails.

Then, in a second terminal in the same folder, send the robot to a room. The
rooms are 101 to 108:

```shell
pixi run go 103
```

The launch terminal prints `accepted: room 103` and, when the robot gets there,
`succeeded: room 103`. You can also click **2D Goal Pose** in RViz and drag an
arrow anywhere on the map.

Options for `pixi run nav`, all optional:

| Option              | Default | What it does                                                        |
| ------------------- | ------- | ------------------------------------------------------------------- |
| `perception:=model` | `truth` | `truth` reads obstacles from the simulator; `model` from the camera |
| `monitor:=true`     | `false` | the safety monitor between Nav2 and the robot                       |
| `people:=2`         | `0`     | people walking the hallway                                          |
| `drops:=2`          | `0`     | openings cut into the hallway floor                                 |
| `seed:=7`           | `0`     | a different generated floor plan                                    |

To drive by hand instead, run `pixi run sim`, then `pixi run teleop` in a second
terminal.

### Troubleshooting

- **`pixi install` stops while fetching package metadata.** Run it again; it
  resumes. On a slow connection, `pixi install --frozen` skips the metadata
  check and installs exactly what `pixi.lock` lists.
- **`pixi install` warns that it skipped post-link scripts.** Ignore it. pixi
  does not run package install scripts by default, and nothing here needs them.
- **A mission fails straight away.** The camera models were still loading. Wait
  for `running the picked models`, then send it again.
- **The robot turns on the spot near a box.** The safety monitor stops the robot
  when the camera's latest view does not show clear floor ahead. This stop is
  the monitor working as designed. A box with a person beside it can close a
  hallway completely; send the robot to another room.
- **RViz prints shader errors at startup.** They are harmless on macOS.
- **macOS asks to allow incoming connections.** It shouldn't, because ROS
  traffic is kept on this machine (`ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST`).
  If it does, allow it or deny it; both work.

## How it works

![The running system](docs/images/system.png)

The simulator renders the robot's camera images at 320x240. Each frame goes
through the three models in parallel. The depth is scaled to metres using the
camera's known height above the floor. Its points, and the bottom edges of
person and obstacle boxes with a score of at least 0.4, become obstacles in
Nav2's local costmap. The safety monitor takes the floor mask as input. It stops
the robot unless the camera's latest view shows clear floor over the distance
the robot needs to stop.

![A held-out synthetic frame, the floor and boxes the robot's models found in it, and their depth estimate](docs/images/perception.png)

**The data engine:** Every training image is rendered from a random floor plan
with random lighting, textures, glass, furniture, camera height and camera
noise. MuJoCo renders the ground-truth labels with each image: a floor mask,
depth in millimetres, and bounding boxes in COCO format. I split the floor plans
into training, validation and test sets, and no floor plan appears in more than
one set.

![Four validation frames from the data engine and their labels](docs/images/engine.png)

**Choosing models under a budget:** I scored every model's accuracy and timed it
with the same evaluation program, limited to two CPU threads. It reports the p50
and p95 latency and the peak memory. I chose the models on held-out real photos
(NYUv2 and the floor 15 photos), because the model that scored best on synthetic
images was often not the best on real photos. The floor model is a linear probe
on frozen DINOv2-S. It scored higher than a fine-tuned SegFormer-B0 on the NYUv2
validation photos and is faster.

![Floor IoU against latency on NYUv2 validation images](docs/images/e2-front.png)

**The safety monitor:** With the monitor on, the robot had less than half as
many collisions over the same 60 missions. In 20 missions with openings in the
floor, it never drove into one. It did not reach more rooms, because the cells
that the monitor blocks are not added to Nav2's costmap, and Nav2 keeps planning
through them.

![Collisions per mission with and without the safety monitor](docs/images/s3.png)

The design is in [docs/design.md](docs/design.md), and each decision someone
might question has a short record in [docs/decisions](docs/decisions/).

## Reproducing the results

The full pipeline needs the `cv` environment (`pixi install -e cv`) and the data
below. Training needs a GPU; I used Colab and Northeastern's Explorer cluster.
The trained weights are on the
[v1.0 release](https://github.com/SegunAdewola/mini-fsd/releases/tag/v1.0):

| File               | Size   | What it holds                                    |
| ------------------ | ------ | ------------------------------------------------ |
| `models-demo.zip`  | 186 MB | the three models the robot runs, as ONNX         |
| `models-all.zip`   | 1.3 GB | every trained model the report scores            |
| `results-logs.zip` | 22 KB  | the result logs behind every table in the report |

Each zip unpacks into the right place from the repo root. The versions that
matter, all pinned in `pixi.lock`: Python 3.12.16, PyTorch 2.14.1 (CPU, Apple
Accelerate), torchvision 0.29.2, transformers 5.24.0, ONNX Runtime 1.32.0,
OpenCV 5.1.0, NumPy 2.5.5, MuJoCo 4.0.1, and ROS 2 Jazzy with Nav2 1.3.13.

### Data

Nothing here is in git. Everything goes under `data/`, which git ignores.

**NYU Depth V2**, photos of indoor scenes with depth and per-pixel labels:

```shell
mkdir -p data/nyuv2
curl -L -o data/nyuv2/nyu_depth_v2_labeled.mat https://horatio.cs.nyu.edu/mit/silberman/nyu_depth_v2/nyu_depth_v2_labeled.mat   # 3 GB
curl -L -o data/nyuv2/splits.mat https://horatio.cs.nyu.edu/mit/silberman/indoor_seg_sup/splits.mat
```

`nyuv2-test` is the official 654-image test split. `nyuv2-val` (200 images) and
`nyuv2-fit` (100) are fixed samples of the official train split, used to choose
models and to fit the depth scale.

**Simulator frames.** v10 is the set that every chosen model was trained on: 450
train plans and 25 each for val and test, 20 frames a plan, about 25 minutes and
1.4 GB on an M1.

```shell
for split_plans in train:450 val:25 test:25; do
  pixi run python -m minifsd.data.datagen --split "${split_plans%%:*}" \
    --plans "${split_plans##*:}" --furniture --clutter 10 --out data/sim/v10
done
```

The set with floor openings adds `--drops 2` and starts at each split's 1,000th
seed, so it shares no plan with v10:

```shell
pixi run python -m minifsd.data.datagen --split train --plans 100 --first-plan 1000 \
  --furniture --clutter 10 --drops 2 --out data/sim/v10-drops
pixi run python -m minifsd.data.datagen --split val --plans 25 --first-plan 1000 \
  --furniture --clutter 10 --drops 2 --out data/sim/v10-drops
```

**COCO 2017 people**, photos of people for the detector, because the simulator
does not contain people. The script downloads only the images it keeps:

```shell
mkdir -p data/coco
curl -L -o data/coco/annotations.zip http://images.cocodataset.org/annotations/annotations_trainval2017.zip
unzip data/coco/annotations.zip -d data/coco
pixi run python -m minifsd.data.coco_people --split train2017 --n 5000 \
  --annotations data/coco/annotations/instances_train2017.json --out data/coco-people/train
pixi run python -m minifsd.data.coco_people --split val2017 --n 500 \
  --annotations data/coco/annotations/instances_val2017.json --out data/coco-people/val
```

**Real hallway photos.** I took 60 photos a floor with a Pixel 8a in one campus
building and labelled them with `tools/label_real.py`. They are not published,
because they show campus interiors and people who did not agree to be in a
public dataset. [docs/real-photo-manifest.json](docs/real-photo-manifest.json)
records the SHA-256 of every photo, so the split is fixed and checkable. The
protocol is in [docs/real-photo-protocol.md](docs/real-photo-protocol.md).

### Training

Each module in `minifsd.train` resumes from its last checkpoint, so a dropped
Colab session or an 8-hour Slurm limit costs at most one epoch. Every config
fixes its seed. The released RF-DETR checkpoint was trained before its seed was
added, so a retrain will come close to it but won't match it exactly; RF-DETR
isn't one of the models the robot runs. Hyperparameters are in each module's
`Config`.

1. Zip the datasets for upload:
   `pixi run python -m minifsd.train.pack --out data/packs data/sim/v10 data/coco-people`
1. On Colab, run [notebooks/train_colab.ipynb](notebooks/train_colab.ipynb). On
   a Slurm cluster, run `scripts/explorer/setup.sh` once on a GPU node, then
   `sbatch scripts/explorer/train.sbatch MODULE [FLAGS]`.

With `D` the data folder and `R` the runs folder:

| Model                        | Command                                                                                                                                                                         |
| ---------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Floor, DINOv2-S probe (used) | `python -m minifsd.train.dino --train $D/v10/train --val $D/v10/val --run-dir $R/floor-dinov2-s-v10`                                                                            |
| Floor, SegFormer-B0          | `python -m minifsd.train.segformer --train $D/v10/train --val $D/v10/val --run-dir $R/floor-segformer-b0-v10`                                                                   |
| Detector, YOLO26n (used)     | `python -m minifsd.train.yolo --run-dir $R/yolo --train v10=$D/v10/train coco=$D/coco-people/train --val v10=$D/v10/val coco=$D/coco-people/val`                                |
| Detector, RF-DETR Nano       | `python -m minifsd.train.rf_detr --run-dir $R/rfdetr` with the YOLO `--train` and `--val`                                                                                       |
| Depth student (used)         | `python -m minifsd.train.depth_student teach --nyu $D/nyuv2 --out $D/teach`, then `... train --sim $D/v10/train --teacher $D/teach --val $D/v10/val --run-dir $R/depth-student` |
| HydraNet-lite                | `python -m minifsd.train.hydra --train $D/v10/train $D/coco-people/train --val $D/v10/val --run-dir $R/hydra`                                                                   |

Copy each run's `best/` folder to `data/models/<name>/`, using the names in the
evaluation program's candidate list, then export the robot's models to ONNX:

```shell
pixi run -e cv python -m minifsd.perception.onnx_export floor data/models/floor-dinov2-s-v10 data/models/floor-dinov2-s-v10.onnx
pixi run -e cv python -m minifsd.perception.onnx_export floor data/models/floor-dinov2-s-v10 data/models/floor-dinov2-s-v10@196.onnx --size 196x266
pixi run -e cv python -m minifsd.perception.onnx_export depth data/models/depth-student data/models/depth-student.onnx
```

YOLO26n writes `best.onnx` at the end of training.

### Evaluation

Every model's accuracy and latency in the report comes from
`minifsd.eval.harness`. It appends a JSON line with the git commit to
`runs/harness/results.jsonl`:

```shell
pixi run -e cv python -m minifsd.eval.harness --candidate floor-dinov2-s-v10 --dataset nyuv2-val --threads 2
pixi run -e cv python -m minifsd.eval.harness --candidate detect-yolo26n --dataset coco:data/sim/v10/val --threads 2
```

`--help` lists every candidate. The batch scripts below produced the report's
runs. Run them plugged in with other apps closed, since a fanless M1 slows down
as it heats.

| Results                                                    | Command                                                            |
| ---------------------------------------------------------- | ------------------------------------------------------------------ |
| Model latencies                                            | `bash scripts/latency.sh`                                          |
| CPU, INT8 and CoreML variants and input sizes              | `bash scripts/latency.sh e6` and `bash scripts/latency.sh e6-size` |
| Time per frame with the robot running                      | `bash scripts/e64_loaded.sh`                                       |
| Simulated missions: safety monitor, faults, floor openings | `caffeinate -i bash scripts/overnight.sh`                          |
| Real test photos, one floor                                | `bash scripts/real_test.sh 14` (needs the photos)                  |

To check the report's tables without rerunning anything, unzip
`results-logs.zip` (it writes `runs/harness/` and `runs/closed_loop/`) and run:

```shell
pixi run python -m minifsd.eval.report --task floor --metric iou --datasets nyuv2-val sim:data/sim/v10/val --latency-from nyuv2-val
pixi run python tools/report_loop.py
pixi run -e report report        # builds docs/report/main.pdf
```

The figure scripts are `tools/report_*.py`; each docstring gives its command.
Parameters quoted in the report are module constants with a comment giving their
source, such as `minifsd.safety.monitor.LATENCY`.

## Repository layout

| Path           | What it holds                                                                                     |
| -------------- | ------------------------------------------------------------------------------------------------- |
| `src/minifsd/` | all the logic, with no ROS imports ([ADR 0003](docs/decisions/0003-functional-core-ros-shell.md)) |
| `ros2_ws/src/` | thin ROS 2 nodes over `minifsd`: sim, perception, mission, safety, bringup                        |
| `tests/`       | pytest and Hypothesis tests, mirroring `src/minifsd`                                              |
| `tools/`       | scripts run by hand: labelling, calibration, closed loop, report figures                          |
| `scripts/`     | batch runs and the Slurm jobs                                                                     |
| `notebooks/`   | the Colab training runner                                                                         |
| `docs/`        | design, decision records, data protocol, report source                                            |

[docs/repo.md](docs/repo.md) annotates every module.

## Development

```shell
pixi run test         # unit and property tests
pixi run test-ros     # ROS node smoke tests
pixi run lint         # every linter, through pre-commit
pixi run typecheck    # mypy
```

Code follows the Google style guides, enforced by ruff, mypy, markdownlint,
shellcheck and yamllint in pre-commit and in CI on every push.

## License

Apache-2.0, see [LICENSE](LICENSE). Third-party models and datasets keep their
own licenses: YOLO26n weights are AGPL-3.0 (Ultralytics), DINOv2 is Apache-2.0,
SegFormer's pretrained weights are under NVIDIA's license, and NYU Depth V2 and
COCO have their own terms.
