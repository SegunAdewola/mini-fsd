# Mini FSD

A small differential-drive robot in a MuJoCo simulation drives itself to a named
room ("go to room 103") with one forward camera as its only obstacle sensor. ROS
2 Jazzy and Nav2 plan and follow the route. Three learned models see the world
for it: a floor segmenter (frozen DINOv2-S with a trained head), a depth network
distilled from Depth Anything V2, and a YOLO26n detector for people, obstacles,
doors and room signs. They were trained almost entirely on frames from my own
simulator's data engine, tested on real hallway photos, and run together on an 8
GB M1 MacBook Air: 53 ms per frame on an idle laptop, against a 50 ms budget,
and 118 ms at p95 with the rest of the robot running. A safety monitor stops the
robot when it is about to drive onto ground the floor model has not seen. This
is my final project for CS5330 (Pattern Recognition and Computer Vision) at
Northeastern University. The report is
[docs/report/main.tex](docs/report/main.tex).

## Contents

- [Environment setup](#environment-setup)
- [Trained weights](#trained-weights)
- [Inference on a folder of images](#inference-on-a-folder-of-images)
- [Data](#data)
- [Training](#training)
- [Reproducing the report's results](#reproducing-the-reports-results)
- [Running the robot](#running-the-robot)
- [Repository layout](#repository-layout)
- [Tests and linting](#tests-and-linting)
- [License](#license)

## Environment setup

Requirements: an Apple Silicon Mac with macOS 14 or later, and
[pixi](https://pixi.sh) (`curl -fsSL https://pixi.sh/install.sh | sh`). ROS 2
installs on macOS only from conda packages (RoboStack), so the project uses pixi
instead of pip or plain conda. `pixi.toml` lists the dependencies and
`pixi.lock` pins the exact build of every package, so `pixi install` gives the
same environment I used.

```shell
git clone https://github.com/SegunAdewola/mini-fsd.git
cd mini-fsd
pixi install          # the default env: ROS 2, MuJoCo, our package (several GB)
pixi install -e cv    # torch and transformers, for training and the harness
```

There are five environments, so torch never has to share an install with ROS:

| Environment | What it has                                        | Used for              |
| ----------- | -------------------------------------------------- | --------------------- |
| `default`   | ROS 2 Jazzy, Nav2, MuJoCo, ONNX Runtime, `minifsd` | the robot, the demo   |
| `core`      | `minifsd` and its tests, no ROS                    | CI                    |
| `cv`        | `core` plus PyTorch and transformers               | training, the harness |
| `lint`      | linters only                                       | git hooks, CI         |
| `report`    | tectonic (LaTeX)                                   | building the report   |

The versions that matter, all from `pixi.lock`:

| Package      | Version                                         |
| ------------ | ----------------------------------------------- |
| Python       | 3.12.16                                         |
| PyTorch      | 2.14.1 (CPU, Apple Accelerate BLAS)             |
| torchvision  | 0.29.2                                          |
| transformers | 5.24.0                                          |
| ONNX Runtime | 1.32.0                                          |
| OpenCV       | 5.1.0                                           |
| NumPy        | 2.5.5                                           |
| MuJoCo       | 4.0.1                                           |
| ROS 2        | Jazzy (`ros-jazzy-desktop` 0.11.0, Nav2 1.3.13) |

Training ran on GPUs (Colab and Northeastern's Explorer cluster), which pip
install the same torch and transformers versions. See [Training](#training).

## Trained weights

Weights are not in git. They are attached to the
[v1.0 release](https://github.com/SegunAdewola/mini-fsd/releases/tag/v1.0):

| File               | Size         | What it holds                              |
| ------------------ | ------------ | ------------------------------------------ |
| `models-demo.zip`  | about 190 MB | the three models the robot runs, as ONNX   |
| `models-all.zip`   | about 1.3 GB | every trained model the report scores      |
| `results-logs.zip` | under 1 MB   | the result logs behind the report's tables |

Each zip unpacks into the right place from the repo root:

```shell
curl -LO https://github.com/SegunAdewola/mini-fsd/releases/download/v1.0/models-demo.zip
unzip models-demo.zip      # writes data/models/...
```

The demo and the robot need only `models-demo.zip`. The harness needs
`models-all.zip`. Depth Anything V2 Small, the depth teacher, comes from Hugging
Face (`depth-anything/Depth-Anything-V2-Small-hf`) and is in `models-all.zip` as
downloaded.

## Inference on a folder of images

One command runs the robot's three models on every photo in a folder:

```shell
pixi run python -m minifsd.demo.run --input path/to/photos --output runs/demo
```

For each photo it writes `<name>_overlay.png` (floor tinted green, boxes drawn)
and `<name>_depth.png` (relative depth as a colour map), and prints the time per
photo. It reads JPEG and PNG, and phone photos come out upright. The first run
compiles the models for CoreML, which took 1.5 minutes on my M1; later runs
start in about 20 seconds. Flags:

- `--models DIR`: where the ONNX files are (default `data/models`).
- `--variant picked|fp32`: `picked` is what the robot runs (CoreML, floor model
  at 196 px). `fp32` runs everything on the CPU at full size and is the one to
  use off a Mac.
- `--threads N`: the CPU thread cap (default 2, the report's budget).

## Data

No dataset is in the repository. Everything goes under `data/`, which git
ignores. Four sources:

**NYU Depth V2** (real indoor photos with depth and per-pixel labels). Two files
into `data/nyuv2/`:

```shell
mkdir -p data/nyuv2 && cd data/nyuv2
curl -LO https://horatio.cs.nyu.edu/mit/silberman/nyu_depth_v2/nyu_depth_v2_labeled.mat   # about 3 GB
curl -LO https://horatio.cs.nyu.edu/mit/silberman/indoor_seg_sup/splits.mat
cd ../..
```

The harness takes its splits from these: `nyuv2-test` is the official 654,
`nyuv2-val` and `nyuv2-fit` are fixed samples of the official train set
(`minifsd.eval.harness`). I chose models on `nyuv2-val` only.

**Simulator frames** (the training data). The data engine renders RGB, an exact
floor mask, depth and COCO boxes from random floor plans, with the camera,
lighting, textures, glass and camera noise randomized. Splits are by floor-plan
seed, so no layout appears in two splits. v10, the set every picked model
trained on (about 10 minutes and 1.3 GB on the M1):

```shell
pixi run python -m minifsd.data.datagen --split train --plans 450 --furniture --clutter 10 --out data/sim/v10
pixi run python -m minifsd.data.datagen --split val --plans 25 --furniture --clutter 10 --out data/sim/v10
pixi run python -m minifsd.data.datagen --split test --plans 25 --furniture --clutter 10 --out data/sim/v10
```

The floor-openings set from the report's Drops section adds `--drops 2`, on
seeds from the 1,000th of each split so none is a v10 plan:

```shell
pixi run python -m minifsd.data.datagen --split train --plans 100 --first-plan 1000 --furniture --clutter 10 --drops 2 --out data/sim/v10-drops
pixi run python -m minifsd.data.datagen --split val --plans 25 --first-plan 1000 --furniture --clutter 10 --drops 2 --out data/sim/v10-drops
```

**COCO 2017 people** (real people for the detector; the sim has none). Download
the annotations, then the script fetches only the images it keeps:

```shell
mkdir -p data/coco && curl -L -o data/coco/annotations_trainval2017.zip \
  http://images.cocodataset.org/annotations/annotations_trainval2017.zip
unzip data/coco/annotations_trainval2017.zip -d data/coco
pixi run python -m minifsd.data.coco_people --split train2017 --n 5000 \
  --annotations data/coco/annotations/instances_train2017.json --out data/coco-people/train
pixi run python -m minifsd.data.coco_people --split val2017 --n 500 \
  --annotations data/coco/annotations/instances_val2017.json --out data/coco-people/val
```

**Real hallway photos** (the test set). I took these with a Pixel 8a on floors
of one campus building and labelled them myself with `tools/label_real.py`. They
are not published: they show campus interiors and people who did not agree to be
in a public dataset. `docs/real-photo-manifest.json` records the SHA-256 of
every photo, so the frozen split can be checked but not rebuilt. The protocol is
in [docs/real-photo-protocol.md](docs/real-photo-protocol.md).

## Training

Training ran on GPUs: Colab for the first runs, then Explorer
([ADR 0007](docs/decisions/)). The logic lives in `minifsd.train`, and each
module resumes from its last checkpoint, so a dropped session or an 8-hour Slurm
limit costs at most one epoch. The floor, depth, HydraNet and YOLO configs fix
their seeds (the starting weights and the data order); RF-DETR is left on its
library's default. The hyperparameters are in each module's config and the
report's Methodology section.

1. Pack the datasets for upload (Drive and Explorer are slow with many small
   files):
   `pixi run python -m minifsd.train.pack --out data/packs data/sim/v10 data/coco-people`
1. On Colab, open [notebooks/train_colab.ipynb](notebooks/train_colab.ipynb),
   set `RUN` and the module, and run all cells. On Explorer, run
   `scripts/explorer/setup.sh` once on a GPU node, then submit
   `scripts/explorer/train.sbatch MODULE [FLAGS]`; examples are at the top of
   that file.
1. The modules, with `D` the data folder and `R` the runs folder:

| Model                           | Command                                                                                                                                                                         |
| ------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Floor, DINOv2-S head (the pick) | `python -m minifsd.train.dino --train $D/v10/train --val $D/v10/val --run-dir $R/floor-dinov2-s-v10`                                                                            |
| Floor, SegFormer-B0             | `python -m minifsd.train.segformer --train $D/v10/train --val $D/v10/val --run-dir $R/floor-segformer-b0-v10`                                                                   |
| Detector, YOLO26n (the pick)    | `python -m minifsd.train.yolo --run-dir $R/yolo --train v10=$D/v10/train coco=$D/coco-people/train --val v10=$D/v10/val coco=$D/coco-people/val`                                |
| Detector, RF-DETR Nano          | `python -m minifsd.train.rf_detr --run-dir $R/rfdetr` with YOLO's `--train` and `--val`                                                                                         |
| Depth student (the pick)        | `python -m minifsd.train.depth_student teach --nyu $D/nyuv2 --out $D/teach`, then `... train --sim $D/v10/train --teacher $D/teach --val $D/v10/val --run-dir $R/depth-student` |
| HydraNet-lite (E4)              | `python -m minifsd.train.hydra --train $D/v10/train $D/coco-people/train --val $D/v10/val --run-dir $R/e4`                                                                      |

Last, copy each run's `best/` folder to `data/models/<name>/` on the Mac (the
names in the harness's candidate list), then export the robot's models to ONNX:

```shell
pixi run -e cv python -m minifsd.perception.onnx_export floor data/models/floor-dinov2-s-v10 data/models/floor-dinov2-s-v10.onnx
pixi run -e cv python -m minifsd.perception.onnx_export floor data/models/floor-dinov2-s-v10 data/models/floor-dinov2-s-v10@196.onnx --size 196x266
pixi run -e cv python -m minifsd.perception.onnx_export depth data/models/depth-student data/models/depth-student.onnx
```

YOLO26n exports its own `best.onnx` at the end of training.

## Reproducing the report's results

Every accuracy and latency number in the report comes from one harness, which
scores any candidate on any dataset under the same 2-thread budget and appends a
JSON line (with the git commit) to `runs/harness/results.jsonl`:

```shell
pixi run -e cv python -m minifsd.eval.harness --candidate floor-dinov2-s-v10 --dataset nyuv2-val --threads 2
pixi run -e cv python -m minifsd.eval.harness --candidate detect-yolo26n --dataset coco:data/sim/v10/val --threads 2
```

`--help` lists every candidate. The scripts below run the report's batches. Run
them plugged in with other apps closed, because the fanless M1 slows down as it
heats:

| Report section                                              | Command                                                            |
| ----------------------------------------------------------- | ------------------------------------------------------------------ |
| Model comparison latencies (E1 to E4)                       | `bash scripts/latency.sh`                                          |
| Edge variants and input size (E6)                           | `bash scripts/latency.sh e6` and `bash scripts/latency.sh e6-size` |
| The stack's time per frame, loaded (E6.4)                   | `bash scripts/e64_loaded.sh`                                       |
| Closed loop: safety monitor, faults, openings (S3, F2, S5c) | `caffeinate -i bash scripts/overnight.sh`                          |
| Real test photos, one floor                                 | `bash scripts/real_test.sh 14` (needs the photos)                  |

The tables and figures are rebuilt from those logs. To check the report's
numbers without rerunning anything, unzip `results-logs.zip` from the release
(it writes `runs/harness/` and `runs/closed_loop/`) and run:

```shell
pixi run python -m minifsd.eval.report --task floor --metric iou --datasets nyuv2-val sim:data/sim/v10/val --latency-from nyuv2-val
pixi run python tools/report_loop.py            # S3, F2 and S5c tables
pixi run python -m minifsd.eval.stack --plot docs/report/figures/stack.pdf
pixi run -e report report                       # builds docs/report/main.pdf
```

The figure scripts are in `tools/report_*.py`; each one's docstring gives its
command. Parameter values in the report (the safety monitor's 0.118 s latency,
the depth fallback fit, the thresholds) are module constants with a comment
saying where each came from, for example `minifsd.safety.monitor.LATENCY`.

## Running the robot

```shell
pixi run sim                    # the simulator and RViz
pixi run teleop                 # in a second terminal: drive with the keyboard
pixi run nav perception:=model  # Nav2 on the camera models; send goals from RViz
```

A headless closed-loop run (missions to every room, no RViz):

```shell
pixi run python tools/closed_loop.py --seeds 0 --rooms 1   # a short dry run
```

## Repository layout

The full annotated tree is in [docs/repo.md](docs/repo.md). In short:

| Path           | What it holds                                                                                                                 |
| -------------- | ----------------------------------------------------------------------------------------------------------------------------- |
| `src/minifsd/` | all the logic, with no ROS imports ([ADR 0003](docs/decisions/)): world, data, perception, train, eval, safety, demo          |
| `ros2_ws/src/` | thin ROS 2 nodes over `minifsd`: sim, perception, mission, safety, bringup                                                    |
| `tests/`       | pytest and Hypothesis tests, mirroring `src/minifsd`                                                                          |
| `tools/`       | scripts run by hand: labelling, calibration, closed loop, report figures                                                      |
| `scripts/`     | batch runs (latency, overnight, real test) and the Explorer jobs                                                              |
| `notebooks/`   | the Colab training runner                                                                                                     |
| `docs/`        | the [design](docs/design.md), [decisions](docs/decisions/), [implementation plan](docs/implementation-plan.md), report source |

## Tests and linting

```shell
pixi run test         # unit and property tests (pytest, Hypothesis)
pixi run test-ros     # ROS node smoke tests
pixi run lint         # every linter, through pre-commit
pixi run typecheck    # mypy
```

CI runs the lint job and the ROS-free tests on every push.

## License

Apache-2.0. See [LICENSE](LICENSE). Third-party models and datasets keep their
own licenses: YOLO26n weights are AGPL-3.0 (Ultralytics), DINOv2 is Apache-2.0,
SegFormer's pretrained weights are under NVIDIA's license, NYU Depth V2 and COCO
under their own terms.
