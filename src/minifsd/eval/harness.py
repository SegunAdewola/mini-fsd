r"""The experiment harness: any candidate on any dataset, scored the same way.

    pixi run -e cv python -m minifsd.eval.harness \\
        --candidate depth-anything-v2-small --dataset nyuv2-test --threads 2

Every E1 to E6 number goes through here, so all candidates share the same
data, metrics, latency measurement and compute budget (design, "Protocol").
It reports accuracy, p50 and p95 latency and the process's peak memory, and
appends one JSON line per run to runs/harness/results.jsonl with the git
commit, so each table in the report traces back to an exact run.

The compute budget is a thread cap (design: perception on 2 threads). It is
set before any model library loads, because OpenMP and BLAS read their
thread counts once, at import.

Peak memory is the process's peak resident size. Samples stream from disk one
at a time, so it is mostly the model, not the dataset; run one candidate per
process (one command per run) for clean numbers.
"""

import argparse
import dataclasses
import datetime
import functools
import json
import os
import pathlib
import re
import resource
import subprocess
import sys
import time
from collections.abc import Callable, Iterable, Iterator, Sequence
from typing import Any, Literal

import numpy as np

from minifsd.eval import depth as depth_eval
from minifsd.eval import depth_align
from minifsd.eval import detection as detection_eval
from minifsd.eval import floor as floor_eval

Task = Literal["floor", "depth", "detect"]
RESULTS = pathlib.Path("runs/harness/results.jsonl")
# Read once by OpenMP, Apple Accelerate, OpenBLAS and MKL when they load.
THREAD_ENV_VARS = (
    "OMP_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
)
NYU = pathlib.Path("data/nyuv2")
# The real photos (P5): floor 15 is real-val, floors 14 and 2 real-test,
# which loads only photos the committed manifest vouches for.
REAL = pathlib.Path("data/real/raw")
REAL_MANIFEST = pathlib.Path("docs/real-photo-manifest.json")
FIT_IMAGES = 100  # train images for depth's global scale and shift (V5)
# NYUv2 train images held out for picking models (E2, E3): NYUv2 test stays
# clean for the final numbers. Never trained on, and never in the fit sample.
VAL_IMAGES = 200
# Trained floor models: each in MODELS/<candidate name>, copied from a run's
# best/ folder on Drive, so a v9 model and its v10 retrain sit side by side.
MODELS = pathlib.Path("data/models")
# E1a's ONNX export (ADR 0008), copied from the run's weights/ on Drive.
YOLO_ONNX = pathlib.Path("data/models/detect-yolo26n/best.onnx")
# E6: the picked models as ONNX files in MODELS (onnx_export), FP32 and the
# INT8 versions of E6.1. YOLO's INT8 file sits next to its FP32 one.
FLOOR_ONNX = "floor-dinov2-s-v10.onnx"
FLOOR_INT8 = "floor-dinov2-s-v10-int8.onnx"
FLOOR_DROPS_ONNX = "floor-dinov2-s-v10-drops.onnx"  # S5f: trained with drops
DEPTH_ONNX = "depth-student.onnx"
DEPTH_INT8 = "depth-student-int8.onnx"
YOLO_INT8 = YOLO_ONNX.with_name("best-int8.onnx")
# E1b's ONNX export, copied from the run folder on Drive.
RFDETR_ONNX = pathlib.Path("data/models/detect-rfdetr-nano/rfdetr-nano.onnx")
# E3a: DA3-Small's depth maps, made on Colab (minifsd.train.da3_predict).
DA3_PREDICTIONS = pathlib.Path("data/models/da3-small-predictions.npz")
# E4's HydraNet, a run's best/ folder copied to MODELS/HYDRA_DIR.
HYDRA_DIR = "hydranet"


@dataclasses.dataclass(frozen=True)
class Candidate:
    """A model under test: RGB in, its task's output out.

    A floor mask, relative disparity, or a list of detection.Detection.
    """

    name: str
    task: Task
    predict: Callable[[np.ndarray], Any]
    # False for predictions made elsewhere (E3a: DA3 on Colab), whose
    # latency here would only time a lookup; none is logged for them.
    timed: bool = True


@dataclasses.dataclass(frozen=True)
class Result:
    """One candidate on one dataset."""

    candidate: str
    task: Task
    dataset: str
    n_images: int
    metrics: dict[str, float]
    p50_ms: float
    p95_ms: float
    peak_rss_mb: float
    threads: int


def set_thread_cap(n: int) -> None:
    """Caps every library's thread pool at n threads.

    Call before importing torch or onnxruntime; their pools are sized at
    import. Libraries already loaded (OpenCV, torch) are set directly too.

    Args:
        n: Threads, at least 1.
    """
    for var in THREAD_ENV_VARS:
        os.environ[var] = str(n)
    import cv2

    # OpenCV's macOS backend (GCD) honours only 0 ("no threading", so 1
    # thread); any other value means "all cores". Run it single-threaded so
    # it never exceeds the cap; it only does light work (preprocessing, the
    # classical baseline), so this costs little.
    cv2.setNumThreads(n if n > 1 and _opencv_pool_is_settable() else 0)
    if "torch" in sys.modules:
        sys.modules["torch"].set_num_threads(n)


def _opencv_pool_is_settable() -> bool:
    import cv2

    return (
        re.search(r"Parallel framework:\s+GCD", cv2.getBuildInformation())
        is None
    )


def peak_rss_mb() -> float:
    """The process's peak resident memory so far, in MB."""
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS reports bytes, Linux kilobytes.
    return peak / 2**20 if sys.platform == "darwin" else peak / 2**10


def evaluate(
    candidate: Candidate,
    samples: Iterable[Any],
    dataset: str,
    threads: int,
    fit: Iterable[Any] | None = None,
) -> Result:
    """Runs a candidate over samples and scores it for its task.

    Args:
        candidate: The model.
        samples: Floor samples (rgb, floor, labeled) or depth samples (rgb,
            depth), streamed.
        dataset: The dataset's name, for the record.
        threads: The thread cap in force, for the record.
        fit: Depth only: samples for the global scale and shift (from a
            training split, never the one being scored).

    Returns:
        The result. Floor metrics: iou, iou_bottom_floor. Depth metrics:
        abs_rel and delta1, each with the per-image (oracle) and the global
        fit. Detection metrics: map50 and ap50_<category>.

    Raises:
        ValueError: For a depth candidate without fit samples.
    """
    metrics: dict[str, float]
    if candidate.task == "floor":
        f = floor_eval.evaluate_floor(samples, candidate.predict)
        n, p50, p95 = f.n_images, f.p50_ms, f.p95_ms
        metrics = {
            "iou": f.iou,
            "iou_bottom_floor": f.iou_bottom_floor,
            "precision": f.precision,
            "recall": f.recall,
        }
    elif candidate.task == "detect":
        n, p50, p95, metrics = _evaluate_detect(candidate, samples)
    else:
        if fit is None:
            raise ValueError("a depth candidate needs fit samples")
        global_fit = depth_align.fit_many(
            (candidate.predict(s.rgb), s.depth) for s in fit
        )
        d = depth_eval.evaluate_depth(samples, candidate.predict, global_fit)
        n, p50, p95 = d.n_images, d.p50_ms, d.p95_ms
        metrics = {
            "abs_rel_oracle": d.per_image_fit.abs_rel,
            "delta1_oracle": d.per_image_fit.delta1,
            "abs_rel_global": d.global_fit.abs_rel,
            "delta1_global": d.global_fit.delta1,
            "global_scale": global_fit.scale,
            "global_shift": global_fit.shift,
        }
    if not candidate.timed:
        p50 = p95 = float("nan")
    return Result(
        candidate=candidate.name,
        task=candidate.task,
        dataset=dataset,
        n_images=n,
        metrics=metrics,
        p50_ms=p50,
        p95_ms=p95,
        peak_rss_mb=peak_rss_mb(),
        threads=threads,
    )


def _evaluate_detect(
    candidate: Candidate, samples: Iterable[Any]
) -> tuple[int, float, float, dict[str, float]]:
    """Runs a detector over samples (rgb, truth); mAP and latency."""
    found, truth, times = [], [], []
    for s in samples:
        start = time.perf_counter()
        found.append(candidate.predict(s.rgb))
        times.append(time.perf_counter() - start)
        truth.append(s.truth)
    scores = detection_eval.mean_average_precision(found, truth)
    ms = np.array(times) * 1000
    return (
        len(times),
        float(np.percentile(ms, 50)),
        float(np.percentile(ms, 95)),
        scores,
    )


@dataclasses.dataclass(frozen=True, eq=False)
class CocoSample:
    """One image of a COCO folder, with its boxes as detection ground truth."""

    index: int
    file_name: str
    rgb: np.ndarray  # (H, W, 3) uint8
    truth: list[detection_eval.Truth]


def _load_coco(folder: pathlib.Path, limit: int | None) -> Iterator[CocoSample]:
    """Streams a folder holding coco.json and its images (D8, D10)."""
    import cv2

    coco = json.loads((folder / "coco.json").read_text())
    names = {c["id"]: c["name"] for c in coco["categories"]}
    by_image: dict[int, list[detection_eval.Truth]] = {}
    for a in coco["annotations"]:
        x, y, w, h = a["bbox"]
        by_image.setdefault(a["image_id"], []).append(
            detection_eval.Truth(
                names[a["category_id"]], x, y, w, h, crowd=bool(a["iscrowd"])
            )
        )
    for i, image in enumerate(coco["images"][:limit]):
        bgr = cv2.imread(str(folder / image["file_name"]), cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(folder / image["file_name"])
        yield CocoSample(
            index=i,
            file_name=image["file_name"],
            rgb=cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB),
            truth=by_image.get(image["id"], []),
        )


def git_commit() -> str:
    """The short commit, with -dirty if tracked files have changes."""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        )
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return out.stdout.strip() + ("-dirty" if dirty else "")


def append_result(
    result: Result, path: pathlib.Path = RESULTS, **extra: object
) -> None:
    """Appends the result as one JSON line, with the commit and the time.

    Args:
        result: The result.
        path: The log; created if missing.
        **extra: More settings to record, e.g. device="mps".
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    row = {
        **dataclasses.asdict(result),
        **extra,
        "git_commit": git_commit(),
        "time": datetime.datetime.now().isoformat(timespec="seconds"),
    }
    with path.open("a") as f:
        f.write(json.dumps(row) + "\n")


def _floor_classical(
    device: str, threads: int, input_size: int | None
) -> Candidate:
    del device, threads  # OpenCV only, capped by set_thread_cap
    if input_size is not None:
        raise ValueError("floor-classical runs at full size; no input_size")
    from minifsd.perception import floor_classical

    return Candidate("floor-classical", "floor", floor_classical.floor_mask)


def _depth_anything(
    device: str, threads: int, input_size: int | None
) -> Candidate:
    import torch

    from minifsd.perception import depth_anything

    torch.set_num_threads(threads)
    name = "depth-anything-v2-small"
    if input_size is None:
        input_size = depth_anything.SHORT_SIDE
    else:
        name += f"@{input_size}"  # the log tells sweep runs apart by name
    model = depth_anything.DepthAnything(
        pathlib.Path("data/models/depth-anything-v2-small"),
        device=device,
        short_side=input_size,
    )
    return Candidate(name, "depth", model.predict)


def _floor_segformer(
    device: str, threads: int, input_size: int | None, name: str
) -> Candidate:
    import torch

    from minifsd.perception import floor_segformer

    if input_size is not None:
        raise ValueError(f"{name} runs at 320 x 240; no input_size")
    torch.set_num_threads(threads)
    model = floor_segformer.FloorSegformer(MODELS / name, device=device)
    return Candidate(name, "floor", model.predict)


def _floor_dino(
    device: str, threads: int, input_size: int | None, name: str
) -> Candidate:
    import torch

    from minifsd.perception import floor_dino

    if input_size is not None:
        raise ValueError(f"{name} runs at 322 x 238; no input_size")
    torch.set_num_threads(threads)
    model = floor_dino.FloorDino(MODELS / name, device=device)
    return Candidate(name, "floor", model.predict)


def _check_onnx(name: str, device: str, input_size: int | None) -> None:
    # --device picks torch's device. An ONNX variant's provider is in its
    # name, so the report's tables, keyed by name, keep the variants apart.
    if device != "cpu" or input_size is not None:
        raise ValueError(
            f"{name} runs at its export size with device cpu; "
            "CoreML has its own candidate name"
        )


def _detect_yolo(
    device: str,
    threads: int,
    input_size: int | None,
    name: str = "detect-yolo26n",
    path: pathlib.Path | None = None,
    coreml: bool = False,
) -> Candidate:
    from minifsd.perception import detect_onnx

    _check_onnx(name, device, input_size)
    model = detect_onnx.OnnxDetector(path or YOLO_ONNX, threads, coreml=coreml)
    return Candidate(name, "detect", model.predict)


def sized(file: str, input_size: int) -> str:
    """The file of a floor model exported at a smaller input (E6.5).

    floor-dinov2-s-v10.onnx at a 168 px short side is
    floor-dinov2-s-v10@168.onnx, made with onnx_export's --size.
    """
    stem = file.removesuffix(".onnx")
    return f"{stem}@{input_size}.onnx"


def _onnx_variant(
    device: str,
    threads: int,
    input_size: int | None,
    name: str,
    task: Task,
    file: str,
    coreml: bool,
) -> Candidate:
    from minifsd.perception import onnx_models

    # Only the floor model has sized exports; the graph holds the size, and
    # OnnxFloor reads it from there.
    _check_onnx(name, device, input_size if task != "floor" else None)
    if input_size is not None:
        file, name = sized(file, input_size), f"{name}@{input_size}"
    kind = onnx_models.OnnxFloor if task == "floor" else onnx_models.OnnxDepth
    model = kind(MODELS / file, threads, coreml)
    return Candidate(name, task, model.predict)


def _detect_rfdetr(
    device: str, threads: int, input_size: int | None
) -> Candidate:
    from minifsd.perception import detect_onnx

    if device != "cpu" or input_size is not None:
        raise ValueError(
            "detect-rfdetr-nano runs on the CPU at its export size"
        )
    model = detect_onnx.OnnxDetector(RFDETR_ONNX, threads, kind="detr")
    return Candidate("detect-rfdetr-nano", "detect", model.predict)


def _depth_da3(device: str, threads: int, input_size: int | None) -> Candidate:
    del device, threads  # nothing runs here: predictions are looked up
    if input_size is not None:
        raise ValueError("depth-da3-small was run on Colab at its default size")
    from minifsd.eval import precomputed

    model = precomputed.PrecomputedDepth(DA3_PREDICTIONS)
    return Candidate("depth-da3-small", "depth", model.predict, timed=False)


def _hydra(
    device: str,
    threads: int,
    input_size: int | None,
    name: str,
    heads: tuple[str, ...],
    task: Task,
) -> Candidate:
    import torch

    from minifsd.perception import hydra

    if input_size is not None:
        raise ValueError(f"{name} runs at 322 x 238; no input_size")
    torch.set_num_threads(threads)
    model = hydra.Hydra(MODELS / HYDRA_DIR, device=device)

    def predict(rgb: np.ndarray) -> Any:
        return model.predict(rgb, heads)[task]

    return Candidate(name, task, predict)


def _depth_student(
    device: str, threads: int, input_size: int | None
) -> Candidate:
    import torch

    from minifsd.perception import depth_student

    if input_size is not None:
        raise ValueError("depth-student runs at 160 x 120; no input_size")
    torch.set_num_threads(threads)
    model = depth_student.DepthStudent(MODELS / "depth-student", device=device)
    return Candidate("depth-student", "depth", model.predict)


# E6: (candidate base name, task, FP32 file, INT8 file or None) in MODELS.
# S5f's model has no INT8 export, so it gets no -int8 candidate.
ONNX_MODELS: tuple[tuple[str, Task, str, str | None], ...] = (
    ("floor-dinov2-s-v10", "floor", FLOOR_ONNX, FLOOR_INT8),
    ("floor-dinov2-s-v10-drops", "floor", FLOOR_DROPS_ONNX, None),
    ("depth-student", "depth", DEPTH_ONNX, DEPTH_INT8),
)

# Name -> factory. Factories import their libraries, so the harness loads
# only the one being tested. M3 adds the trained models here.
# Factories take (device, threads, input_size); input_size is the model's
# input short side, or None for its default.
CANDIDATES: dict[str, Callable[[str, int, int | None], Candidate]] = {
    "floor-classical": _floor_classical,
    "depth-anything-v2-small": _depth_anything,
    # E2a and E2b on v9, and E2c's retrains on v10 (D12).
    **{
        name: functools.partial(_floor_segformer, name=name)
        for name in ("floor-segformer-b0", "floor-segformer-b0-v10")
    },
    **{
        name: functools.partial(_floor_dino, name=name)
        for name in ("floor-dinov2-s", "floor-dinov2-s-v10")
    },
    "detect-yolo26n": _detect_yolo,
    "detect-rfdetr-nano": _detect_rfdetr,
    "depth-da3-small": _depth_da3,
    "depth-student": _depth_student,  # E3b
    # E4: one HydraNet scored per task, and hydra-all, which runs every
    # head (returning the floor mask) so its latency is the shared cost.
    "hydra-floor": functools.partial(
        _hydra, name="hydra-floor", heads=("floor",), task="floor"
    ),
    "hydra-depth": functools.partial(
        _hydra, name="hydra-depth", heads=("depth",), task="depth"
    ),
    "hydra-detect": functools.partial(
        _hydra, name="hydra-detect", heads=("detect",), task="detect"
    ),
    "hydra-all": functools.partial(
        _hydra,
        name="hydra-all",
        heads=("floor", "depth", "detect"),
        task="floor",
    ),
    # E6.2: each picked model as ONNX FP32 and INT8 on the CPU, and FP32
    # through CoreML (it has no integer products, and computes in FP16).
    **{
        f"{base}-{variant}": functools.partial(
            _onnx_variant,
            name=f"{base}-{variant}",
            task=task,
            file=int8 if int8 and variant == "int8" else fp32,
            coreml=variant == "coreml",
        )
        for base, task, fp32, int8 in ONNX_MODELS
        for variant in ("onnx", "int8", "coreml")
        if variant != "int8" or int8 is not None
    },
    "detect-yolo26n-int8": functools.partial(
        _detect_yolo, name="detect-yolo26n-int8", path=YOLO_INT8
    ),
    "detect-yolo26n-coreml": functools.partial(
        _detect_yolo, name="detect-yolo26n-coreml", coreml=True
    ),
}


def make_candidate(
    name: str, device: str, threads: int, input_size: int | None = None
) -> Candidate:
    """Builds a registered candidate.

    Args:
        name: A key of CANDIDATES.
        device: "cpu" or "mps".
        threads: The thread cap.
        input_size: The input's short side in pixels, for models that take
            one; it is appended to the name, e.g. "...@266".

    Raises:
        ValueError: For an unknown name, or an input_size the model can't
            take.
    """
    if name not in CANDIDATES:
        raise ValueError(
            f"unknown candidate {name!r}; known: {list(CANDIDATES)}"
        )
    return CANDIDATES[name](device, threads, input_size)


def nyuv2_indices(name: str, splits: dict[str, list[int]]) -> list[int]:
    """The NYUv2 images a dataset name stands for.

    Args:
        name: "nyuv2-train" or "nyuv2-test", the official splits;
            "nyuv2-fit", the fixed sample of FIT_IMAGES train images for
            depth's global scale and shift (V5); or "nyuv2-val", VAL_IMAGES
            other train images for picking models; or "nyuv2-teach", the
            train images in neither, which E3b learns from with the
            teacher's labels.
        splits: From nyuv2.load_split.

    Raises:
        ValueError: For any other name.
    """
    if name in ("nyuv2-train", "nyuv2-test"):
        return list(splits[name.removeprefix("nyuv2-")])
    if name not in ("nyuv2-fit", "nyuv2-val", "nyuv2-teach"):
        raise ValueError(f"unknown dataset {name!r}")
    rng = np.random.default_rng(0)  # the same fit sample as V5
    fit = sorted(
        int(i) for i in rng.choice(splits["train"], FIT_IMAGES, replace=False)
    )
    if name == "nyuv2-fit":
        return fit
    rest = sorted(set(splits["train"]) - set(fit))
    rng = np.random.default_rng(1)
    val = sorted(int(i) for i in rng.choice(rest, VAL_IMAGES, replace=False))
    if name == "nyuv2-val":
        return val
    return sorted(set(rest) - set(val))  # nyuv2-teach


def load_dataset(name: str, limit: int | None = None) -> Iterator[Any]:
    """Streams a dataset's samples.

    Names: "nyuv2-train", "nyuv2-test", "nyuv2-fit" and "nyuv2-val" (see
    nyuv2_indices; all with the Eigen crop),
    "sim:<folder>" for a data engine split such as sim:data/sim/v7/val, and
    "coco:<folder>" for a folder with coco.json (detection), such as
    coco:data/sim/v9/val or coco:data/coco-people/val, and "real-val" and
    "real-test" for the real photos (minifsd.data.real). "real-test:14"
    scores one test floor.

    Raises:
        ValueError: For an unknown name.
    """
    kind, _, floor = name.partition(":")
    if kind in ("real-val", "real-test"):
        from minifsd.data import real

        manifest = REAL_MANIFEST if REAL_MANIFEST.exists() else None
        yield from real.load(
            REAL, kind[5:], manifest, limit=limit, floor=floor or None
        )
        return
    if name.startswith("coco:"):
        yield from _load_coco(pathlib.Path(name[5:]), limit)
        return
    if name.startswith("sim:"):
        from minifsd.data import datagen

        frames = datagen.read_frames(pathlib.Path(name[4:]))
        for i, frame in enumerate(frames):
            if limit is not None and i >= limit:
                return
            yield frame
        return
    if not name.startswith("nyuv2-"):
        raise ValueError(f"unknown dataset {name!r}")
    from minifsd.data import nyuv2

    indices = nyuv2_indices(name, nyuv2.load_split(NYU / "splits.mat"))
    with nyuv2.NyuV2(NYU / "nyu_depth_v2_labeled.mat") as data:
        for i in indices[:limit]:
            yield nyuv2.crop(data[i])


def main(argv: Sequence[str] | None = None) -> None:
    """Scores one candidate on one dataset and logs the result."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--candidate", required=True, choices=list(CANDIDATES))
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--device", default="cpu", choices=["cpu", "mps"])
    parser.add_argument("--limit", type=int, help="score only the first N")
    parser.add_argument(
        "--input-size",
        type=int,
        help="model input short side in px (a multiple of 14 for ViTs)",
    )
    parser.add_argument(
        "--fit",
        default="nyuv2-fit",
        help="depth only: dataset for the global scale and shift",
    )
    parser.add_argument("--out", type=pathlib.Path, default=RESULTS)
    args = parser.parse_args(argv)

    set_thread_cap(args.threads)  # before any model library loads
    candidate = make_candidate(
        args.candidate, args.device, args.threads, args.input_size
    )
    if candidate.timed:  # nothing to warm up in a lookup
        candidate.predict(np.zeros((240, 320, 3), np.uint8))
    fit = load_dataset(args.fit) if candidate.task == "depth" else None
    result = evaluate(
        candidate,
        load_dataset(args.dataset, args.limit),
        args.dataset,
        args.threads,
        fit,
    )
    append_result(
        result,
        args.out,
        device=args.device,
        fit=args.fit,
        input_size=args.input_size,
    )

    print(f"{result.candidate} on {result.dataset} ({result.n_images} images)")
    for key, value in result.metrics.items():
        print(f"  {key:18s} {value:.4g}")
    print(
        f"  latency p50/p95    {result.p50_ms:.1f} / {result.p95_ms:.1f} ms "
        f"({args.device}, {args.threads} threads)"
    )
    print(f"  peak memory        {result.peak_rss_mb:.0f} MB")
    print(f"  logged to          {args.out}")


if __name__ == "__main__":
    main()
