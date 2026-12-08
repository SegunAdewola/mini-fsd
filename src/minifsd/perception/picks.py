"""The models the robot runs, and how (E6.6).

Variants of the same three models (floor, depth, boxes):

    picked        E6's picks at 2 threads (E6.3, E6.5): CoreML for all
                  three, the floor model at a 196 px short side, run at the
                  same time.
    picked-drops  picked, with the floor model retrained with openings
                  (S5f). An ablation for S5c only; picked stays the pick.
    fp32          M4.8's closed loop: FP32 on the CPU, the floor model at
                  full size, one after another.

perception_node and minifsd.eval.stack both build their Pipeline here, so the
robot and the timings run the same thing.
"""

import dataclasses
import pathlib

from minifsd.eval import depth_align
from minifsd.perception import detect_onnx, onnx_models, pipeline

# Files under the models folder: the T5 picks, exported in M4.4 and E6.5.
FLOOR_MODEL = "floor-dinov2-s-v10.onnx"
FLOOR_196 = "floor-dinov2-s-v10@196.onnx"
FLOOR_DROPS_196 = "floor-dinov2-s-v10-drops@196.onnx"  # S5f
DEPTH_MODEL = "depth-student.onnx"
DETECT_MODEL = "detect-yolo26n/best.onnx"
# CoreML's compiled models, so a second start takes about 20 s, not about 3
# minutes (onnx_models.coreml_cache).
COREML_CACHE = ".coreml-cache"
# The student's global fit on 300 v10 train frames (M4.6), for frames with
# too little floor in view: 1 / depth = 0.172 d + 0.543.
FALLBACK = depth_align.Fit(0.172, 0.543)


@dataclasses.dataclass(frozen=True)
class Variant:
    """How the three models run."""

    floor_file: str
    coreml: bool
    parallel: bool


VARIANTS = {
    "picked": Variant(FLOOR_196, coreml=True, parallel=True),
    "picked-drops": Variant(FLOOR_DROPS_196, coreml=True, parallel=True),
    "fp32": Variant(FLOOR_MODEL, coreml=False, parallel=False),
}


def variant(name: str, parallel: bool | None = None) -> Variant:
    """A variant by name, with its order overridden if parallel is given.

    Raises:
        ValueError: For an unknown name.
    """
    if name not in VARIANTS:
        raise ValueError(
            f"variant must be one of {tuple(VARIANTS)}, got {name!r}"
        )
    found = VARIANTS[name]
    if parallel is None:
        return found
    return dataclasses.replace(found, parallel=parallel)


def files(name: str) -> list[str]:
    """The model files a variant loads, relative to the models folder."""
    return [variant(name).floor_file, DEPTH_MODEL, DETECT_MODEL]


def models(
    folder: pathlib.Path, name: str, threads: int
) -> tuple[pipeline.Floor, pipeline.Depth, pipeline.Detect]:
    """Loads the variant's three models as functions of an RGB image.

    Args:
        folder: The folder holding the exported models.
        name: A key of VARIANTS.
        threads: ONNX Runtime's CPU thread cap per model (ADR 0009).

    Returns:
        (floor, depth, detect), as Pipeline takes them. The demo (M6.2)
        uses them on their own, since a phone photo has no known camera
        height for the pipeline's metric depth.

    Raises:
        ValueError: For an unknown variant.
    """
    v = variant(name)
    cache = folder / COREML_CACHE
    return (
        onnx_models.OnnxFloor(
            folder / v.floor_file, threads, v.coreml, cache
        ).predict,
        onnx_models.OnnxDepth(
            folder / DEPTH_MODEL, threads, v.coreml, cache
        ).predict,
        detect_onnx.OnnxDetector(
            folder / DETECT_MODEL, threads, coreml=v.coreml, cache=cache
        ).predict,
    )


def build(
    models_dir: pathlib.Path,
    name: str,
    threads: int,
    parallel: bool | None = None,
) -> pipeline.Pipeline:
    """Loads the variant's three models into a Pipeline.

    Args:
        models_dir: The folder holding the exported models.
        name: A key of VARIANTS.
        threads: ONNX Runtime's CPU thread cap per model (ADR 0009).
        parallel: Overrides the variant's order (E6.6 times both).

    Raises:
        ValueError: For an unknown variant.
    """
    v = variant(name, parallel)
    floor, depth, detect = models(models_dir, name, threads)
    return pipeline.Pipeline(
        floor=floor,
        depth=depth,
        detect=detect,
        fallback=FALLBACK,
        parallel=v.parallel,
    )
