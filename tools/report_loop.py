"""Prints the report's closed-loop tables from the overnight results.

    pixi run python tools/report_loop.py

Safety monitor: the three runs pooled (s3.jsonl, s3-r2.jsonl, s3-r3.jsonl), each
run's rows on its own to show the spread, and the paired sign test on bumps over
all three. Perception faults (f2.jsonl): one row per fault and monitor setting,
and the paired test on bumps per fault. Drops (s5.jsonl): all missions and the
exposed ones, and the paired test on falls; the same for the rerun with the
floor model trained with openings (s5-drops.jsonl). Files not there yet are
skipped. The LaTeX rows go into the report's tables as they are.

    pixi run python tools/report_loop.py --plot-s3 docs/report/figures/s3.pdf

also draws the safety-monitor runs' bumps per mission without and with the
monitor, one line per run and one for the three pooled.
"""

import argparse
import pathlib
import statistics
from collections.abc import Callable, Sequence

from minifsd.eval import closed_loop, report
from minifsd.world import floor_plan

LOOP = pathlib.Path("runs/closed_loop")
S3_RUNS = ("s3.jsonl", "s3-r2.jsonl", "s3-r3.jsonl")
ROOMS_PER_SIDE = 4  # as tools/closed_loop.py


def _load(name: str) -> list[closed_loop.Mission]:
    path = LOOP / name
    return closed_loop.load(path) if path.exists() else []


def _rows(missions: Sequence[closed_loop.Mission], name: str) -> None:
    rows = closed_loop.summarize(missions)
    for line in closed_loop.latex(rows, [name] * len(rows)):
        print(line)


def _test(
    runs: Sequence[Sequence[closed_loop.Mission]],
    score: Callable[[closed_loop.Mission], float],
    what: str,
) -> None:
    pairs = [closed_loop.paired(run, score) for run in runs]
    better = sum(p.better for p in pairs)
    worse = sum(p.worse for p in pairs)
    ties = sum(p.ties for p in pairs)
    p = closed_loop.sign_test(better, worse)
    print(
        f"% {what}, monitor on vs off: better {better}, worse {worse}, "
        f"same {ties}; sign test p = {p:.3f}"
    )


def s3() -> None:
    """The three safety-monitor runs: pooled, one by one, and paired."""
    named = [(name, _load(name)) for name in S3_RUNS]
    named = [(name, run) for name, run in named if run]
    if not named:
        return
    runs = [run for _, run in named]
    print(f"% safety monitor, {len(runs)} run(s) pooled")
    _rows([m for run in runs for m in run], "CoreML, 53\\,ms")
    for name, run in named:
        print(f"% {name}")
        _rows(run, "CoreML, 53\\,ms")
    _test(runs, lambda m: m.collisions, "bumps")


def _bumps(missions: Sequence[closed_loop.Mission]) -> tuple[float, float]:
    """Mean bumps per mission without the monitor, then with it."""
    return (
        statistics.fmean(m.collisions for m in missions if not m.monitor),
        statistics.fmean(m.collisions for m in missions if m.monitor),
    )


def plot_s3(path: pathlib.Path) -> None:
    """Draws each monitor run's bumps per mission, off and on, and the pool."""
    runs = [_load(name) for name in S3_RUNS]
    runs = [run for run in runs if run]
    series = {f"run {i}": _bumps(run) for i, run in enumerate(runs, 1)}
    series["pooled"] = _bumps([m for run in runs for m in run])
    fig = report.plot_paired(
        series,
        ("monitor off", "monitor on"),
        "bumps per mission",
        emphasis="pooled",
    )
    fig.savefig(path)
    print(f"wrote {path}")


def f2() -> None:
    """One row per fault and setting, then each fault's paired test."""
    missions = _load("f2.jsonl")
    if not missions:
        return
    print("% perception faults")
    for fault in dict.fromkeys(m.fault for m in missions):
        mine = [m for m in missions if m.fault == fault]
        _rows(mine, fault)
        _test([mine], lambda m: m.collisions, f"{fault}, bumps")


def s5(name: str = "s5.jsonl", what: str = "floor openings") -> None:
    """All missions and the exposed ones, then the paired test on falls."""
    missions = _load(name)
    if not missions:
        return
    plans = {
        seed: floor_plan.generate_floor_plan(seed, ROOMS_PER_SIDE)
        for seed in {m.seed for m in missions}
    }
    exposed = [m for m in missions if closed_loop.is_exposed(m, plans[m.seed])]
    print(f"% {what}: {len(exposed)} of {len(missions)} missions exposed")
    _rows(missions, "all")
    _rows(exposed, "exposed")
    _test([missions], lambda m: m.falls, "falls")
    _test([exposed], lambda m: m.falls, "falls, exposed only")


def main() -> None:
    """Prints every table whose results exist."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--plot-s3",
        type=pathlib.Path,
        help="also draw the safety-monitor bump chart here",
    )
    args = parser.parse_args()
    s3()
    f2()
    s5()
    s5("s5-drops.jsonl", "floor openings, floor model trained with openings")
    if args.plot_s3:
        plot_s3(args.plot_s3)


if __name__ == "__main__":
    main()
