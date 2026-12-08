"""Tests for minifsd.eval.closed_loop: counting bumps and the results table."""

import pathlib

import pytest
from hypothesis import given
from hypothesis import strategies as st

from minifsd.eval import closed_loop
from minifsd.world import drops, floor_plan, scene


def test_one_long_bump_is_one_collision() -> None:
    bumps = closed_loop.Bumps()
    for contacts in (0, 0, 2, 3, 3, 1, 0, 0):
        bumps.update(contacts)
    assert bumps.total == 1


def test_each_new_touch_after_a_gap_counts_again() -> None:
    bumps = closed_loop.Bumps()
    for contacts in (1, 0, 1, 1, 0, 0, 4):
        bumps.update(contacts)
    assert bumps.total == 3


@given(st.lists(st.integers(0, 5), max_size=60))
def test_bumps_are_the_starts_of_runs_of_contact(contacts: list[int]) -> None:
    bumps = closed_loop.Bumps()
    for c in contacts:
        bumps.update(c)
    touching = [c > 0 for c in contacts]
    starts = sum(
        1
        for i, now in enumerate(touching)
        if now and (i == 0 or not touching[i - 1])
    )
    assert bumps.total == starts


def _record(
    condition: str, outcome: str, seconds: float, collisions: int
) -> closed_loop.Mission:
    return closed_loop.Mission(condition, 0, 101, outcome, seconds, collisions)


RECORDS = [
    _record("truth", "succeeded", 30.0, 0),
    _record("truth", "succeeded", 40.0, 0),
    _record("truth", "succeeded", 50.0, 1),
    _record("truth", "failed", 12.0, 0),
    _record("model", "succeeded", 45.0, 2),
    _record("model", "timeout", 120.0, 1),
]


def test_the_table_has_one_row_per_condition() -> None:
    rows = {r.condition: r for r in closed_loop.summarize(RECORDS)}
    truth, model = rows["truth"], rows["model"]
    assert (truth.missions, model.missions) == (4, 2)
    assert truth.success_rate == pytest.approx(0.75)
    # Succeeded without touching anything.
    assert truth.clean_success_rate == pytest.approx(0.5)
    assert truth.median_seconds == pytest.approx(40.0)  # successes only
    assert truth.collisions_per_mission == pytest.approx(0.25)
    assert model.success_rate == pytest.approx(0.5)
    assert model.clean_success_rate == 0.0
    assert model.collisions_per_mission == pytest.approx(1.5)


def test_a_condition_with_no_success_has_no_median_time() -> None:
    (row,) = closed_loop.summarize([_record("model", "timeout", 120.0, 0)])
    assert row.median_seconds is None


def test_records_round_trip_through_jsonl(tmp_path: pathlib.Path) -> None:
    path = tmp_path / "results.jsonl"
    for r in RECORDS:
        closed_loop.append(r, path)
    assert closed_loop.load(path) == RECORDS


def test_rooms_are_distinct_from_the_plan_and_the_same_each_time() -> None:
    plan = floor_plan.generate_floor_plan(3)
    rooms = closed_loop.pick_rooms(plan, 4, seed=3)
    assert len(set(rooms)) == 4
    assert set(rooms) <= {r.number for r in plan.rooms}
    assert closed_loop.pick_rooms(plan, 4, seed=3) == rooms


def test_the_markdown_table_has_a_line_per_condition() -> None:
    text = closed_loop.markdown(closed_loop.summarize(RECORDS))
    lines = text.strip().splitlines()
    assert lines[0].startswith("| Condition")
    assert len(lines) == 2 + 2  # header, rule, truth, model
    assert "| truth | 4 | 75% | 50% | 40 | 0.25 |" in lines
    assert "| model | 2 | 50% | 0% | 45 | 1.50 |" in lines


def _monitored(
    outcome: str, collisions: int, stops: int
) -> closed_loop.Mission:
    return closed_loop.Mission(
        "model", 0, 101, outcome, 50.0, collisions, monitor=True, stops=stops
    )


S3_RECORDS = [
    _record("model", "succeeded", 45.0, 2),
    _record("model", "timeout", 120.0, 1),
    _monitored("succeeded", 0, 3),
    _monitored("failed", 0, 5),
]


def test_records_from_before_the_monitor_still_load(
    tmp_path: pathlib.Path,
) -> None:
    # The first runs' results.jsonl has no monitor or stops fields.
    path = tmp_path / "results.jsonl"
    path.write_text(
        '{"condition": "model", "seed": 0, "room": 101, "outcome": '
        '"succeeded", "seconds": 45.0, "collisions": 2}\n'
    )
    (mission,) = closed_loop.load(path)
    assert (mission.monitor, mission.stops) == (False, 0)


def test_with_and_without_the_monitor_are_separate_rows() -> None:
    rows = {
        (r.condition, r.monitor): r for r in closed_loop.summarize(S3_RECORDS)
    }
    plain, guarded = rows[("model", False)], rows[("model", True)]
    assert (plain.missions, guarded.missions) == (2, 2)
    assert plain.stops_per_mission is None  # no monitor, nothing to count
    assert guarded.stops_per_mission == pytest.approx(4.0)
    assert guarded.collisions_per_mission == 0.0


def test_the_table_shows_stops_only_when_the_monitor_ran() -> None:
    lines = closed_loop.markdown(closed_loop.summarize(S3_RECORDS)).splitlines()
    assert lines[0].endswith("| Stops / mission |")
    assert "| model | 2 | 50% | 0% | 45 | 1.50 | -- |" in lines
    assert "| model + monitor | 2 | 50% | 50% | 50 | 0.00 | 4.00 |" in lines


@pytest.mark.parametrize(
    ("lines", "outcome"),
    [
        (["accepted: room 105"], None),  # still driving
        (["accepted: room 105", "succeeded: room 105"], "succeeded"),
        (["failed: room 105 (status 6)"], "failed"),
        (["rejected: Nav2 is not running yet"], "failed"),
        # The goal this one replaced reports its own end: not ours.
        (["accepted: room 105", "failed: room 106 (status 6)"], None),
        (["failed: room 1050 (status 6)"], None),  # a different room
    ],
)
def test_only_the_current_rooms_status_ends_a_mission(
    lines: list[str], outcome: str | None
) -> None:
    assert closed_loop.outcome_of(lines, 105) == outcome


def _faulted(fault: str, outcome: str, collisions: int) -> closed_loop.Mission:
    return closed_loop.Mission(
        condition="model",
        seed=0,
        room=101,
        outcome=outcome,
        seconds=60.0,
        collisions=collisions,
        monitor=True,
        stops=1,
        fault=fault,
    )


def test_records_from_before_faults_load_with_no_fault(
    tmp_path: pathlib.Path,
) -> None:
    # The monitor runs' records have monitor and stops but no fault field.
    path = tmp_path / "s3.jsonl"
    path.write_text(
        '{"condition": "model", "seed": 0, "room": 101, "outcome": '
        '"succeeded", "seconds": 45.0, "collisions": 0, "monitor": true, '
        '"stops": 2}\n'
    )
    (mission,) = closed_loop.load(path)
    assert mission.fault == "none"


def test_each_fault_is_its_own_row() -> None:
    records = [
        _faulted("blackout", "failed", 0),
        _faulted("blackout", "failed", 0),
        _faulted("delay", "succeeded", 3),
    ]
    rows = {r.fault: r for r in closed_loop.summarize(records)}
    assert set(rows) == {"blackout", "delay"}
    assert rows["blackout"].missions == 2
    assert rows["delay"].collisions_per_mission == 3.0


def test_the_table_names_the_fault() -> None:
    rows = closed_loop.summarize([_faulted("drop", "succeeded", 0)])
    assert "| model + monitor, drop | 1 |" in closed_loop.markdown(rows)


def test_a_fall_record_round_trips(tmp_path: pathlib.Path) -> None:
    fell = closed_loop.Mission(
        "model", 0, 101, "fell", 30.0, 0, monitor=False, falls=1
    )
    path = tmp_path / "s5.jsonl"
    closed_loop.append(fell, path)
    assert closed_loop.load(path) == [fell]


def test_records_from_before_drops_load_with_no_falls(
    tmp_path: pathlib.Path,
) -> None:
    # The fault runs' records have a fault but no falls field.
    path = tmp_path / "f2.jsonl"
    path.write_text(
        '{"condition": "model", "seed": 0, "room": 101, "outcome": '
        '"timeout", "seconds": 120.0, "collisions": 0, "monitor": true, '
        '"stops": 4, "fault": "blackout"}\n'
    )
    (mission,) = closed_loop.load(path)
    assert mission.falls == 0


def test_a_fall_is_an_outcome_and_counts_per_mission() -> None:
    assert "fell" in closed_loop.OUTCOMES
    records = [
        closed_loop.Mission("model", 0, 101, "fell", 30.0, 0, falls=1),
        closed_loop.Mission("model", 0, 102, "succeeded", 40.0, 0),
    ]
    (row,) = closed_loop.summarize(records)
    assert row.falls_per_mission == 0.5
    assert row.success_rate == 0.5


def test_the_table_shows_falls_only_when_some_row_has_one() -> None:
    calm = [closed_loop.Mission("model", 0, 101, "succeeded", 40.0, 0)]
    assert "Falls" not in closed_loop.markdown(closed_loop.summarize(calm))
    fell = [closed_loop.Mission("model", 0, 101, "fell", 30.0, 0, falls=1)]
    table = closed_loop.markdown(closed_loop.summarize(calm + fell))
    assert "Falls / mission |" in table
    assert table.splitlines()[2].endswith("| 0.50 |")


def test_a_record_with_a_start_and_drops_round_trips(
    tmp_path: pathlib.Path,
) -> None:
    mission = closed_loop.Mission(
        "model",
        0,
        101,
        "fell",
        30.0,
        0,
        falls=1,
        drops=2,
        start_x=1.0,
        start_y=0.0,
    )
    path = tmp_path / "s5.jsonl"
    closed_loop.append(mission, path)
    assert closed_loop.load(path) == [mission]


def test_records_from_before_s5_load_with_no_start_or_drops(
    tmp_path: pathlib.Path,
) -> None:
    path = tmp_path / "s3.jsonl"
    path.write_text(
        '{"condition": "model", "seed": 0, "room": 101, "outcome": '
        '"succeeded", "seconds": 45.0, "collisions": 0}\n'
    )
    (mission,) = closed_loop.load(path)
    assert (mission.drops, mission.start_x, mission.start_y) == (0, None, None)


def test_exposure_comes_from_the_seeds_openings() -> None:
    plan = floor_plan.generate_floor_plan(0, rooms_per_side=4)
    holes = scene.populate(plan, 0, clutter=0, people=0, drops=2).openings
    assert holes
    for room in plan.rooms:
        mission = closed_loop.Mission(
            "model",
            0,
            room.number,
            "succeeded",
            40.0,
            0,
            drops=2,
            start_x=plan.spawn.x,
            start_y=plan.spawn.y,
        )
        expected = drops.exposed(holes, plan.spawn.x, room.goal.x)
        assert closed_loop.is_exposed(mission, plan) is expected


def test_exposure_is_unknown_without_a_start_and_false_without_drops() -> None:
    plan = floor_plan.generate_floor_plan(0, rooms_per_side=4)
    room = plan.rooms[-1].number
    old = closed_loop.Mission("model", 0, room, "succeeded", 40.0, 0, drops=2)
    assert closed_loop.is_exposed(old, plan) is None
    calm = closed_loop.Mission(
        "model", 0, room, "succeeded", 40.0, 0, start_x=1.0, start_y=0.0
    )
    assert closed_loop.is_exposed(calm, plan) is False


# Results for the report: paired comparisons and LaTeX rows.
def _run(
    room: int,
    monitor: bool,
    collisions: int,
    outcome: str = "succeeded",
    **kw: object,
) -> closed_loop.Mission:
    return closed_loop.Mission(
        "model",
        0,
        room,
        outcome,
        40.0,
        collisions,
        monitor=monitor,
        **kw,  # type: ignore[arg-type]
    )


def test_the_sign_test_matches_s3s_hand_count() -> None:
    # 9 missions better with the monitor, 2 worse: p = 2 * 67 / 2048.
    assert closed_loop.sign_test(9, 2) == pytest.approx(134 / 2048)
    assert closed_loop.sign_test(0, 0) == 1.0


@given(st.integers(0, 40), st.integers(0, 40))
def test_the_sign_test_is_a_symmetric_probability(a: int, b: int) -> None:
    p = closed_loop.sign_test(a, b)
    assert 0.0 < p <= 1.0
    assert p == closed_loop.sign_test(b, a)


def test_pairs_count_where_the_monitor_did_better_worse_or_the_same() -> None:
    missions = [
        _run(101, False, 3),
        _run(101, True, 1),  # better
        _run(102, False, 0),
        _run(102, True, 2),  # worse
        _run(103, False, 1),
        _run(103, True, 1),  # tie
        _run(104, False, 5),  # no partner: the run was cut short
    ]
    pairs = closed_loop.paired(missions, score=lambda m: m.collisions)
    assert pairs == closed_loop.Pairs(better=1, worse=1, ties=1)


def test_pairs_keep_faults_apart() -> None:
    missions = [
        _run(101, False, 3, fault="blackout"),
        _run(101, True, 1, fault="delay 0.8 s"),
    ]
    assert closed_loop.paired(missions, lambda m: m.collisions) == (
        closed_loop.Pairs(0, 0, 0)
    )


def test_a_mission_run_twice_in_one_file_is_refused() -> None:
    twice = [_run(101, False, 3), _run(101, False, 1), _run(101, True, 0)]
    with pytest.raises(ValueError, match="101"):
        closed_loop.paired(twice, lambda m: m.collisions)


def test_latex_rows_read_like_the_monitor_table() -> None:
    rows = closed_loop.summarize(
        [_run(101, True, 2, stops=3), _run(102, True, 0, stops=1)]
    )
    (line,) = closed_loop.latex(rows, names=["CoreML, 52\\,ms"])
    assert line == "CoreML, 52\\,ms & on & 2/2 & 1/2 & 40 & 1.00 & 2.00 \\\\"


def test_latex_rows_add_falls_when_any_row_has_one() -> None:
    rows = closed_loop.summarize(
        [_run(101, False, 0), _run(102, False, 0, falls=1, outcome="fell")]
    )
    (line,) = closed_loop.latex(rows, names=["exposed"])
    assert line == "exposed & off & 1/2 & 1/2 & 40 & 0.00 & -- & 0.50 \\\\"
