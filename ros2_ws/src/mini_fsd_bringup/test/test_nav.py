"""Checks nav.launch.py and the Nav2 parameters against the robot model.

Driving to a goal is a hand test (R8 in the plan). These checks catch the
mistakes that are easy to make and slow to find in RViz: a node missing from
the launch, a map that doesn't match the sim's seed, or Nav2 limits that
disagree with the robot in mjcf.py.
"""

import importlib.util
import pathlib

import launch
import launch.actions
import launch.utilities
import launch_ros.actions
import pytest
import yaml
from ament_index_python.packages import get_package_share_directory

from minifsd.world import floor_plan, mjcf, occupancy

SHARE = pathlib.Path(get_package_share_directory("mini_fsd_bringup"))
NAV2_NODES = [
    "map_server",
    "planner_server",
    "controller_server",
    "behavior_server",
    "bt_navigator",
]


def _module():  # the nav.launch.py module
    path = SHARE / "launch" / "nav.launch.py"
    spec = importlib.util.spec_from_file_location("nav_launch", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _description() -> launch.LaunchDescription:
    return _module().generate_launch_description()


def _nodes(
    seed: str = "0", monitor: str = "false"
) -> list[launch_ros.actions.Node]:
    # Nodes built at launch time (inside an OpaqueFunction) need a context
    # that holds the launch arguments.
    context = launch.LaunchContext()
    context.launch_configurations.update(
        {
            "seed": seed,
            "rooms_per_side": "2",
            "rviz": "false",
            "monitor": monitor,
        }
    )
    nodes = []
    for entity in _description().entities:
        if isinstance(entity, launch_ros.actions.Node):
            nodes.append(entity)
        elif isinstance(entity, launch.actions.OpaqueFunction):
            nodes += [
                e
                for e in entity.execute(context) or []
                if isinstance(e, launch_ros.actions.Node)
            ]
    return nodes


def _params() -> dict:
    parsed: dict = yaml.safe_load((SHARE / "config" / "nav2.yaml").read_text())
    return parsed


def test_starts_the_nav2_servers_and_their_lifecycle_manager() -> None:
    executables = {n.node_executable for n in _nodes()}
    assert set(NAV2_NODES) <= executables
    assert "lifecycle_manager" in executables


def test_starts_the_mission_node() -> None:
    names = [(n.node_package, n.node_executable) for n in _nodes()]
    assert ("mini_fsd_mission", "mission_node") in names


def test_map_is_the_sims_floor_plan() -> None:
    yaml_path = _module().write_map(seed=7, rooms_per_side=2)
    assert yaml_path.name == "seed_7.yaml"
    pgm = yaml_path.with_suffix(".pgm").read_bytes()
    expected = occupancy.to_image(
        occupancy.from_floor_plan(
            floor_plan.generate_floor_plan(7, rooms_per_side=2)
        )
    )
    assert pgm.endswith(expected.tobytes())


def test_map_to_odom_is_a_static_identity() -> None:
    # ADR 0004: the sim's odom is the true pose, so map and odom coincide.
    (tf,) = [
        n for n in _nodes() if n.node_executable == "static_transform_publisher"
    ]
    assert tf.node_package == "tf2_ros"
    args = list(tf._Node__arguments)  # launch_ros keeps them private
    # With no --x/--yaw arguments, the transform is the identity.
    assert args == ["--frame-id", "map", "--child-frame-id", "odom"]


@pytest.mark.parametrize("costmap", ["local_costmap", "global_costmap"])
def test_costmaps_use_the_robot_radius(costmap: str) -> None:
    p = _params()[costmap][costmap]["ros__parameters"]
    assert p["robot_radius"] == pytest.approx(mjcf.ROBOT_RADIUS)
    assert p["robot_base_frame"] == "base_link"


def test_controller_stays_inside_the_sims_limits() -> None:
    p = _params()["controller_server"]["ros__parameters"]["FollowPath"]
    assert p["plugin"] == "nav2_mppi_controller::MPPIController"
    assert p["motion_model"] == "DiffDrive"
    assert abs(p["vx_max"]) <= mjcf.MAX_SPEED
    assert abs(p["vx_min"]) <= mjcf.MAX_SPEED
    assert p["wz_max"] <= mjcf.MAX_TURN


def test_planner_is_smac_2d() -> None:
    p = _params()["planner_server"]["ros__parameters"]["GridBased"]
    assert p["plugin"] == "nav2_smac_planner::SmacPlanner2D"


def test_cmd_vel_is_unstamped() -> None:
    # sim_node subscribes to geometry_msgs/Twist.
    for server in ("controller_server", "behavior_server"):
        p = _params()[server]["ros__parameters"]
        assert p["enable_stamped_cmd_vel"] is False


def test_starts_the_perception_node() -> None:
    names = [(n.node_package, n.node_executable) for n in _nodes()]
    assert ("mini_fsd_perception", "perception_node") in names


@pytest.mark.parametrize("costmap", ["local_costmap", "global_costmap"])
def test_costmaps_mark_the_camera_obstacles(costmap: str) -> None:
    # Both: the local one so MPPI won't drive into a box, the global one so
    # the planner replans around it. With the local one only, the robot
    # stalled in front of a box its global path ran through (2026-11-24).
    p = _params()[costmap][costmap]["ros__parameters"]
    # Order matters: static first, inflation last so it inflates both.
    assert p["plugins"] == ["static_layer", "obstacle_layer", "inflation_layer"]
    layer = p["obstacle_layer"]
    assert layer["plugin"] == "nav2_costmap_2d::ObstacleLayer"
    (source,) = layer["observation_sources"].split()
    obs = layer[source]
    assert obs["topic"] == "/camera/obstacles"
    assert obs["data_type"] == "PointCloud2"
    assert obs["marking"] is True and obs["clearing"] is True


def test_bt_waits_long_enough_for_a_busy_controller() -> None:
    # With sim, rendering, MPPI and perception on one 8 GB laptop, the
    # default 20 ms wait for the controller to accept a new path aborted
    # goals the robot was about to reach (R10 log, 2026-11-24).
    p = _params()["bt_navigator"]["ros__parameters"]
    assert p["default_server_timeout"] >= 200  # milliseconds


def test_nav_launch_adds_clutter_by_default() -> None:
    args = {
        e.name: e.default_value
        for e in _description().entities
        if isinstance(e, launch.actions.DeclareLaunchArgument)
    }
    assert "clutter" in args
    (default,) = args["clutter"]  # a list of substitutions
    assert int(default.perform(launch.LaunchContext())) > 0


def test_nav_launch_has_no_drops_unless_asked() -> None:
    # S4b: openings change the world, so runs from before S4 keep theirs.
    args = {
        e.name: e.default_value
        for e in _description().entities
        if isinstance(e, launch.actions.DeclareLaunchArgument)
    }
    (default,) = args["drops"]
    assert int(default.perform(launch.LaunchContext())) == 0


def _cmd_vel(node: launch_ros.actions.Node) -> str:
    """Where the node publishes cmd_vel (launch_ros keeps remaps private).

    Each remap is stored as two tuples of substitutions, so both sides are
    performed before comparing.
    """
    context = launch.LaunchContext()
    remaps = {
        launch.utilities.perform_substitutions(context, list(src)): (
            launch.utilities.perform_substitutions(context, list(dst))
        )
        for src, dst in node._Node__remappings or []  # noqa: SLF001
    }
    return remaps.get("cmd_vel", "cmd_vel")


def test_without_the_monitor_nav2_drives_the_sim_directly() -> None:
    nodes = {n.node_executable: n for n in _nodes(monitor="false")}
    assert "safety_monitor" not in nodes
    for server in ("controller_server", "behavior_server"):
        assert _cmd_vel(nodes[server]) == "cmd_vel"


def test_with_the_monitor_nav2_drives_through_it() -> None:
    # S2: the behaviors too, since drive_on_heading moves forward.
    nodes = {n.node_executable: n for n in _nodes(monitor="true")}
    assert nodes["safety_monitor"].node_package == "mini_fsd_safety"
    for server in ("controller_server", "behavior_server"):
        assert _cmd_vel(nodes[server]) == "cmd_vel_nav"


def test_the_monitor_is_off_by_default() -> None:
    # M4.8's runs and S3's runs without it keep their wiring.
    args = {
        e.name: e.default_value
        for e in _description().entities
        if isinstance(e, launch.actions.DeclareLaunchArgument)
    }
    (default,) = args["monitor"]
    assert default.perform(launch.LaunchContext()) == "false"


def test_nav_launch_runs_the_picked_models_unless_asked() -> None:
    # S5f: variant:=picked-drops swaps in the floor model trained on drops;
    # every run before it used the picked models.
    args = {
        e.name: e.default_value
        for e in _description().entities
        if isinstance(e, launch.actions.DeclareLaunchArgument)
    }
    (default,) = args["variant"]
    assert default.perform(launch.LaunchContext()) == "picked"
