"""Starts the simulator, Nav2 on the floor plan's map, and RViz.

    ros2 launch mini_fsd_bringup nav.launch.py seed:=3 clutter:=6 people:=2

clutter:=N puts N boxes in the world that are not on the map; the robot must
see them with the camera to get around them. people:=N (0 to 2) adds walkers
pacing the hallway (M4.7). drops:=N cuts N openings in the hallway floor,
also off the map (S4b). perception:=model runs the trained models on the
camera image instead of reading the sim's exact depth (M4.6). With it,
fault:= injects one perception fault from fault_start seconds (F1):
    ... perception:=model fault:=delay fault_start:=20 fault_delay:=0.8
monitor:=true puts the safety monitor (S2) between Nav2 and the sim: Nav2's
commands go to cmd_vel_nav, and the monitor passes or stops them onto
cmd_vel. It reads the model's floor mask, so it needs perception:=model.

Send a goal with RViz's "2D Goal Pose" tool, or by room number:
    ros2 topic pub --once /mission std_msgs/String "data: 'go to room 103'"

Localization is the sim's true pose (ADR 0004): map -> odom is a static
identity and there is no AMCL.
"""

import pathlib
import tempfile

import launch
import launch.actions
import launch.conditions
import launch.launch_description_sources
import launch.substitutions
import launch_ros.actions
import launch_ros.parameter_descriptions
from ament_index_python.packages import get_package_share_directory

import minifsd
from minifsd.world import floor_plan, occupancy

SHARE = pathlib.Path(get_package_share_directory("mini_fsd_bringup"))
PARAMS = str(SHARE / "config" / "nav2.yaml")
SIM_TIME = {"use_sim_time": True}
# The exported models (M4.4): src/minifsd/__init__.py -> repo root.
MODELS = pathlib.Path(minifsd.__file__).resolve().parents[2] / "data/models"
# perception_node's fault parameters and their defaults (F1): no fault.
FAULT_ARGS = [
    ("fault", "none"),
    ("fault_start", "0.0"),
    ("fault_delay", "0.0"),
    ("fault_drop_rate", "0.0"),
    ("fault_scale", "1.0"),
    ("fault_seed", "0"),
]
# The Nav2 servers that publish cmd_vel; with the monitor on they publish to
# cmd_vel_nav instead (behavior_server too: drive_on_heading moves forward).
DRIVERS = ("controller_server", "behavior_server")
# Started and kept alive by the lifecycle manager, in this order.
NAV2_NODES = [
    ("nav2_map_server", "map_server"),
    ("nav2_planner", "planner_server"),
    ("nav2_controller", "controller_server"),
    ("nav2_behaviors", "behavior_server"),
    ("nav2_bt_navigator", "bt_navigator"),
]


def write_map(seed: int, rooms_per_side: int) -> pathlib.Path:
    """Writes the map for the floor plan the sim builds; returns its YAML."""
    plan = floor_plan.generate_floor_plan(seed, rooms_per_side=rooms_per_side)
    out = pathlib.Path(tempfile.mkdtemp(prefix="minifsd_map_"))
    return occupancy.save(occupancy.from_floor_plan(plan), out / f"seed_{seed}")


def _map_server(
    context: launch.LaunchContext,
) -> list[launch.Action]:
    # Runs at launch time, once the seed argument has a value, so the map is
    # always the floor plan the sim builds from the same seed.
    yaml_path = write_map(
        int(context.launch_configurations["seed"]),
        int(context.launch_configurations["rooms_per_side"]),
    )
    return [
        launch_ros.actions.Node(
            package="nav2_map_server",
            executable="map_server",
            name="map_server",
            output="screen",
            parameters=[PARAMS, SIM_TIME, {"yaml_filename": str(yaml_path)}],
        )
    ]


def _drivers(
    context: launch.LaunchContext,
) -> list[launch.Action]:
    # Runs at launch time, once monitor has a value: the remap is a plain
    # topic name, not a substitution.
    monitor = context.launch_configurations["monitor"] == "true"
    topic = "cmd_vel_nav" if monitor else "cmd_vel"
    nodes: list[launch.Action] = [
        launch_ros.actions.Node(
            package=package,
            executable=executable,
            name=executable,
            output="screen",
            parameters=[PARAMS, SIM_TIME],
            remappings=[("cmd_vel", topic)],
        )
        for package, executable in NAV2_NODES
        if executable in DRIVERS
    ]
    if monitor:
        nodes.append(
            launch_ros.actions.Node(
                package="mini_fsd_safety",
                executable="safety_monitor",
                name="safety_monitor",
                output="screen",
                parameters=[SIM_TIME],
            )
        )
    return nodes


def as_int(
    value: launch.substitutions.LaunchConfiguration,
) -> launch_ros.parameter_descriptions.ParameterValue:
    """Launch arguments are strings; the nodes declare these as integers."""
    return launch_ros.parameter_descriptions.ParameterValue(
        value, value_type=int
    )


def as_float(
    value: launch.substitutions.LaunchConfiguration,
) -> launch_ros.parameter_descriptions.ParameterValue:
    """As as_int: fault_start:=20 would otherwise reach the node as an int."""
    return launch_ros.parameter_descriptions.ParameterValue(
        value, value_type=float
    )


def generate_launch_description() -> launch.LaunchDescription:
    seed = launch.substitutions.LaunchConfiguration("seed")
    rooms = launch.substitutions.LaunchConfiguration("rooms_per_side")
    clutter = launch.substitutions.LaunchConfiguration("clutter")
    people = launch.substitutions.LaunchConfiguration("people")
    drops = launch.substitutions.LaunchConfiguration("drops")
    rviz = launch.substitutions.LaunchConfiguration("rviz")
    perception = launch.substitutions.LaunchConfiguration("perception")
    variant = launch.substitutions.LaunchConfiguration("variant")
    fault = {
        name: launch.substitutions.LaunchConfiguration(name)
        for name, _ in FAULT_ARGS
    }

    sim = launch.actions.IncludeLaunchDescription(
        launch.launch_description_sources.PythonLaunchDescriptionSource(
            str(SHARE / "launch" / "sim.launch.py")
        ),
        launch_arguments={
            "seed": seed,
            "rooms_per_side": rooms,
            "clutter": clutter,
            "people": people,
            "drops": drops,
            "rviz": rviz,
            "rviz_config": str(SHARE / "rviz" / "nav.rviz"),
        }.items(),
    )

    servers = [
        launch_ros.actions.Node(
            package=package,
            executable=executable,
            name=executable,
            output="screen",
            parameters=[PARAMS, SIM_TIME],
        )
        for package, executable in NAV2_NODES
        # map_server is built in _map_server, the drivers in _drivers.
        if executable != "map_server" and executable not in DRIVERS
    ]

    return launch.LaunchDescription(
        [
            launch.actions.DeclareLaunchArgument("seed", default_value="0"),
            launch.actions.DeclareLaunchArgument(
                "rooms_per_side", default_value="4"
            ),
            # Off the map on purpose: only the camera can see these (R10).
            launch.actions.DeclareLaunchArgument("clutter", default_value="6"),
            launch.actions.DeclareLaunchArgument("people", default_value="0"),
            # S4b: openings in the floor, also off the map.
            launch.actions.DeclareLaunchArgument("drops", default_value="0"),
            launch.actions.DeclareLaunchArgument("rviz", default_value="true"),
            # truth: the sim's exact depth (R10); model: the ONNX models
            # on the RGB image (M4.6).
            launch.actions.DeclareLaunchArgument(
                "perception", default_value="truth"
            ),
            # Which models perception:=model runs (minifsd.perception.picks);
            # picked-drops is S5f's floor model trained with openings.
            launch.actions.DeclareLaunchArgument(
                "variant", default_value="picked"
            ),
            # S2: the safety monitor between Nav2 and the sim.
            launch.actions.DeclareLaunchArgument(
                "monitor", default_value="false"
            ),
            # F1: one perception fault, model mode only (see the node).
            *(
                launch.actions.DeclareLaunchArgument(name, default_value=d)
                for name, d in FAULT_ARGS
            ),
            sim,
            # ADR 0004: the sim's odom is the true pose, so map = odom.
            launch_ros.actions.Node(
                package="tf2_ros",
                executable="static_transform_publisher",
                name="map_to_odom",
                arguments=["--frame-id", "map", "--child-frame-id", "odom"],
            ),
            launch.actions.OpaqueFunction(function=_map_server),
            # The camera to obstacle points for the costmaps (R10, M4.6).
            launch_ros.actions.Node(
                package="mini_fsd_perception",
                executable="perception_node",
                name="perception",
                output="screen",
                parameters=[
                    SIM_TIME,
                    {
                        "source": perception,
                        "models_dir": str(MODELS),
                        "variant": variant,
                        "fault": fault["fault"],
                        "fault_start": as_float(fault["fault_start"]),
                        "fault_delay": as_float(fault["fault_delay"]),
                        "fault_drop_rate": as_float(fault["fault_drop_rate"]),
                        "fault_scale": as_float(fault["fault_scale"]),
                        "fault_seed": as_int(fault["fault_seed"]),
                    },
                ],
            ),
            # Same seed as the sim, so room numbers match the world.
            launch_ros.actions.Node(
                package="mini_fsd_mission",
                executable="mission_node",
                name="mission",
                output="screen",
                parameters=[
                    SIM_TIME,
                    {"seed": as_int(seed), "rooms_per_side": as_int(rooms)},
                ],
            ),
            *servers,
            launch.actions.OpaqueFunction(function=_drivers),
            launch_ros.actions.Node(
                package="nav2_lifecycle_manager",
                executable="lifecycle_manager",
                name="lifecycle_manager_navigation",
                output="screen",
                parameters=[
                    SIM_TIME,
                    {
                        "autostart": True,
                        "node_names": [name for _, name in NAV2_NODES],
                    },
                ],
            ),
        ]
    )
