"""Run the checkpoint mission against the obstacle-free Isaac Lab test scene."""

from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.substitutions import LaunchConfiguration
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node
import yaml


def generate_launch_description():
    run_id = LaunchConfiguration("run_id")
    policy_checkpoint = LaunchConfiguration("policy_checkpoint")
    package_share = Path(get_package_share_directory("unitree_checkpoint_mission"))
    nav2_share = Path(get_package_share_directory("nav2_bringup"))
    map_file = package_share / "maps" / "flat_test_map.yaml"
    checkpoints_file = LaunchConfiguration("checkpoints_file")
    nav2_params_template = nav2_share / "params" / "nav2_params.yaml"
    nav2_params = Path("/tmp/unitree_nav2_flat_params.yaml")
    nav2_config = yaml.safe_load(nav2_params_template.read_text(encoding="utf-8"))
    controller = nav2_config["controller_server"]["ros__parameters"]
    controller["controller_frequency"] = 5.0
    controller["progress_checker"]["required_movement_radius"] = 0.10
    controller["progress_checker"]["movement_time_allowance"] = 30.0
    # The current trained G1 policy has a large steady yaw tracking error. This
    # obstacle-free integration test verifies checkpoint position arrival and
    # command transport; use a separate, tighter yaw tolerance for real missions.
    # Keep the Nav2 position goal tolerance inside the mission's strict 0.15 m
    # evaluation threshold (the Nav2 default 0.25 m allowed loose arrivals).
    controller["general_goal_checker"]["xy_goal_tolerance"] = 0.10
    controller["general_goal_checker"]["yaw_goal_tolerance"] = 1.4
    controller["FollowPath"] = {
        "plugin": "nav2_regulated_pure_pursuit_controller::RegulatedPurePursuitController",
        # Direct ROS probes showed the G1 policy rocks at 0.15 m/s but walks
        # steadily at 0.25 m/s. Keep Nav2's requested speed above that floor.
        "desired_linear_vel": 0.25,
        "lookahead_dist": 0.4,
        "min_lookahead_dist": 0.25,
        "max_lookahead_dist": 0.6,
        "use_velocity_scaled_lookahead_dist": False,
        "transform_tolerance": 0.2,
        "use_rotate_to_heading": False,
        "rotate_to_heading_angular_vel": 0.15,
        "max_angular_accel": 0.2,
        "min_approach_linear_velocity": 0.20,
        "approach_velocity_scaling_dist": 0.4,
        "use_regulated_linear_velocity_scaling": True,
        "regulated_linear_scaling_min_radius": 0.7,
        "regulated_linear_scaling_min_speed": 0.20,
        "use_cost_regulated_linear_velocity_scaling": False,
        "use_collision_detection": True,
    }
    collision_monitor = nav2_config["collision_monitor"]["ros__parameters"]
    collision_monitor["base_frame_id"] = "base_link"
    behavior = nav2_config["behavior_server"]["ros__parameters"]
    behavior["max_rotational_vel"] = 0.2
    behavior["min_rotational_vel"] = 0.08
    behavior["rotational_acc_lim"] = 0.2
    nav2_params.write_text(yaml.safe_dump(nav2_config, sort_keys=False), encoding="utf-8")

    map_server = Node(
        package="nav2_map_server",
        executable="map_server",
        name="map_server",
        output="screen",
        parameters=[{"yaml_filename": str(map_file), "use_sim_time": False}],
    )
    map_lifecycle = Node(
        package="nav2_lifecycle_manager",
        executable="lifecycle_manager",
        name="lifecycle_manager_map_server",
        output="screen",
        parameters=[{"autostart": True, "node_names": ["map_server"]}],
    )
    map_to_odom = Node(
        package="tf2_ros",
        executable="static_transform_publisher",
        name="map_to_odom",
        arguments=[
            "--x", "0", "--y", "0", "--z", "0",
            "--yaw", "0", "--pitch", "0", "--roll", "0",
            "--frame-id", "map", "--child-frame-id", "odom",
        ],
        output="screen",
    )
    empty_scan = Node(
        package="unitree_checkpoint_mission",
        executable="empty_scene_scan",
        name="flat_scene_scan",
        output="screen",
    )
    navigation = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(str(nav2_share / "launch" / "navigation_launch.py")),
        launch_arguments={
            "params_file": str(nav2_params),
            "use_sim_time": "False",
            "autostart": "True",
            "use_composition": "False",
        }.items(),
    )
    mission = Node(
        package="unitree_checkpoint_mission",
        executable="checkpoint_mission",
        name="unitree_checkpoint_mission",
        output="screen",
        parameters=[
            {
                # Keep this as a launch substitution so the launch argument is
                # evaluated to the selected YAML path at runtime. Converting
                # LaunchConfiguration to str here passes its repr to the node.
                "checkpoints_file": checkpoints_file,
                "log_file": "/logs/checkpoint_mission.jsonl",
                "anchor_to_start": True,
                "run_id": run_id,
                "policy_checkpoint": policy_checkpoint,
                "verify_policy_checkpoint": True,
            }
        ],
    )

    return LaunchDescription(
        [
            DeclareLaunchArgument("run_id", default_value="unlabeled"),
            DeclareLaunchArgument("policy_checkpoint", default_value="unlabeled"),
            DeclareLaunchArgument(
                "checkpoints_file",
                default_value=str(package_share / "config" / "checkpoints.yaml"),
                description="YAML file with map-frame goals for this simulation mission.",
            ),
            map_server,
            map_lifecycle,
            map_to_odom,
            empty_scan,
            # Start the mission readiness subscriptions before Nav2 creates its
            # costmap publisher. The mission waits without sending goals until
            # the map, global costmap, TF, odometry, and action server are ready.
            mission,
            navigation,
        ]
    )
