"""Run named checkpoints through Nav2 and record each reported outcome."""

from __future__ import annotations

import json
import math
from pathlib import Path
import time
from typing import Any

import rclpy
import yaml
from action_msgs.msg import GoalStatus
from geometry_msgs.msg import PoseStamped
from lifecycle_msgs.msg import State
from lifecycle_msgs.srv import GetState
from nav_msgs.msg import OccupancyGrid, Odometry
from nav2_msgs.action import NavigateToPose
from rclpy.action import ActionClient
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from rclpy.time import Time
from tf2_ros import Buffer, TransformListener


def load_checkpoints(path: Path) -> tuple[str, list[dict[str, Any]]]:
    with path.open(encoding="utf-8") as checkpoint_file:
        config = yaml.safe_load(checkpoint_file)
    if not isinstance(config, dict) or not isinstance(config.get("checkpoints"), list):
        raise ValueError("checkpoint file must contain a 'checkpoints' list")

    frame_id = str(config.get("frame_id", "map"))
    checkpoints = config["checkpoints"]
    if not checkpoints:
        raise ValueError("checkpoint list is empty")

    seen_ids: set[str] = set()
    for checkpoint in checkpoints:
        if not isinstance(checkpoint, dict):
            raise ValueError("each checkpoint must be a mapping")
        checkpoint_id = str(checkpoint.get("id", "")).strip()
        if not checkpoint_id or checkpoint_id in seen_ids:
            raise ValueError("checkpoint IDs must be present and unique")
        seen_ids.add(checkpoint_id)
        for key in ("x", "y", "yaw"):
            if key not in checkpoint or not isinstance(checkpoint[key], (int, float)):
                raise ValueError(f"checkpoint {checkpoint_id!r} needs numeric {key}")
            if not math.isfinite(float(checkpoint[key])):
                raise ValueError(f"checkpoint {checkpoint_id!r} has non-finite {key}")
    return frame_id, checkpoints


class CheckpointMission(Node):
    def __init__(self) -> None:
        super().__init__("unitree_checkpoint_mission")
        self.declare_parameter("checkpoints_file", "")
        self.declare_parameter("log_file", "logs/checkpoint_mission.jsonl")
        self.declare_parameter("action_name", "/navigate_to_pose")
        self.declare_parameter("checkpoint_timeout_sec", 180.0)
        self.declare_parameter("anchor_to_start", False)
        self.declare_parameter("run_id", "unlabeled")
        self.declare_parameter("policy_checkpoint", "unlabeled")
        self.declare_parameter("strict_position_tolerance_m", 0.15)
        self.declare_parameter("strict_yaw_tolerance_rad", 0.35)
        self.declare_parameter("strict_checkpoint_time_sec", 60.0)
        self.declare_parameter("verify_policy_checkpoint", False)
        self.declare_parameter("startup_readiness_timeout_sec", 60.0)
        self.declare_parameter("map_topic", "/map")
        self.declare_parameter("global_costmap_topic", "/global_costmap/costmap")
        self.declare_parameter("base_frame_id", "base_link")
        self.declare_parameter("odom_max_age_sec", 2.0)

        checkpoints_path = Path(self.get_parameter("checkpoints_file").value).expanduser()
        if not checkpoints_path.is_file():
            raise FileNotFoundError(
                "Set checkpoints_file to an existing YAML file, e.g. "
                "ros2_ws/src/unitree_checkpoint_mission/config/checkpoints.yaml"
            )
        self.frame_id, self.checkpoints = load_checkpoints(checkpoints_path)

        log_path = Path(self.get_parameter("log_file").value).expanduser()
        log_path.parent.mkdir(parents=True, exist_ok=True)
        self.log_file = log_path.open("a", encoding="utf-8")
        self.action_client = ActionClient(
            self, NavigateToPose, str(self.get_parameter("action_name").value)
        )
        self.bt_state_client = self.create_client(GetState, "/bt_navigator/get_state")
        self.bt_state_future = None
        self.bt_state_id: int | None = None
        self.bt_state_label: str | None = None
        self.bt_state_active = False
        self.next_bt_state_query_monotonic = 0.0
        self.anchor_to_start = bool(self.get_parameter("anchor_to_start").value)
        self.start_pose: tuple[float, float, float] | None = None
        self.mission_start_pose: tuple[float, float, float] | None = None
        self.odom_pose: tuple[float, float, float] | None = None
        self.start_twist: tuple[float, float, float] | None = None
        self.last_odom_received_monotonic: float | None = None
        self.map_message: OccupancyGrid | None = None
        self.costmap_message: OccupancyGrid | None = None
        self.loaded_checkpoint: str | None = None
        self.odom_subscription = self.create_subscription(Odometry, "/odom", self._on_odom, 10)
        self.map_subscription = self.create_subscription(
            OccupancyGrid,
            str(self.get_parameter("map_topic").value),
            self._on_map,
            QoSProfile(
                history=HistoryPolicy.KEEP_LAST,
                depth=1,
                reliability=ReliabilityPolicy.RELIABLE,
                durability=DurabilityPolicy.TRANSIENT_LOCAL,
            ),
        )
        self.costmap_subscription = self.create_subscription(
            OccupancyGrid,
            str(self.get_parameter("global_costmap_topic").value),
            self._on_costmap,
            QoSProfile(
                history=HistoryPolicy.KEEP_LAST,
                depth=1,
                reliability=ReliabilityPolicy.RELIABLE,
                durability=DurabilityPolicy.VOLATILE,
            ),
        )
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        from std_msgs.msg import String

        checkpoint_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        self.checkpoint_subscription = self.create_subscription(
            String,
            "/unitree_g1_sim/loaded_checkpoint",
            self._on_checkpoint_identity,
            checkpoint_qos,
        )
        self.active_goal = None
        self.log_event(
            "mission_loaded", frame_id=self.frame_id, checkpoint_count=len(self.checkpoints),
            run_id=str(self.get_parameter("run_id").value),
            policy_checkpoint=str(self.get_parameter("policy_checkpoint").value),
            strict_position_tolerance_m=float(self.get_parameter("strict_position_tolerance_m").value),
            strict_yaw_tolerance_rad=float(self.get_parameter("strict_yaw_tolerance_rad").value),
            strict_checkpoint_time_sec=float(self.get_parameter("strict_checkpoint_time_sec").value),
            expected_checkpoint=str(self.get_parameter("policy_checkpoint").value),
            verify_policy_checkpoint=bool(self.get_parameter("verify_policy_checkpoint").value),
        )

    def _on_checkpoint_identity(self, message: Any) -> None:
        self.loaded_checkpoint = str(message.data)

    def _on_odom(self, message: Odometry) -> None:
        orientation = message.pose.pose.orientation
        yaw = math.atan2(
            2.0 * (orientation.w * orientation.z + orientation.x * orientation.y),
            1.0 - 2.0 * (orientation.y * orientation.y + orientation.z * orientation.z),
        )
        position = message.pose.pose.position
        self.start_pose = (position.x, position.y, yaw)
        self.odom_pose = self.start_pose
        self.last_odom_received_monotonic = time.monotonic()
        twist = message.twist.twist
        self.start_twist = (twist.linear.x, twist.linear.y, twist.angular.z)

    def _on_map(self, message: OccupancyGrid) -> None:
        self.map_message = message

    def _on_costmap(self, message: OccupancyGrid) -> None:
        self.costmap_message = message

    def _poll_bt_navigator_state(self) -> None:
        """Track lifecycle state without blocking the mission's ROS executor."""
        now = time.monotonic()
        if self.bt_state_future is not None and self.bt_state_future.done():
            try:
                response = self.bt_state_future.result()
                current_state = response.current_state
                self.bt_state_id = int(current_state.id)
                self.bt_state_label = str(current_state.label)
                self.bt_state_active = self.bt_state_id == State.PRIMARY_STATE_ACTIVE
            except Exception:
                self.bt_state_id = None
                self.bt_state_label = None
                self.bt_state_active = False
            self.bt_state_future = None
            self.next_bt_state_query_monotonic = now + 0.2

        if (
            self.bt_state_future is None
            and now >= self.next_bt_state_query_monotonic
            and self.bt_state_client.service_is_ready()
        ):
            self.bt_state_future = self.bt_state_client.call_async(GetState.Request())

    def navigation_readiness(self) -> dict[str, Any]:
        self._poll_bt_navigator_state()
        expected_map_frame = self.frame_id
        base_frame = str(self.get_parameter("base_frame_id").value)
        map_message = self.map_message
        map_ready = (
            map_message is not None
            and map_message.header.frame_id == expected_map_frame
            and map_message.info.width > 0
            and map_message.info.height > 0
            and map_message.info.resolution > 0.0
            and len(map_message.data) == map_message.info.width * map_message.info.height
        )
        costmap_message = self.costmap_message
        costmap_ready = (
            map_ready
            and costmap_message is not None
            and costmap_message.header.frame_id == expected_map_frame
            and costmap_message.info.width == map_message.info.width
            and costmap_message.info.height == map_message.info.height
            and math.isclose(
                costmap_message.info.resolution,
                map_message.info.resolution,
                rel_tol=0.0,
                abs_tol=1e-6,
            )
            and len(costmap_message.data)
            == costmap_message.info.width * costmap_message.info.height
        )

        odom_age = None
        if self.last_odom_received_monotonic is not None:
            odom_age = time.monotonic() - self.last_odom_received_monotonic
        odom_ready = (
            odom_age is not None
            and odom_age <= float(self.get_parameter("odom_max_age_sec").value)
        )

        try:
            transform_ready = self.tf_buffer.can_transform(
                expected_map_frame,
                base_frame,
                Time(),
                timeout=Duration(seconds=0.0),
            )
        except Exception:
            transform_ready = False

        return {
            "map_received": map_ready,
            "map_frame": map_message.header.frame_id if map_message is not None else None,
            "map_width": map_message.info.width if map_message is not None else None,
            "map_height": map_message.info.height if map_message is not None else None,
            "map_resolution_m": map_message.info.resolution if map_message is not None else None,
            "global_costmap_received": costmap_ready,
            "global_costmap_frame": (
                costmap_message.header.frame_id if costmap_message is not None else None
            ),
            "global_costmap_width": (
                costmap_message.info.width if costmap_message is not None else None
            ),
            "global_costmap_height": (
                costmap_message.info.height if costmap_message is not None else None
            ),
            "global_costmap_resolution_m": (
                costmap_message.info.resolution if costmap_message is not None else None
            ),
            "odom_fresh": odom_ready,
            "odom_age_sec": odom_age,
            "transform_available": transform_ready,
            "transform_frames": f"{expected_map_frame}->{base_frame}",
            "navigate_to_pose_ready": self.action_client.server_is_ready(),
            "bt_navigator_state_service_ready": self.bt_state_client.service_is_ready(),
            "bt_navigator_active": self.bt_state_active,
            "bt_navigator_state_id": self.bt_state_id,
            "bt_navigator_state_label": self.bt_state_label,
        }

    def wait_for_navigation_readiness(self) -> bool:
        timeout_sec = float(self.get_parameter("startup_readiness_timeout_sec").value)
        if timeout_sec <= 0.0:
            raise ValueError("startup_readiness_timeout_sec must be positive")

        map_topic = str(self.get_parameter("map_topic").value)
        global_costmap_topic = str(self.get_parameter("global_costmap_topic").value)
        self.log_event(
            "navigation_readiness_wait_started",
            map_topic=map_topic,
            global_costmap_topic=global_costmap_topic,
            map_frame=self.frame_id,
            base_frame=str(self.get_parameter("base_frame_id").value),
            timeout_sec=timeout_sec,
        )
        deadline = time.monotonic() + timeout_sec
        next_status_log = time.monotonic()
        readiness: dict[str, Any] = {}
        while time.monotonic() < deadline:
            rclpy.spin_once(self, timeout_sec=0.1)
            readiness = self.navigation_readiness()
            if all(
                readiness[key]
                for key in (
                    "map_received",
                    "global_costmap_received",
                    "odom_fresh",
                    "transform_available",
                    "navigate_to_pose_ready",
                    "bt_navigator_active",
                )
            ):
                self.log_event(
                    "navigation_readiness_ready",
                    elapsed_sec=timeout_sec - max(0.0, deadline - time.monotonic()),
                    **readiness,
                )
                return True
            if time.monotonic() >= next_status_log:
                self.log_event("navigation_readiness_pending", **readiness)
                next_status_log = time.monotonic() + 5.0

        readiness = self.navigation_readiness()
        self.log_event(
            "mission_failed",
            reason="navigation startup readiness timed out; no checkpoint goal was sent",
            nav2_mission_outcome="NOT_STARTED",
            strict_evaluation_outcome="FAIL",
            **readiness,
        )
        return False

    def log_event(self, event: str, **fields: Any) -> None:
        stamp = self.get_clock().now().to_msg()
        record = {
            "timestamp": f"{stamp.sec}.{stamp.nanosec:09d}",
            "event": event,
            **fields,
        }
        line = json.dumps(record, sort_keys=True)
        self.get_logger().info(line)
        self.log_file.write(line + "\n")
        self.log_file.flush()

    def pose_errors(self, target: PoseStamped) -> tuple[float | None, float | None]:
        if self.odom_pose is None:
            return None, None
        dx = self.odom_pose[0] - target.pose.position.x
        dy = self.odom_pose[1] - target.pose.position.y
        target_yaw = 2.0 * math.atan2(target.pose.orientation.z, target.pose.orientation.w)
        yaw_error = abs(math.atan2(
            math.sin(self.odom_pose[2] - target_yaw),
            math.cos(self.odom_pose[2] - target_yaw),
        ))
        return math.hypot(dx, dy), yaw_error

    def goal_pose(self, checkpoint: dict[str, Any]) -> PoseStamped:
        pose = PoseStamped()
        pose.header.frame_id = self.frame_id
        pose.header.stamp = self.get_clock().now().to_msg()
        x = float(checkpoint["x"])
        y = float(checkpoint["y"])
        yaw = float(checkpoint["yaw"])
        if self.anchor_to_start:
            if self.mission_start_pose is None:
                raise RuntimeError("cannot anchor checkpoints before receiving /odom")
            start_x, start_y, start_yaw = self.mission_start_pose
            x, y = (
                start_x + math.cos(start_yaw) * x - math.sin(start_yaw) * y,
                start_y + math.sin(start_yaw) * x + math.cos(start_yaw) * y,
            )
            yaw += start_yaw
        pose.pose.position.x = x
        pose.pose.position.y = y
        pose.pose.position.z = 0.0
        half_yaw = yaw / 2.0
        pose.pose.orientation.z = math.sin(half_yaw)
        pose.pose.orientation.w = math.cos(half_yaw)
        return pose

    def cancel_active_goal(self) -> None:
        if self.active_goal is None:
            return
        cancel_future = self.active_goal.cancel_goal_async()
        rclpy.spin_until_future_complete(self, cancel_future, timeout_sec=2.0)
        accepted = False
        if cancel_future.done() and cancel_future.result() is not None:
            accepted = bool(cancel_future.result().goals_canceling)
        self.log_event("active_goal_cancel_requested", accepted=accepted)
        self.active_goal = None

    def run(self) -> bool:
        action_name = str(self.get_parameter("action_name").value)
        timeout_sec = float(self.get_parameter("checkpoint_timeout_sec").value)
        if timeout_sec <= 0.0:
            raise ValueError("checkpoint_timeout_sec must be positive")
        self.log_event("waiting_for_nav2", action=action_name)
        if bool(self.get_parameter("verify_policy_checkpoint").value):
            expected = str(self.get_parameter("policy_checkpoint").value)
            if not expected or expected == "unlabeled":
                self.log_event(
                    "mission_failed", reason="an expected policy_checkpoint path is required",
                    nav2_mission_outcome="NOT_STARTED", strict_evaluation_outcome="FAIL",
                )
                return False
            deadline = time.monotonic() + 30.0
            while self.loaded_checkpoint is None and time.monotonic() < deadline:
                rclpy.spin_once(self, timeout_sec=0.1)
            if self.loaded_checkpoint is None:
                self.log_event(
                    "mission_failed", reason="no loaded checkpoint identity received from simulator",
                    nav2_mission_outcome="NOT_STARTED", strict_evaluation_outcome="FAIL",
                )
                return False
            if self.loaded_checkpoint != expected:
                self.log_event(
                    "mission_failed", reason="loaded checkpoint identity does not match requested path",
                    expected_checkpoint=expected, loaded_checkpoint=self.loaded_checkpoint,
                    nav2_mission_outcome="NOT_STARTED", strict_evaluation_outcome="FAIL",
                )
                return False
            self.log_event("policy_checkpoint_verified", loaded_checkpoint=self.loaded_checkpoint)
        if not self.wait_for_navigation_readiness():
            return False

        if self.anchor_to_start:
            deadline = time.monotonic() + 10.0
            while self.start_pose is None and time.monotonic() < deadline:
                rclpy.spin_once(self, timeout_sec=0.1)
            if self.start_pose is None:
                self.log_event(
                    "mission_failed", reason="no /odom received for start anchoring",
                    nav2_mission_outcome="NOT_STARTED", strict_evaluation_outcome="FAIL",
                )
                return False
            self.mission_start_pose = self.start_pose
            self.log_event(
                "checkpoints_anchored_to_start",
                start_x=self.mission_start_pose[0], start_y=self.mission_start_pose[1],
                start_yaw=self.mission_start_pose[2],
                start_linear_x=self.start_twist[0] if self.start_twist else None,
                start_linear_y=self.start_twist[1] if self.start_twist else None,
                start_yaw_rate=self.start_twist[2] if self.start_twist else None,
            )

        strict_results: list[bool] = []
        for index, checkpoint in enumerate(self.checkpoints, start=1):
            checkpoint_id = str(checkpoint["id"])
            target = self.goal_pose(checkpoint)
            checkpoint_started_at = time.monotonic()
            self.log_event(
                "checkpoint_started", checkpoint_id=checkpoint_id, index=index,
                x=target.pose.position.x, y=target.pose.position.y,
                yaw=2.0 * math.atan2(target.pose.orientation.z, target.pose.orientation.w),
            )
            goal = NavigateToPose.Goal()
            goal.pose = target
            send_future = self.action_client.send_goal_async(goal)
            rclpy.spin_until_future_complete(self, send_future)
            goal_handle = send_future.result()
            if goal_handle is None or not goal_handle.accepted:
                position_error, yaw_error = self.pose_errors(target)
                self.log_event(
                    "checkpoint_rejected", checkpoint_id=checkpoint_id,
                    elapsed_sec=time.monotonic() - checkpoint_started_at,
                    final_pose=self.odom_pose,
                    position_error_m=position_error, yaw_error_rad=yaw_error,
                )
                self.log_event(
                    "mission_failed", reason="checkpoint goal rejected", checkpoint_id=checkpoint_id,
                    nav2_mission_outcome="REJECTED", strict_evaluation_outcome="FAIL",
                )
                return False

            self.active_goal = goal_handle
            result_future = goal_handle.get_result_async()
            rclpy.spin_until_future_complete(self, result_future, timeout_sec=timeout_sec)
            if not result_future.done():
                self.cancel_active_goal()
                self.active_goal = None
                position_error, yaw_error = self.pose_errors(target)
                self.log_event(
                    "checkpoint_timed_out", checkpoint_id=checkpoint_id, timeout_sec=timeout_sec,
                    elapsed_sec=time.monotonic() - checkpoint_started_at,
                    final_pose=self.odom_pose,
                    position_error_m=position_error, yaw_error_rad=yaw_error,
                )
                self.log_event(
                    "mission_failed", reason="checkpoint timed out", checkpoint_id=checkpoint_id,
                    nav2_mission_outcome="TIMEOUT", strict_evaluation_outcome="FAIL",
                )
                return False
            self.active_goal = None
            result = result_future.result()
            status = int(result.status) if result is not None else -1
            if result is None or status != GoalStatus.STATUS_SUCCEEDED:
                position_error, yaw_error = self.pose_errors(target)
                self.log_event(
                    "checkpoint_failed", checkpoint_id=checkpoint_id, action_status=status,
                    elapsed_sec=time.monotonic() - checkpoint_started_at,
                    final_pose=self.odom_pose,
                    position_error_m=position_error, yaw_error_rad=yaw_error,
                )
                self.log_event(
                    "mission_failed", reason="Nav2 did not report success", checkpoint_id=checkpoint_id,
                    nav2_mission_outcome="FAILED", strict_evaluation_outcome="FAIL",
                )
                return False
            elapsed_sec = time.monotonic() - checkpoint_started_at
            position_error, yaw_error = self.pose_errors(target)
            strict_position = float(self.get_parameter("strict_position_tolerance_m").value)
            strict_yaw = float(self.get_parameter("strict_yaw_tolerance_rad").value)
            strict_time = float(self.get_parameter("strict_checkpoint_time_sec").value)
            strict_pass = (
                position_error is not None and yaw_error is not None
                and position_error <= strict_position and yaw_error <= strict_yaw
                and elapsed_sec <= strict_time
            )
            self.log_event(
                "checkpoint_reached", checkpoint_id=checkpoint_id, index=index,
                nav2_status="SUCCEEDED",
                final_x=self.odom_pose[0] if self.odom_pose else None,
                final_y=self.odom_pose[1] if self.odom_pose else None,
                final_yaw=self.odom_pose[2] if self.odom_pose else None,
                position_error_m=position_error, yaw_error_rad=yaw_error,
                elapsed_sec=elapsed_sec, strict_pass=strict_pass,
                strict_evaluation_outcome="PASS" if strict_pass else "FAIL",
            )
            strict_results.append(strict_pass)
            if not strict_pass:
                self.log_event("strict_checkpoint_failed", checkpoint_id=checkpoint_id)

        self.log_event(
            "mission_succeeded", checkpoint_count=len(self.checkpoints),
            nav2_mission_outcome="SUCCEEDED",
            strict_evaluation_outcome="PASS" if all(strict_results) else "FAIL",
            strict_evaluation_passed=all(strict_results),
        )
        return True

    def close(self) -> None:
        self.log_file.close()


def main(args: list[str] | None = None) -> None:
    rclpy.init(args=args)
    node: CheckpointMission | None = None
    success = False
    try:
        node = CheckpointMission()
        success = node.run()
    except KeyboardInterrupt:
        if node is not None:
            node.cancel_active_goal()
            node.log_event("mission_canceled", reason="operator interrupt")
    except Exception as error:  # log startup and runtime failures in the console
        if node is not None:
            node.cancel_active_goal()
            node.log_event("mission_failed", reason=str(error))
        else:
            print(f"checkpoint_mission: {error}")
    finally:
        if node is not None:
            node.close()
            node.destroy_node()
        rclpy.shutdown()
    if not success:
        raise SystemExit(1)
