#!/usr/bin/env python3
"""Persistent ROS 2 + FastAPI bridge server for the robot LLM agent.

Runs one warm rclpy node in a background thread (TF, odom, Nav2 action client,
/robot_state publisher) and exposes low-latency HTTP endpoints for LangGraph tools.

Usage:
    python3 /home/dllm/ai_agent_tools/scripts/ai_tools/robot_bridge_server.py
    python3 /home/dllm/ai_agent_tools/scripts/ai_tools/robot_bridge_server.py --port 8000 --odom-topic /odom
"""

import argparse
from contextlib import asynccontextmanager
import json
import math
import os
import subprocess
import sys
import threading
import time
from typing import Any, Dict, Optional, Tuple

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import uvicorn
import yaml

import rclpy
from action_msgs.msg import GoalStatus, GoalStatusArray
from geometry_msgs.msg import PoseStamped
from nav2_msgs.action import NavigateToPose
from nav_msgs.msg import Odometry
from rclpy.action import ActionClient
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from std_msgs.msg import String
import tf2_ros


DEFAULT_CONFIG_PATH = "/home/dllm/ai_agent_tools/config/map_01/locations.yaml"
TOOL_DIR = os.path.dirname(os.path.abspath(__file__))

STATUS_NAMES = {
    GoalStatus.STATUS_UNKNOWN: "UNKNOWN",
    GoalStatus.STATUS_ACCEPTED: "ACCEPTED",
    GoalStatus.STATUS_EXECUTING: "EXECUTING",
    GoalStatus.STATUS_CANCELING: "CANCELING",
    GoalStatus.STATUS_SUCCEEDED: "SUCCEEDED",
    GoalStatus.STATUS_CANCELED: "CANCELED",
    GoalStatus.STATUS_ABORTED: "ABORTED",
}


def normalize_angle(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


def yaw_to_quaternion(yaw: float) -> Tuple[float, float, float, float]:
    half_yaw = yaw * 0.5
    return (0.0, 0.0, math.sin(half_yaw), math.cos(half_yaw))


def quaternion_to_yaw(qx: float, qy: float, qz: float, qw: float) -> float:
    siny_cosp = 2.0 * (qw * qz + qx * qy)
    cosy_cosp = 1.0 - 2.0 * (qy * qy + qz * qz)
    return math.atan2(siny_cosp, cosy_cosp)


def wait_ros_future(future, timeout_sec: float) -> Tuple[bool, Any]:
    """Thread-safe wait for an rclpy Future while MultiThreadedExecutor spins."""
    done = threading.Event()
    future.add_done_callback(lambda _f: done.set())
    if not done.wait(timeout=timeout_sec):
        return False, None
    return True, future.result()


class RobotBridgeNode(Node):
    def __init__(
        self,
        config_path: str = DEFAULT_CONFIG_PATH,
        odom_topic: str = "/odom",
        base_frame: str = "base_link",
        action_name: str = "/navigate_to_pose",
    ) -> None:
        super().__init__("robot_bridge_server")
        self._lock = threading.Lock()
        self.config_path = config_path
        self.base_frame = base_frame
        self._load_config()

        # TF listener (stays warm so pose lookups are instant)
        self._tf_buffer = tf2_ros.Buffer()
        self._tf_listener = tf2_ros.TransformListener(self._tf_buffer, self)

        # Nav2 action client
        self._nav_client = ActionClient(self, NavigateToPose, action_name)

        # Publish unified /robot_state topic (TRANSIENT_LOCAL) for ROS tools / CLI
        state_qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self._state_pub = self.create_publisher(String, "/robot_state", state_qos)

        # Cached live telemetry
        self._linear_x = 0.0
        self._angular_z = 0.0
        self._odom_stamp: Optional[float] = None
        self._nav_status = "IDLE"
        self._nav_feedback: Dict[str, Any] = {}
        self._active_goal_handle = None
        self._active_goal_name: Optional[str] = None
        self._active_goal_pose: Optional[Dict[str, float]] = None
        self._goal_seq = 0
        self._goal_done_event = threading.Event()
        self._goal_done_event.set()
        self._last_nav_result: Optional[Dict[str, Any]] = None

        # Background pick task state
        self._pick_state: Dict[str, Any] = {
            "status": "IDLE",
            "target": None,
            "message": None,
            "started_at": None,
            "finished_at": None,
        }
        self._pick_done_event = threading.Event()
        self._pick_done_event.set()

        # Subscribers (also captures goals sent via RViz2)
        self.create_subscription(Odometry, odom_topic, self._on_odom, 10)
        self.create_subscription(
            NavigateToPose.Impl.FeedbackMessage,
            f"{action_name}/_action/feedback",
            self._on_topic_feedback,
            10,
        )
        status_qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(
            GoalStatusArray,
            f"{action_name}/_action/status",
            self._on_topic_status,
            status_qos,
        )

        # Publish /robot_state at 2 Hz
        self.create_timer(0.5, self._publish_state)

    def _load_config(self) -> None:
        with open(self.config_path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        if "locations" not in data or not isinstance(data["locations"], dict):
            raise ValueError(f"Invalid locations config in {self.config_path}: missing 'locations'")
        self.frame_id: str = data.get("default_frame_id", "map")
        self.max_offset_forward_m: float = float(data.get("max_offset_forward_m", 1.5))
        self.max_rotate_deg: float = float(data.get("max_rotate_deg", 180.0))
        self.locations: Dict[str, Dict[str, Any]] = data["locations"]

    def _on_odom(self, msg: Odometry) -> None:
        with self._lock:
            self._linear_x = float(msg.twist.twist.linear.x)
            self._angular_z = float(msg.twist.twist.angular.z)
            self._odom_stamp = time.time()

    def _on_topic_status(self, msg: GoalStatusArray) -> None:
        if not msg.status_list:
            return
        code = msg.status_list[-1].status
        with self._lock:
            self._nav_status = STATUS_NAMES.get(code, str(code))

    def _on_topic_feedback(self, msg) -> None:
        fb = msg.feedback
        feedback_dict = {
            "distance_remaining_m": round(float(fb.distance_remaining), 3),
            "recoveries": int(fb.number_of_recoveries),
            "navigation_time_sec": round(
                fb.navigation_time.sec + fb.navigation_time.nanosec * 1e-9, 1
            ),
            "eta_sec": round(
                fb.estimated_time_remaining.sec + fb.estimated_time_remaining.nanosec * 1e-9, 1
            ),
            "current_pose": {
                "x": round(float(fb.current_pose.pose.position.x), 4),
                "y": round(float(fb.current_pose.pose.position.y), 4),
            },
        }
        with self._lock:
            self._nav_feedback = feedback_dict

    def get_current_pose(self) -> Optional[Dict[str, float]]:
        try:
            trans = self._tf_buffer.lookup_transform(
                self.frame_id, self.base_frame, rclpy.time.Time()
            )
            x = float(trans.transform.translation.x)
            y = float(trans.transform.translation.y)
            q = trans.transform.rotation
            yaw = normalize_angle(quaternion_to_yaw(q.x, q.y, q.z, q.w))
            return {
                "x": round(x, 4),
                "y": round(y, 4),
                "yaw": round(yaw, 4),
                "yaw_deg": round(math.degrees(yaw), 2),
            }
        except tf2_ros.TransformException:
            return None

    def get_status(self) -> Dict[str, Any]:
        pose = self.get_current_pose()
        distances: Dict[str, float] = {}
        nearest: Optional[str] = None
        if pose is not None:
            for name, loc in self.locations.items():
                distances[name] = round(
                    math.hypot(float(loc["x"]) - pose["x"], float(loc["y"]) - pose["y"]), 2
                )
            if distances:
                nearest = min(distances, key=distances.get)

        with self._lock:
            linear_x = self._linear_x
            angular_z = self._angular_z
            odom_age = round(time.time() - self._odom_stamp, 2) if self._odom_stamp else None
            nav_status = self._nav_status
            nav_feedback = dict(self._nav_feedback) if nav_status in ("ACCEPTED", "EXECUTING") else {}
            goal_name = self._active_goal_name
            goal_pose = dict(self._active_goal_pose) if self._active_goal_pose else None
            last_nav_result = dict(self._last_nav_result) if self._last_nav_result else None
            pick_state = dict(self._pick_state)

        return {
            "timestamp": round(time.time(), 2),
            "nav2_ready": self._nav_client.server_is_ready(),
            "frame_id": self.frame_id,
            "pose": pose,
            "nearest_location": nearest,
            "distance_to_locations_m": distances,
            "is_moving": abs(linear_x) > 0.02 or abs(angular_z) > 0.05,
            "velocity": {
                "linear_x": round(linear_x, 3),
                "angular_z": round(angular_z, 3),
                "odom_age_sec": odom_age,
            },
            "nav": {
                "status": nav_status,
                "goal_name": goal_name,
                "goal_pose": goal_pose,
                "feedback": nav_feedback,
                "last_result": last_nav_result,
            },
            "pick": pick_state,
        }

    def _publish_state(self) -> None:
        msg = String()
        msg.data = json.dumps(self.get_status())
        self._state_pub.publish(msg)

    def start_navigation(
        self,
        location: Optional[str] = None,
        offset_forward: Optional[float] = None,
        rotate_deg: Optional[float] = None,
        wait: bool = False,
        timeout_sec: float = 90.0,
    ) -> Dict[str, Any]:
        modes = sum([location is not None, offset_forward is not None, rotate_deg is not None])
        if modes != 1:
            return {
                "success": False,
                "message": "Specify exactly one of location, offset_forward, or rotate_deg.",
                "available_locations": list(self.locations.keys()),
            }

        if not self._nav_client.wait_for_server(timeout_sec=3.0):
            return {"success": False, "message": "Nav2 action server '/navigate_to_pose' unavailable."}

        if location is not None:
            if location not in self.locations:
                return {
                    "success": False,
                    "message": f"Unknown location '{location}'.",
                    "available_locations": list(self.locations.keys()),
                }
            loc = self.locations[location]
            target_x = float(loc["x"])
            target_y = float(loc["y"])
            target_yaw = normalize_angle(float(loc["yaw"]))
            label = location
        elif offset_forward is not None:
            if abs(offset_forward) > self.max_offset_forward_m:
                return {
                    "success": False,
                    "message": f"offset_forward {offset_forward}m exceeds max {self.max_offset_forward_m}m.",
                }
            pose = self.get_current_pose()
            if pose is None:
                return {"success": False, "message": f"Failed to look up {self.frame_id} -> {self.base_frame} TF."}
            target_x = pose["x"] + offset_forward * math.cos(pose["yaw"])
            target_y = pose["y"] + offset_forward * math.sin(pose["yaw"])
            target_yaw = pose["yaw"]
            label = f"offset_forward({offset_forward:+.2f}m)"
        else:
            assert rotate_deg is not None
            if abs(rotate_deg) > self.max_rotate_deg:
                return {
                    "success": False,
                    "message": f"rotate_deg {rotate_deg} exceeds max {self.max_rotate_deg}.",
                }
            pose = self.get_current_pose()
            if pose is None:
                return {"success": False, "message": f"Failed to look up {self.frame_id} -> {self.base_frame} TF."}
            target_x = pose["x"]
            target_y = pose["y"]
            target_yaw = normalize_angle(pose["yaw"] + math.radians(rotate_deg))
            label = f"rotate({rotate_deg:+.1f}deg)"

        goal_msg = NavigateToPose.Goal()
        goal_msg.pose = PoseStamped()
        goal_msg.pose.header.frame_id = self.frame_id
        goal_msg.pose.header.stamp = self.get_clock().now().to_msg()
        goal_msg.pose.pose.position.x = target_x
        goal_msg.pose.pose.position.y = target_y
        goal_msg.pose.pose.position.z = 0.0
        qx, qy, qz, qw = yaw_to_quaternion(target_yaw)
        goal_msg.pose.pose.orientation.x = qx
        goal_msg.pose.pose.orientation.y = qy
        goal_msg.pose.pose.orientation.z = qz
        goal_msg.pose.pose.orientation.w = qw

        goal_pose_dict = {
            "x": round(target_x, 4),
            "y": round(target_y, 4),
            "yaw": round(target_yaw, 4),
            "yaw_deg": round(math.degrees(target_yaw), 2),
        }

        send_future = self._nav_client.send_goal_async(
            goal_msg,
            feedback_callback=self._on_topic_feedback,
        )
        ok, goal_handle = wait_ros_future(send_future, timeout_sec=5.0)
        if not ok or goal_handle is None or not goal_handle.accepted:
            return {"success": False, "message": "NavigateToPose goal was rejected by Nav2."}

        with self._lock:
            self._goal_seq += 1
            my_seq = self._goal_seq
            self._active_goal_handle = goal_handle
            self._active_goal_name = label
            self._active_goal_pose = goal_pose_dict
            self._nav_status = "EXECUTING"
            self._nav_feedback = {}
            self._goal_done_event = threading.Event()
            done_event = self._goal_done_event

        result_future = goal_handle.get_result_async()

        def _on_goal_result(fut) -> None:
            wrapped = fut.result()
            code = wrapped.status if wrapped is not None else GoalStatus.STATUS_UNKNOWN
            status_name = STATUS_NAMES.get(code, str(code))
            with self._lock:
                if my_seq != self._goal_seq:
                    return
                self._nav_status = status_name
                self._active_goal_handle = None
                self._last_nav_result = {
                    "success": code == GoalStatus.STATUS_SUCCEEDED,
                    "status": status_name,
                    "location": label,
                    "goal": goal_pose_dict,
                    "feedback": dict(self._nav_feedback),
                    "finished_at": round(time.time(), 2),
                }
                done_event.set()

        result_future.add_done_callback(_on_goal_result)

        if not wait:
            pose = self.get_current_pose()
            straight_dist = (
                round(math.hypot(target_x - pose["x"], target_y - pose["y"]), 2)
                if pose is not None
                else None
            )
            return {
                "success": True,
                "status": "EXECUTING",
                "location": label,
                "goal": goal_pose_dict,
                "straight_line_distance_m": straight_dist,
                "message": f"Navigation started to '{label}'. Use /status to monitor progress or /nav/cancel to stop.",
            }

        # Blocking wait mode (e.g., when a follow-up pick depends on arriving first)
        finished = done_event.wait(timeout=timeout_sec)
        if not finished:
            self.cancel_navigation()
            with self._lock:
                fb = dict(self._nav_feedback)
            return {
                "success": False,
                "status": "TIMED_OUT",
                "location": label,
                "goal": goal_pose_dict,
                "message": f"Navigation to '{label}' timed out after {timeout_sec:.1f}s and was canceled.",
                "feedback": fb,
            }

        with self._lock:
            return dict(self._last_nav_result or {"success": False, "message": "Unknown navigation result."})

    def cancel_navigation(self) -> Dict[str, Any]:
        with self._lock:
            handle = self._active_goal_handle
            goal_name = self._active_goal_name

        if handle is None:
            return {"success": True, "message": "No active navigation goal to cancel."}

        cancel_future = handle.cancel_goal_async()
        ok, _ = wait_ros_future(cancel_future, timeout_sec=3.0)
        with self._lock:
            self._active_goal_handle = None
            self._nav_status = "CANCELED"
        return {
            "success": ok,
            "message": f"Canceled navigation to '{goal_name}'." if ok else "Cancel request timed out.",
        }

    def start_pick(
        self,
        target_name: str,
        wait: bool = False,
        timeout_sec: float = 90.0,
    ) -> Dict[str, Any]:
        with self._lock:
            if self._nav_status in ("ACCEPTED", "EXECUTING"):
                return {
                    "success": False,
                    "message": "Cannot pick while the AGV is still navigating. Wait until arrival or cancel navigation first.",
                }
            if self._pick_state["status"] == "RUNNING":
                return {
                    "success": False,
                    "message": f"A pick task for '{self._pick_state['target']}' is already running.",
                }
            self._pick_state = {
                "status": "RUNNING",
                "target": target_name,
                "message": f"Picking '{target_name}'...",
                "started_at": round(time.time(), 2),
                "finished_at": None,
            }
            self._pick_done_event = threading.Event()
            done_event = self._pick_done_event

        def _run_pick() -> None:
            cmd = [
                sys.executable,
                os.path.join(TOOL_DIR, "run_pick_pipeline_tgt.py"),
                "--prompts",
                f"Pick up the {target_name}",
            ]
            try:
                res = subprocess.run(
                    cmd,
                    cwd=TOOL_DIR,
                    capture_output=True,
                    text=True,
                    timeout=timeout_sec,
                    check=False,
                )
                output = (res.stdout.strip() or res.stderr.strip())[-1500:]
                ok = res.returncode == 0
                with self._lock:
                    self._pick_state.update({
                        "status": "SUCCEEDED" if ok else "FAILED",
                        "message": output or f"Exited with code {res.returncode}",
                        "finished_at": round(time.time(), 2),
                    })
            except subprocess.TimeoutExpired:
                with self._lock:
                    self._pick_state.update({
                        "status": "FAILED",
                        "message": f"Pick pipeline timed out after {timeout_sec:.1f}s.",
                        "finished_at": round(time.time(), 2),
                    })
            except Exception as exc:
                with self._lock:
                    self._pick_state.update({
                        "status": "FAILED",
                        "message": f"Pick pipeline error: {exc}",
                        "finished_at": round(time.time(), 2),
                    })
            finally:
                done_event.set()

        threading.Thread(target=_run_pick, daemon=True).start()

        if not wait:
            return {
                "success": True,
                "status": "RUNNING",
                "target": target_name,
                "message": f"Started picking '{target_name}'. Check /status for progress.",
            }

        done_event.wait(timeout=timeout_sec + 5.0)
        with self._lock:
            state = dict(self._pick_state)
        return {
            "success": state["status"] == "SUCCEEDED",
            **state,
        }


# --- FastAPI setup ---

_bridge_node: Optional[RobotBridgeNode] = None
_bridge_config: Dict[str, Any] = {
    "config_path": DEFAULT_CONFIG_PATH,
    "odom_topic": "/odom",
    "base_frame": "base_link",
}


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global _bridge_node
    rclpy.init(args=[])
    node = RobotBridgeNode(
        config_path=_bridge_config["config_path"],
        odom_topic=_bridge_config["odom_topic"],
        base_frame=_bridge_config["base_frame"],
    )
    executor = MultiThreadedExecutor()
    executor.add_node(node)
    spin_thread = threading.Thread(target=executor.spin, daemon=True)
    spin_thread.start()
    _bridge_node = node
    try:
        yield
    finally:
        _bridge_node = None
        executor.shutdown()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


app = FastAPI(title="Robot ROS 2 Bridge API", lifespan=lifespan)


def _require_node() -> RobotBridgeNode:
    if _bridge_node is None:
        raise HTTPException(status_code=503, detail="ROS 2 bridge node is not initialized.")
    return _bridge_node


class NavStartRequest(BaseModel):
    location: Optional[str] = None
    offset_forward: Optional[float] = None
    rotate_deg: Optional[float] = None
    wait: bool = False
    timeout_sec: float = 90.0


class PickStartRequest(BaseModel):
    target_name: str
    wait: bool = False
    timeout_sec: float = 90.0


@app.get("/health")
def health() -> Dict[str, Any]:
    node = _require_node()
    return {"ok": True, "nav2_ready": node._nav_client.server_is_ready()}


@app.get("/locations")
def list_locations() -> Dict[str, Any]:
    node = _require_node()
    return {"frame_id": node.frame_id, "locations": node.locations}


@app.get("/status")
def get_status() -> Dict[str, Any]:
    return _require_node().get_status()


@app.post("/nav/start")
def nav_start(req: NavStartRequest) -> Dict[str, Any]:
    return _require_node().start_navigation(
        location=req.location,
        offset_forward=req.offset_forward,
        rotate_deg=req.rotate_deg,
        wait=req.wait,
        timeout_sec=req.timeout_sec,
    )


@app.post("/nav/cancel")
def nav_cancel() -> Dict[str, Any]:
    return _require_node().cancel_navigation()


@app.post("/pick/start")
def pick_start(req: PickStartRequest) -> Dict[str, Any]:
    return _require_node().start_pick(
        target_name=req.target_name,
        wait=req.wait,
        timeout_sec=req.timeout_sec,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the ROS 2 FastAPI robot bridge server.")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000)")
    parser.add_argument("--config", default=DEFAULT_CONFIG_PATH, help="Path to locations.yaml")
    parser.add_argument("--odom-topic", default="/odom", help="Odometry topic for velocity/moving state")
    parser.add_argument("--base-frame", default="base_link", help="Robot base TF frame")
    args = parser.parse_args()

    _bridge_config["config_path"] = args.config
    _bridge_config["odom_topic"] = args.odom_topic
    _bridge_config["base_frame"] = args.base_frame

    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
