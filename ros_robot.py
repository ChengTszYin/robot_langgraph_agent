"""Direct persistent ROS 2 node for LangGraph tools (AGV Nav2 + Jetson MoveIt2/RealSense).

Runs one warm rclpy node on a background MultiThreadedExecutor thread so every tool
call talks directly to ROS 2 over the local network with zero HTTP/FastAPI overhead.
"""

import atexit
import base64
import json
import math
import os
import subprocess
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

from dotenv import load_dotenv
import yaml

import rclpy
from action_msgs.msg import GoalStatus, GoalStatusArray
from geometry_msgs.msg import PoseStamped
from nav2_msgs.action import NavigateToPose
from nav_msgs.msg import Odometry
from rclpy.action import ActionClient
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from robot_arm_interfaces.srv import GripperOnOff, RobotMoveState
from sensor_msgs.msg import Image
from std_msgs.msg import String
import tf2_ros


load_dotenv("/home/dllm/ai_agent_tools/scripts/.env")
load_dotenv()

DEFAULT_CONFIG_PATH = os.getenv(
    "ROBOT_LOCATIONS_CONFIG", "/home/dllm/ai_agent_tools/config/map_01/locations.yaml"
)
DEFAULT_ODOM_TOPIC = os.getenv("ROBOT_ODOM_TOPIC", "/odom")
DEFAULT_BASE_FRAME = os.getenv("ROBOT_BASE_FRAME", "base_link")
DEFAULT_CAMERA_TOPIC = os.getenv("ROBOT_CAMERA_TOPIC", "/camera/camera/color/image_raw")
DEFAULT_LOGS_DIR = os.getenv("ROBOT_LOGS_DIR", "/home/dllm/ai_agent_tools/logs/snapshots")
DEFAULT_PICK_SCRIPT = "/home/dllm/ai_agent_tools/scripts/ai_tools/run_pick_pipeline_tgt.py"
DEFAULT_VLM_MODEL = os.getenv("VLM_MODEL", "deepseek-flash")

STATUS_NAMES = {
    GoalStatus.STATUS_UNKNOWN: "UNKNOWN",
    GoalStatus.STATUS_ACCEPTED: "ACCEPTED",
    GoalStatus.STATUS_EXECUTING: "EXECUTING",
    GoalStatus.STATUS_CANCELING: "CANCELING",
    GoalStatus.STATUS_SUCCEEDED: "SUCCEEDED",
    GoalStatus.STATUS_CANCELED: "CANCELED",
    GoalStatus.STATUS_ABORTED: "ABORTED",
}


def _normalize_angle(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


def _yaw_to_quaternion(yaw: float) -> Tuple[float, float, float, float]:
    half_yaw = yaw * 0.5
    return (0.0, 0.0, math.sin(half_yaw), math.cos(half_yaw))


def _quaternion_to_yaw(qx: float, qy: float, qz: float, qw: float) -> float:
    siny_cosp = 2.0 * (qw * qz + qx * qy)
    cosy_cosp = 1.0 - 2.0 * (qy * qy + qz * qz)
    return math.atan2(siny_cosp, cosy_cosp)


def _wait_future(future, timeout_sec: float) -> Tuple[bool, Any]:
    """Thread-safe wait for an rclpy Future while MultiThreadedExecutor spins."""
    done = threading.Event()
    future.add_done_callback(lambda _f: done.set())
    if not done.wait(timeout=timeout_sec):
        return False, None
    return True, future.result()


class RobotNode(Node):
    def __init__(self) -> None:
        super().__init__("langgraph_robot_brain")
        self._lock = threading.Lock()
        self.config_path = DEFAULT_CONFIG_PATH
        self.base_frame = DEFAULT_BASE_FRAME
        self.camera_topic = DEFAULT_CAMERA_TOPIC
        self.logs_dir = DEFAULT_LOGS_DIR
        self.vlm_model = DEFAULT_VLM_MODEL
        self._load_config()

        # TF listener (stays warm for instant pose lookup)
        self._tf_buffer = tf2_ros.Buffer()
        self._tf_listener = tf2_ros.TransformListener(self._tf_buffer, self)

        # Nav2 action client
        self._nav_client = ActionClient(self, NavigateToPose, "/navigate_to_pose")

        # Direct ROS 2 service clients to Jetson's MoveIt2 controller
        self._move_state_client = self.create_client(
            RobotMoveState, "/moveit_user_controller/move_to_state"
        )
        self._gripper_client = self.create_client(
            GripperOnOff, "/moveit_user_controller/gripper_onoff"
        )

        # Publish unified /robot_state topic (2 Hz, TRANSIENT_LOCAL)
        state_qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self._state_pub = self.create_publisher(String, "/robot_state", state_qos)

        # Cached AGV / Nav2 state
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

        # Cached latest raw RealSense frame (no decoding until look_at_camera is called)
        self._latest_color_msg: Optional[Image] = None
        self._latest_color_stamp: Optional[float] = None

        # Cached robotic arm state
        self._arm_proc: Optional[subprocess.Popen] = None
        self._arm_state: Dict[str, Any] = {
            "status": "IDLE",
            "stage": "IDLE",
            "target": None,
            "gripper": "UNKNOWN",
            "last_named_state": None,
            "message": None,
            "started_at": None,
            "finished_at": None,
            "last_result": None,
        }
        self._arm_done_event = threading.Event()
        self._arm_done_event.set()

        # Subscribers
        self.create_subscription(Odometry, DEFAULT_ODOM_TOPIC, self._on_odom, 10)
        cam_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )
        self.create_subscription(Image, self.camera_topic, self._on_camera_color, cam_qos)
        self.create_subscription(
            NavigateToPose.Impl.FeedbackMessage,
            "/navigate_to_pose/_action/feedback",
            self._on_nav_feedback,
            10,
        )
        status_qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(
            GoalStatusArray,
            "/navigate_to_pose/_action/status",
            self._on_nav_status,
            status_qos,
        )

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

    # --- Callbacks ---

    def _on_odom(self, msg: Odometry) -> None:
        with self._lock:
            self._linear_x = float(msg.twist.twist.linear.x)
            self._angular_z = float(msg.twist.twist.angular.z)
            self._odom_stamp = time.time()

    def _on_camera_color(self, msg: Image) -> None:
        with self._lock:
            self._latest_color_msg = msg
            self._latest_color_stamp = time.time()

    def _on_nav_status(self, msg: GoalStatusArray) -> None:
        if not msg.status_list:
            return
        code = msg.status_list[-1].status
        with self._lock:
            self._nav_status = STATUS_NAMES.get(code, str(code))

    def _on_nav_feedback(self, msg) -> None:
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

    # --- Status & Map ---

    def get_current_pose(self) -> Optional[Dict[str, float]]:
        try:
            trans = self._tf_buffer.lookup_transform(
                self.frame_id, self.base_frame, rclpy.time.Time()
            )
            x = float(trans.transform.translation.x)
            y = float(trans.transform.translation.y)
            q = trans.transform.rotation
            yaw = _normalize_angle(_quaternion_to_yaw(q.x, q.y, q.z, q.w))
            return {
                "x": round(x, 4),
                "y": round(y, 4),
                "yaw": round(yaw, 4),
                "yaw_deg": round(math.degrees(yaw), 2),
            }
        except tf2_ros.TransformException:
            return None

    def get_locations(self) -> Dict[str, Any]:
        return {"frame_id": self.frame_id, "locations": self.locations}

    def get_status(self) -> Dict[str, Any]:
        now = time.time()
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
            odom_age = round(now - self._odom_stamp, 2) if self._odom_stamp else None
            nav_status = self._nav_status
            nav_feedback = dict(self._nav_feedback) if nav_status in ("ACCEPTED", "EXECUTING") else {}
            goal_name = self._active_goal_name
            goal_pose = dict(self._active_goal_pose) if self._active_goal_pose else None
            last_nav_result = dict(self._last_nav_result) if self._last_nav_result else None
            arm_state = dict(self._arm_state)
            cam_age = round(now - self._latest_color_stamp, 2) if self._latest_color_stamp else None

        return {
            "timestamp": round(now, 2),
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
            "camera": {
                "topic": self.camera_topic,
                "ready": cam_age is not None and cam_age < 5.0,
                "frame_age_sec": cam_age,
            },
            "arm": {
                **arm_state,
                "move_state_ready": self._move_state_client.service_is_ready(),
                "gripper_ready": self._gripper_client.service_is_ready(),
            },
        }

    def _publish_state(self) -> None:
        msg = String()
        msg.data = json.dumps(self.get_status())
        self._state_pub.publish(msg)

    # --- AGV Navigation (Nav2) ---

    def start_navigation(
        self,
        location: Optional[str] = None,
        offset_forward: Optional[float] = None,
        rotate_deg: Optional[float] = None,
        wait: bool = False,
        timeout_sec: float = 90.0,
    ) -> Dict[str, Any]:
        with self._lock:
            if self._arm_state["status"] == "RUNNING":
                return {
                    "success": False,
                    "message": (
                        f"Cannot start navigation while the robotic arm is busy "
                        f"(stage={self._arm_state['stage']}). Wait or cancel pick first."
                    ),
                }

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
            target_yaw = _normalize_angle(float(loc["yaw"]))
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
            target_yaw = _normalize_angle(pose["yaw"] + math.radians(rotate_deg))
            label = f"rotate({rotate_deg:+.1f}deg)"

        goal_msg = NavigateToPose.Goal()
        goal_msg.pose = PoseStamped()
        goal_msg.pose.header.frame_id = self.frame_id
        goal_msg.pose.header.stamp = self.get_clock().now().to_msg()
        goal_msg.pose.pose.position.x = target_x
        goal_msg.pose.pose.position.y = target_y
        goal_msg.pose.pose.position.z = 0.0
        qx, qy, qz, qw = _yaw_to_quaternion(target_yaw)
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
            feedback_callback=self._on_nav_feedback,
        )
        ok, goal_handle = _wait_future(send_future, timeout_sec=5.0)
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
                "message": f"Navigation started to '{label}'.",
            }

        if not done_event.wait(timeout=timeout_sec):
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

        ok, _ = _wait_future(handle.cancel_goal_async(), timeout_sec=3.0)
        with self._lock:
            self._active_goal_handle = None
            self._nav_status = "CANCELED"
        return {
            "success": ok,
            "message": f"Canceled navigation to '{goal_name}'." if ok else "Cancel request timed out.",
        }

    # --- RealSense Camera Look ---

    def _encode_image_to_jpeg(self, msg: Image) -> Tuple[bytes, int, int]:
        try:
            import cv2
            from cv_bridge import CvBridge

            cv_img = CvBridge().imgmsg_to_cv2(msg, desired_encoding="bgr8")
            ok, buf = cv2.imencode(".jpg", cv_img, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
            if not ok:
                raise RuntimeError("cv2.imencode failed")
            h, w = cv_img.shape[:2]
            return buf.tobytes(), w, h
        except ImportError:
            import io
            import numpy as np
            from PIL import Image as PILImage

            arr = np.frombuffer(msg.data, dtype=np.uint8)
            enc = (msg.encoding or "rgb8").lower()
            if enc in ("rgb8", "bgr8"):
                arr = arr.reshape((msg.height, msg.width, 3))
                if enc == "bgr8":
                    arr = arr[:, :, ::-1]
            elif enc in ("rgba8", "bgra8"):
                arr = arr.reshape((msg.height, msg.width, 4))[:, :, :3]
                if enc == "bgra8":
                    arr = arr[:, :, ::-1]
            else:
                raise ValueError(f"Unsupported image encoding without cv_bridge: {msg.encoding}")
            buf = io.BytesIO()
            PILImage.fromarray(arr).save(buf, format="JPEG", quality=85)
            return buf.getvalue(), int(msg.width), int(msg.height)

    def look_at_camera(
        self,
        question: str = "List the main objects visible on the table/workspace and their approximate positions.",
        max_age_sec: float = 5.0,
    ) -> Dict[str, Any]:
        with self._lock:
            msg = self._latest_color_msg
            stamp = self._latest_color_stamp

        if msg is None or stamp is None:
            return {
                "success": False,
                "message": f"No camera frame received yet on '{self.camera_topic}'. Is RealSense streaming from Jetson?",
            }

        age = round(time.time() - stamp, 2)
        if age > max_age_sec:
            return {
                "success": False,
                "frame_age_sec": age,
                "message": f"Camera frame on '{self.camera_topic}' is stale ({age}s old).",
            }

        try:
            jpeg_bytes, _w, _h = self._encode_image_to_jpeg(msg)
            os.makedirs(self.logs_dir, exist_ok=True)
            save_path = os.path.join(self.logs_dir, "latest_view.jpg")
            with open(save_path, "wb") as f:
                f.write(jpeg_bytes)
        except Exception as exc:
            return {"success": False, "message": f"Failed to encode camera frame: {exc}"}

        api_key = os.getenv("VLM_API_KEY") or os.getenv("DEEPSEEK_API_KEY")
        if not api_key:
            return {"success": False, "snapshot_path": save_path, "message": "DEEPSEEK_API_KEY is not set."}

        base_url = os.getenv("VLM_BASE_URL", "https://api.deepseek.com")
        model = os.getenv("VLM_MODEL", self.vlm_model)
        b64 = base64.b64encode(jpeg_bytes).decode("ascii")

        try:
            from openai import OpenAI

            client = OpenAI(api_key=api_key, base_url=base_url)
            resp = client.chat.completions.create(
                model=model,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "text",
                                "text": (
                                    "You are looking through a robotic arm's wrist RealSense camera. "
                                    "Answer concisely and accurately based only on what is visible in the image.\n\n"
                                    f"Question: {question}"
                                ),
                            },
                            {
                                "type": "image_url",
                                "image_url": {"url": f"data:image/jpeg;base64,{b64}"},
                            },
                        ],
                    }
                ],
                temperature=0.1,
                max_tokens=300,
            )
            answer = (resp.choices[0].message.content or "").strip()
            return {
                "success": True,
                "question": question,
                "answer": answer,
                "snapshot_path": save_path,
                "frame_age_sec": age,
            }
        except Exception as exc:
            return {"success": False, "snapshot_path": save_path, "message": f"VLM call failed ({model}): {exc}"}

    # --- Robotic Arm (Direct Jetson ROS 2 Services + Pick Pipeline Worker) ---

    def set_gripper(self, close: bool, timeout_sec: float = 10.0) -> Dict[str, Any]:
        with self._lock:
            if self._arm_state["status"] == "RUNNING":
                return {"success": False, "message": f"Arm is busy ({self._arm_state['stage']})."}

        if not self._gripper_client.wait_for_service(timeout_sec=3.0):
            return {"success": False, "message": "ROS 2 service '/moveit_user_controller/gripper_onoff' unavailable."}

        req = GripperOnOff.Request()
        req.enable = bool(close)
        ok, res = _wait_future(self._gripper_client.call_async(req), timeout_sec=timeout_sec)
        if not ok or res is None:
            return {"success": False, "message": "Gripper service call timed out or returned no response."}

        action_str = "CLOSED" if close else "OPEN"
        if res.success:
            with self._lock:
                self._arm_state["gripper"] = action_str
        return {
            "success": bool(res.success),
            "gripper": action_str,
            "message": str(res.message),
        }

    def move_arm_to_state(
        self,
        state: str,
        open_gripper: bool = False,
        timeout_sec: float = 30.0,
    ) -> Dict[str, Any]:
        with self._lock:
            if self._nav_status in ("ACCEPTED", "EXECUTING"):
                return {
                    "success": False,
                    "message": "Cannot move arm while AGV is navigating. Wait or cancel navigation first.",
                }
            if self._arm_state["status"] == "RUNNING":
                return {"success": False, "message": f"Arm is busy ({self._arm_state['stage']})."}

        if not self._move_state_client.wait_for_service(timeout_sec=3.0):
            return {"success": False, "message": "ROS 2 service '/moveit_user_controller/move_to_state' unavailable."}

        req = RobotMoveState.Request()
        req.state = state
        ok, res = _wait_future(self._move_state_client.call_async(req), timeout_sec=timeout_sec)
        if not ok or res is None:
            return {"success": False, "message": f"Move arm to '{state}' timed out or returned no response."}

        if not res.success:
            return {"success": False, "state": state, "message": str(res.message)}

        with self._lock:
            self._arm_state["last_named_state"] = state

        if open_gripper:
            grip = self.set_gripper(close=False, timeout_sec=10.0)
            if not grip["success"]:
                return {
                    "success": False,
                    "state": state,
                    "message": f"Moved arm to '{state}', but opening gripper failed: {grip['message']}",
                }
            return {
                "success": True,
                "state": state,
                "gripper": "OPEN",
                "message": f"Moved arm to '{state}' and opened gripper.",
            }

        return {"success": True, "state": state, "message": str(res.message)}

    def start_pick(
        self,
        target_name: str,
        place_state: Optional[str] = "t3",
        wait: bool = False,
        timeout_sec: float = 120.0,
    ) -> Dict[str, Any]:
        """Run run_pick_pipeline_tgt.py in an isolated worker thread/subprocess for GPU VRAM isolation."""
        place_arg = place_state.strip() if isinstance(place_state, str) and place_state.strip() else "none"
        with self._lock:
            if self._nav_status in ("ACCEPTED", "EXECUTING"):
                return {
                    "success": False,
                    "message": "Cannot pick while the AGV is navigating. Wait until arrival or cancel navigation first.",
                }
            if self._arm_state["status"] == "RUNNING":
                return {
                    "success": False,
                    "message": f"Arm is already picking '{self._arm_state['target']}' (stage={self._arm_state['stage']}).",
                }
            self._arm_state.update({
                "status": "RUNNING",
                "stage": "CAPTURING_AND_LOCALIZING",
                "target": target_name,
                "message": f"Starting pick pipeline for '{target_name}'.",
                "started_at": round(time.time(), 2),
                "finished_at": None,
            })
            self._arm_done_event = threading.Event()
            done_event = self._arm_done_event

        def _update_stage(line: str) -> None:
            lower = line.lower()
            stage = None
            if "vlm response:" in lower:
                stage = "OBJECT_NOT_FOUND" if "not_found" in lower else "SEGMENTING_AND_GRASPING"
            elif lower.startswith("info "):
                stage = "EXECUTING_PICK"
            elif '"stage": "pick"' in lower:
                stage = "PLACING_OBJECT" if place_arg != "none" else "PICK_DONE"
            elif '"stage": "place"' in lower:
                stage = "PLACE_DONE"
            if stage:
                with self._lock:
                    self._arm_state["stage"] = stage
                    self._arm_state["message"] = line[:200]

        def _run_worker() -> None:
            script_dir = os.path.dirname(DEFAULT_PICK_SCRIPT)
            env = os.environ.copy()
            env["PYTHONUNBUFFERED"] = "1"
            cmd = [
                sys.executable,
                "-u",
                DEFAULT_PICK_SCRIPT,
                "--prompts",
                f"Pick up the {target_name}",
                "--place-state",
                place_arg,
            ]
            lines: List[str] = []
            proc: Optional[subprocess.Popen] = None
            try:
                proc = subprocess.Popen(
                    cmd,
                    cwd=script_dir,
                    env=env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    bufsize=1,
                )
                with self._lock:
                    self._arm_proc = proc

                deadline = time.monotonic() + timeout_sec
                assert proc.stdout is not None
                for raw_line in proc.stdout:
                    line = raw_line.strip()
                    if line:
                        lines.append(line)
                        _update_stage(line)
                    if time.monotonic() > deadline:
                        proc.terminate()
                        raise subprocess.TimeoutExpired(cmd, timeout_sec)

                rc = proc.wait(timeout=5.0)
                full_output = "\n".join(lines)[-1500:]
                lower_out = full_output.lower()
                failed_marker = (
                    '"success": false' in lower_out
                    or "'success': false" in lower_out
                    or '"error": "not_found"' in lower_out
                )
                ok = rc == 0 and not failed_marker

                with self._lock:
                    if self._arm_state["status"] == "CANCELED":
                        return

                final_status = "SUCCEEDED" if ok else "FAILED"
                final_stage = "DONE" if ok else "FAILED"
                finished_at = round(time.time(), 2)
                result_payload = {
                    "success": ok,
                    "status": final_status,
                    "stage": final_stage,
                    "target": target_name,
                    "exit_code": rc,
                    "message": full_output or f"Pick script exited with code {rc}.",
                    "finished_at": finished_at,
                }
                with self._lock:
                    self._arm_state.update({
                        "status": final_status,
                        "stage": final_stage,
                        "message": result_payload["message"],
                        "finished_at": finished_at,
                        "last_result": result_payload,
                    })
            except subprocess.TimeoutExpired:
                if proc is not None and proc.poll() is None:
                    proc.kill()
                finished_at = round(time.time(), 2)
                msg = f"Pick pipeline timed out after {timeout_sec:.1f}s."
                result_payload = {
                    "success": False,
                    "status": "TIMED_OUT",
                    "stage": "TIMED_OUT",
                    "target": target_name,
                    "message": msg,
                    "finished_at": finished_at,
                }
                with self._lock:
                    self._arm_state.update({
                        "status": "TIMED_OUT",
                        "stage": "TIMED_OUT",
                        "message": msg,
                        "finished_at": finished_at,
                        "last_result": result_payload,
                    })
            except Exception as exc:
                finished_at = round(time.time(), 2)
                msg = f"Pick pipeline error: {exc}"
                result_payload = {
                    "success": False,
                    "status": "FAILED",
                    "stage": "ERROR",
                    "target": target_name,
                    "message": msg,
                    "finished_at": finished_at,
                }
                with self._lock:
                    self._arm_state.update({
                        "status": "FAILED",
                        "stage": "ERROR",
                        "message": msg,
                        "finished_at": finished_at,
                        "last_result": result_payload,
                    })
            finally:
                with self._lock:
                    self._arm_proc = None
                done_event.set()

        threading.Thread(target=_run_worker, daemon=True).start()

        if not wait:
            return {
                "success": True,
                "status": "RUNNING",
                "stage": "CAPTURING_AND_LOCALIZING",
                "target": target_name,
                "place_state": None if place_arg == "none" else place_arg,
                "message": f"Started picking '{target_name}'. Use get_robot_status to monitor progress.",
            }

        done_event.wait(timeout=timeout_sec + 5.0)
        with self._lock:
            return dict(self._arm_state.get("last_result") or {"success": False, "message": "Unknown arm result."})

    def cancel_pick(self) -> Dict[str, Any]:
        with self._lock:
            proc = self._arm_proc
            target = self._arm_state.get("target")
        if proc is None or proc.poll() is not None:
            return {"success": True, "message": "No active pick task to cancel."}

        proc.terminate()
        try:
            proc.wait(timeout=3.0)
        except subprocess.TimeoutExpired:
            proc.kill()

        finished_at = round(time.time(), 2)
        result_payload = {
            "success": False,
            "status": "CANCELED",
            "stage": "CANCELED",
            "target": target,
            "message": f"Canceled pick task for '{target}'.",
            "finished_at": finished_at,
        }
        with self._lock:
            self._arm_proc = None
            self._arm_state.update({
                "status": "CANCELED",
                "stage": "CANCELED",
                "message": result_payload["message"],
                "finished_at": finished_at,
                "last_result": result_payload,
            })
            self._arm_done_event.set()
        return {"success": True, "message": result_payload["message"]}


# --- Singleton lifecycle ---

_singleton_lock = threading.Lock()
_robot_node: Optional[RobotNode] = None
_executor: Optional[MultiThreadedExecutor] = None


def init_robot() -> RobotNode:
    """Initialize and spin the singleton ROS 2 node in a background thread."""
    global _robot_node, _executor
    with _singleton_lock:
        if _robot_node is not None:
            return _robot_node
        if not rclpy.ok():
            rclpy.init(args=[])
        node = RobotNode()
        executor = MultiThreadedExecutor()
        executor.add_node(node)
        threading.Thread(target=executor.spin, daemon=True).start()
        _robot_node = node
        _executor = executor
        atexit.register(shutdown_robot)
        return _robot_node


def get_robot() -> RobotNode:
    return _robot_node if _robot_node is not None else init_robot()


def shutdown_robot() -> None:
    global _robot_node, _executor
    with _singleton_lock:
        if _executor is not None:
            _executor.shutdown()
            _executor = None
        if _robot_node is not None:
            _robot_node.destroy_node()
            _robot_node = None
        if rclpy.ok():
            rclpy.shutdown()
