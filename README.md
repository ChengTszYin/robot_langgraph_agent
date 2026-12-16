# Robot Brain (LangGraph + Direct ROS 2)

An onboard LLM agent built with **LangGraph** and **DeepSeek** that controls an autonomous mobile manipulator (**AGV running Nav2** + **Jetson robotic arm running MoveIt2, GraspNet, and RealSense**) directly over a shared ROS 2 local network.

## Architecture

```text
python3 main.py  (1 terminal, 1 process)
  ├── build_graph.py   ── LangGraph agent (ChatDeepSeek + ToolNode loop)
  ├── tool_robot.py    ── LangChain @tool wrappers
  └── ros_robot.py     ── Persistent rclpy node (MultiThreadedExecutor daemon thread)
        ├── AGV (Nav2)       ── TF (map -> base_link), /odom, /navigate_to_pose action + live feedback
        ├── Camera (Jetson)  ── /camera/camera/color/image_raw (lazy cache + VLM inspection)
        ├── Arm (Jetson)     ── /moveit_user_controller/move_to_state, /moveit_user_controller/gripper_onoff
        ├── Pick Worker      ── runs run_pick_pipeline_tgt.py in an isolated subprocess (GPU VRAM safe)
        └── /robot_state     ── publishes unified JSON state snapshot at 2 Hz (TRANSIENT_LOCAL)
```

### Key Features
- **Direct ROS 2 (no HTTP bridge required):** All topics, services, and actions run in-process on one warm `rclpy` node for near-zero latency.
- **Non-blocking & interruptible:** Standalone navigation and pick commands return immediately so you can ask for live progress (`get_robot_status`) or stop mid-task (`cancel_navigation` / `cancel_pick`).
- **Safety interlocks:** Blocks arm motion while the AGV is navigating, and blocks navigation while a pick task is active.
- **Pick-and-drop or pick-and-carry:** `pick_target` supports `place_state="t3"` (default drop/release) or `place_state=None` (hold the object while driving to another location).
- **On-demand camera vision:** `look_at_camera` reads the live RealSense stream from the Jetson and answers visual questions via VLM without triggering a pick.

---

## Project Structure

| File | Description |
|---|---|
| `main.py` | Multi-turn CLI chat loop; warms up ROS 2 on startup (`init_robot()`) and shuts down cleanly on exit (`shutdown_robot()`). |
| `build_graph.py` | Builds the LangGraph `StateGraph` (`START -> plan <-> tools -> END`) using `ChatDeepSeek` (`deepseek-chat`) and TTS-friendly system prompt. |
| `tool_robot.py` | Defines the LangChain `@tool` functions bound to the LLM (`ALL_TOOLS`). |
| `ros_robot.py` | Singleton ROS 2 node (`RobotNode`) managing Nav2, TF, `/odom`, RealSense snapshots, Jetson MoveIt2 services, `/robot_state` publisher, and the background pick worker. |

### External Dependencies (from `ai_agent_tools` & `arms_ws`)
- Map waypoints: `/home/dllm/ai_agent_tools/config/map_01/locations.yaml`
- Vision + grasp pick script: `/home/dllm/ai_agent_tools/scripts/ai_tools/run_pick_pipeline_tgt.py`
- Jetson arm interfaces: `/home/dllm/arms_ws` (`robot_arm_interfaces`)

---

## Prerequisites

1. **ROS 2 Humble** + `arms_ws` built and sourced (same `ROS_DOMAIN_ID` as the Jetson).
2. **Python packages** in the same Python environment as `rclpy`:
   ```bash
   pip install langchain-core langchain-deepseek langgraph python-dotenv openai pyyaml
   ```
3. **Verify environment:**
   ```bash
   source /opt/ros/humble/setup.bash
   source /home/dllm/arms_ws/install/setup.bash
   python3 -c "import rclpy, langgraph, robot_arm_interfaces; print('OK')"
   ```

---

## Configuration (`.env` / Environment Variables)

`ros_robot.py` loads `/home/dllm/ai_agent_tools/scripts/.env` and the local `.env` in `/home/dllm/Documents/lang`.

| Variable | Required | Default | Description |
|---|---|---|---|
| `DEEPSEEK_API_KEY` | Yes | — | DeepSeek API key for `ChatDeepSeek` and VLM calls |
| `VLM_MODEL` | No | `deepseek-flash` | Vision model used by `look_at_camera` |
| `VLM_BASE_URL` | No | `https://api.deepseek.com` | OpenAI-compatible base URL for VLM |
| `VLM_API_KEY` | No | *(falls back to `DEEPSEEK_API_KEY`)* | Separate API key for VLM if needed |
| `ROBOT_LOCATIONS_CONFIG` | No | `/home/dllm/ai_agent_tools/config/map_01/locations.yaml` | Path to named map waypoints |
| `ROBOT_ODOM_TOPIC` | No | `/odom` | Odometry topic used to detect `is_moving` |
| `ROBOT_BASE_FRAME` | No | `base_link` | Robot base TF frame |
| `ROBOT_CAMERA_TOPIC` | No | `/camera/camera/color/image_raw` | RealSense color topic from Jetson |
| `ROBOT_LOGS_DIR` | No | `/home/dllm/ai_agent_tools/logs/snapshots` | Directory where `latest_view.jpg` is saved |

---

## Quick Start

```bash
source /opt/ros/humble/setup.bash
source /home/dllm/arms_ws/install/setup.bash
cd /home/dllm/Documents/lang
python3 main.py
```

When ready, you will see:
```text
Robot Brain ready (direct ROS 2). Type a command (or 'exit' to quit).

You:
```

---

## Available Agent Tools (`tool_robot.py`)

| Tool | Description |
|---|---|
| `get_robot_status()` | Returns live pose, nearest location, distances to all waypoints, velocity/`is_moving`, Nav2 status/feedback (`distance_remaining_m`, `recoveries`, `eta_sec`), camera readiness, and arm stage/readiness. |
| `list_locations()` | Lists all named map waypoints from `locations.yaml` (`home`, `work_table`, `drop_station`, `pointA`, `pointB`). |
| `look_at_camera(question)` | Captures the latest RealSense frame and asks the VLM a visual question. |
| `navigate_to(location, wait=False, timeout_sec=90.0)` | Sends a Nav2 `NavigateToPose` goal (`wait=False` returns immediately; `wait=True` blocks for multi-step plans). |
| `cancel_navigation()` | Immediately cancels the active Nav2 goal. |
| `pick_target(target_name, place_state="t3", wait=False, timeout_sec=120.0)` | Runs `run_pick_pipeline_tgt.py` in a background worker (`place_state=None` to hold instead of dropping at `t3`). |
| `cancel_pick()` | Terminates an in-progress pick task. |
| `move_arm_to_state(state, open_gripper=False)` | Calls `/moveit_user_controller/move_to_state` (`RobotMoveState.srv`), optionally opening the gripper afterward. |
| `set_gripper(close)` | Calls `/moveit_user_controller/gripper_onoff` (`GripperOnOff.srv`; `True` = close, `False` = open). |

---

## ROS 2 Interfaces

- **Actions:** `/navigate_to_pose` (`nav2_msgs/action/NavigateToPose`)
- **Services (Jetson `arms_ws`):**
  - `/moveit_user_controller/move_to_state` (`robot_arm_interfaces/srv/RobotMoveState`)
  - `/moveit_user_controller/gripper_onoff` (`robot_arm_interfaces/srv/GripperOnOff`)
- **Subscribed Topics:**
  - `/odom` (`nav_msgs/msg/Odometry`)
  - `/camera/camera/color/image_raw` (`sensor_msgs/msg/Image`)
  - `/navigate_to_pose/_action/feedback`, `/navigate_to_pose/_action/status`
  - `/tf`, `/tf_static` (`map -> base_link`)
- **Published Topics:**
  - `/robot_state` (`std_msgs/msg/String`, `TRANSIENT_LOCAL`, 2 Hz) — inspect anytime via `ros2 topic echo --once /robot_state`

---

## Example Commands

- **Navigation & live monitoring:**
  - `navigate to pointB`
  - `where are you now?`
  - `stop`
- **Camera inspection:**
  - `what objects do you see on the table?`
- **Direct arm & gripper control:**
  - `move the robotic arm to state t3 and close the gripper`
  - `open the gripper`
- **Pick & multi-step mobile manipulation:**
  - `pick up the blue bottle`
  - `go to work_table, pick up the red bottle, bring it to drop_station, and release it at t3`

---

## Troubleshooting

- **Jetson arm services unavailable (`move_state_ready: false` / `gripper_ready: false`):**
  Check that the Jetson and this PC are on the same network with the same `ROS_DOMAIN_ID`, and verify with `ros2 service list | grep moveit_user_controller`.
- **No camera frames (`camera.ready: false`):**
  Verify the RealSense stream is visible with `ros2 topic hz /camera/camera/color/image_raw`.
- **Navigation times out with recoveries:**
  Check RViz2 (`Local Costmap`, `LaserScan`, `Navigation 2` panel) to ensure localization is active (set **2D Pose Estimate** if drifted) and the waypoint is not blocked.
- **Code changes not taking effect:**
  Exit (`exit` or `Ctrl+C`) and restart `python3 main.py`—Python does not hot-reload modules inside the running chat loop.
