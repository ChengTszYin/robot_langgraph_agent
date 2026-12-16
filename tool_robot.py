import json
from typing import Optional

from langchain_core.tools import tool
from ros_robot import get_robot


# --- Status, Map & Camera Tools ---

@tool
def get_robot_status() -> str:
    """Get live robot status: current pose, nearest location, distances to all map locations,
    whether the AGV is moving, Nav2 progress/recoveries, camera readiness, and Jetson arm stage/readiness."""
    return json.dumps(get_robot().get_status())


@tool
def list_locations() -> str:
    """List all named map locations configured for navigation."""
    return json.dumps(get_robot().get_locations())


@tool
def look_at_camera(
    question: str = "List the main objects visible on the table/workspace and their approximate positions.",
) -> str:
    """Look through the robotic arm's RealSense camera stream and answer a visual question
    (e.g., check what objects are on the table, verify whether a target object is visible before picking, or check if the workspace is clear)."""
    return json.dumps(get_robot().look_at_camera(question=question))


# --- AGV Navigation Tools (Nav2) ---

@tool
def navigate_to(location: str, wait: bool = False, timeout_sec: float = 90.0) -> str:
    """Navigate the AGV to a named map location (e.g., 'home', 'work_table', 'drop_station', 'pointA', 'pointB').
    Set wait=False (default) to start moving and return immediately so the user can check status or cancel.
    Set wait=True only when a follow-up action (like looking or picking) must wait for arrival first.
    """
    return json.dumps(
        get_robot().start_navigation(location=location, wait=wait, timeout_sec=timeout_sec)
    )


@tool
def cancel_navigation() -> str:
    """Immediately stop/cancel the current AGV navigation goal."""
    return json.dumps(get_robot().cancel_navigation())


# --- Robotic Arm Tools (Direct Jetson MoveIt2 ROS 2 Services + Pick Pipeline) ---

@tool
def pick_target(
    target_name: str,
    place_state: Optional[str] = "t3",
    wait: bool = False,
    timeout_sec: float = 120.0,
) -> str:
    """Run the robotic arm pick pipeline (run_pick_pipeline_tgt.py) to detect and pick up a target object.
    Only call when the AGV is stopped.
    - target_name: clear description of the object (e.g., 'red bottle', 'blue cup').
    - place_state: named MoveIt2 state to move to and release after picking (default 't3').
      Pass None or 'none' to hold the object in the gripper instead (e.g., when carrying it to another location).
    - wait: set False (default) to start picking and return immediately so status/stage can be checked;
      set True when a follow-up action (like driving to a drop location) must wait for the pick to finish first.
    """
    return json.dumps(
        get_robot().start_pick(
            target_name=target_name,
            place_state=place_state,
            wait=wait,
            timeout_sec=timeout_sec,
        )
    )


@tool
def cancel_pick() -> str:
    """Cancel an in-progress robotic arm pick task."""
    return json.dumps(get_robot().cancel_pick())


@tool
def move_arm_to_state(state: str, open_gripper: bool = False) -> str:
    """Move the Jetson robotic arm to a named MoveIt2 state (e.g., 't3') via ROS 2 service /moveit_user_controller/move_to_state.
    Set open_gripper=True to also open the gripper after reaching the state (useful for dropping an object).
    Only call when the AGV is stopped.
    """
    return json.dumps(
        get_robot().move_arm_to_state(state=state, open_gripper=open_gripper)
    )


@tool
def set_gripper(close: bool) -> str:
    """Control the Jetson robotic arm gripper via ROS 2 service /moveit_user_controller/gripper_onoff.
    Set close=True to close/grasp, or close=False to open/release."""
    return json.dumps(get_robot().set_gripper(close=close))


ALL_TOOLS = [
    get_robot_status,
    list_locations,
    look_at_camera,
    navigate_to,
    cancel_navigation,
    pick_target,
    cancel_pick,
    move_arm_to_state,
    set_gripper,
]
