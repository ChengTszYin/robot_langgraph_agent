import os
import operator
from dotenv import load_dotenv
from langchain_core.messages import BaseMessage, SystemMessage
from langchain_deepseek import ChatDeepSeek
from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt import ToolNode, tools_condition
from typing import TypedDict, Annotated, List
from tool_robot import ALL_TOOLS
load_dotenv()

SYSTEM_PROMPT = SystemMessage(
    content=(
        "You are the onboard brain of an autonomous mobile manipulator robot (AGV + Jetson MoveIt2 robotic arm). "
        "Keep responses concise and natural because they will be spoken aloud via TTS. "
        "For general questions, answer directly. "
        "Use get_robot_status to check pose, nearest location, motion state, active navigation progress, camera readiness, and arm stage. "
        "Use look_at_camera when asked what is in front of the robot or to verify a target object is visible before picking. "
        "For a standalone navigation request, call navigate_to with wait=False so you can confirm immediately and allow status checks or cancellation. "
        "For a standalone pick request, call pick_target with wait=False so you can report progress via get_robot_status. "
        "For multi-step tasks (e.g., go to work_table, pick up the blue bottle, and bring it to drop_station), "
        "pass wait=True on steps that must finish before the next step, pass place_state=None to pick_target to hold the object while driving, "
        "and use move_arm_to_state with open_gripper=True to release it at the destination. "
        "If the user asks to stop or cancel, call cancel_navigation or cancel_pick immediately."
    )
)

class AllState(TypedDict):
    messages: Annotated[list[BaseMessage], operator.add]

def get_llm():
    llm = ChatDeepSeek(
        model="deepseek-chat",
        api_key = os.getenv('DEEPSEEK_API_KEY'),
        base_url="https://api.deepseek.com",
        temperature=0,
    )
    return llm

def build_graph():
    llm_with_tools = get_llm().bind_tools(ALL_TOOLS)
    
    def plan_node(state: AllState):
        response = llm_with_tools.invoke([SYSTEM_PROMPT] + state["messages"])
        return {'messages': [response]}
        
    workflow = StateGraph(AllState)
    workflow.add_node("plan", plan_node)
    workflow.add_node("tools", ToolNode(ALL_TOOLS))
    
    workflow.add_edge(START, "plan")
    workflow.add_conditional_edges("plan", tools_condition)
    workflow.add_edge("tools", "plan")
    
    return workflow.compile()


