from build_graph import build_graph
from langchain_core.messages import HumanMessage
from ros_robot import init_robot, shutdown_robot


def main():
    init_robot()
    app = build_graph()
    messages = []

    print("Robot Brain ready (direct ROS 2). Type a command (or 'exit' to quit).\n")

    try:
        while True:
            try:
                user_input = input("You: ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nExiting.")
                break

            if not user_input:
                continue
            if user_input.lower() in ("exit", "quit"):
                print("Goodbye.")
                break

            result = app.invoke({"messages": messages + [HumanMessage(content=user_input)]})
            messages = result["messages"]
            reply = messages[-1].content
            print(f"Robot: {reply}\n")
    finally:
        shutdown_robot()


if __name__ == "__main__":
    main()
