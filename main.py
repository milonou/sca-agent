"""
SCA Agent — entry point.

Usage:
    python main.py                  # interactive chat loop
    python main.py "Run TVLA on io/inputs/datasets/aes_traces.npy"
"""
import sys

from agent.agent import build_agent


def get_reply(agent, user_input: str) -> str:
    """Invoke the agent and return the final text response."""
    result = agent.invoke({"messages": [{"role": "user", "content": user_input}]})
    # The last message in the list is the agent's final answer
    return result["messages"][-1].content


def run_interactive(agent):
    print("\n" + "=" * 60)
    print("  SCA Agent  |  type 'exit' or 'quit' to stop")
    print("=" * 60 + "\n")

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye.")
            break

        if not user_input:
            continue
        if user_input.lower() in ("exit", "quit"):
            print("Goodbye.")
            break

        try:
            reply = get_reply(agent, user_input)
            print(f"\nAgent: {reply}\n")
        except Exception as e:
            print(f"\n[Error] {e}\n")


def run_single(agent, prompt: str):
    print(get_reply(agent, prompt))


if __name__ == "__main__":
    agent = build_agent()

    if len(sys.argv) > 1:
        run_single(agent, " ".join(sys.argv[1:]))
    else:
        run_interactive(agent)
