"""
SCA Agent — entry point.

Usage:
    python main.py                  # interactive chat loop
    python main.py "Run TVLA on io/inputs/datasets/aes_traces.npy"
"""
import sys

from agent.agent import build_agent
from agent.grounding import build_self_check, format_self_check_text


def get_reply(agent, user_input: str) -> tuple[str, dict]:
    """Invoke the agent and return (final text, self_check dict)."""
    result = agent.invoke({"messages": [{"role": "user", "content": user_input}]})
    messages = result.get("messages") or []
    final = messages[-1].content if messages else ""
    reply = final if isinstance(final, str) else str(final)
    return reply, build_self_check(reply, messages)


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
            reply, check = get_reply(agent, user_input)
            print(f"\nAgent: {reply}\n")
            print(format_self_check_text(check) + "\n")
        except Exception as e:
            print(f"\n[Error] {e}\n")


def run_single(agent, prompt: str):
    reply, check = get_reply(agent, prompt)
    print(reply)
    print()
    print(format_self_check_text(check))


if __name__ == "__main__":
    agent = build_agent()

    if len(sys.argv) > 1:
        run_single(agent, " ".join(sys.argv[1:]))
    else:
        run_interactive(agent)
