"""Optional REPL for terminal debugging."""

from __future__ import annotations

import argparse
import logging
import os
import sys

from memorymate.agent import create_agent

EXIT_COMMANDS = {"exit", "quit", "/exit", "/quit"}


def _configure_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(message)s",
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)


def main() -> None:
    parser = argparse.ArgumentParser(description="MemoryMate CLI")
    parser.add_argument(
        "--user-id",
        default=os.getenv("MEMORYMATE_USER_ID", "priya"),
        help="User identity for memory scoping",
    )
    parser.add_argument(
        "--config",
        default="config/mem0_config.yaml",
        help="Path to mem0 config YAML",
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="Debug logging")
    args = parser.parse_args()

    _configure_logging(args.verbose)

    try:
        agent = create_agent(config_path=args.config)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)

    user_id = args.user_id.strip().lower()
    print(f"MemoryMate CLI (user_id={user_id}). Type 'exit' to quit.\n")

    while True:
        try:
            user_message = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break

        if not user_message:
            continue
        if user_message.lower() in EXIT_COMMANDS:
            print("Bye!")
            break

        try:
            result = agent.chat(user_message, user_id=user_id)
        except Exception as exc:
            print(f"Error: {exc}", file=sys.stderr)
            continue

        print(f"MemoryMate: {result.text}\n")


if __name__ == "__main__":
    main()
