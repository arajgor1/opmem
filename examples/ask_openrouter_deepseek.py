"""Ask questions of your memory with DeepSeek V4.1 Flash through OpenRouter.

Set the key in your environment first (do not put it in this file):

    export OPENROUTER_API_KEY=...            # PowerShell: $env:OPENROUTER_API_KEY = "..."
    python examples/ask_openrouter_deepseek.py

opmem is given only the NAME of the variable. It reads the key when it makes a call and never stores or logs it.
With a model configured, the text you store is sent to the endpoint below.
"""
import os
import sys
import tempfile
from pathlib import Path

from opmem import Memory

MODEL = "deepseek/deepseek-v4.1-flash-1017"
BASE_URL = "https://openrouter.ai/api/v1"
API_KEY_ENV = "OPENROUTER_API_KEY"


def main() -> None:
    if not os.environ.get(API_KEY_ENV):
        sys.exit(f"Set the environment variable {API_KEY_ENV} first.")
    with tempfile.TemporaryDirectory() as tmp:
        with Memory(path=str(Path(tmp) / "demo.db"), model=MODEL, base_url=BASE_URL,
                    api_key_env=API_KEY_ENV) as mem:
            mem.add([{"role": "user", "content": "I adopted a dog named Biscuit in March."},
                     {"role": "assistant", "content": "Congratulations! Biscuit is a great name."}],
                    user_id="me", session_id="chat-1")
            mem.add([{"role": "user", "content": "Biscuit had her first vet visit today and she is healthy."}],
                    user_id="me", session_id="chat-2")
            mem.flush()                     # the model writes the save-time notes (one call per session)

            out = mem.ask("What is my dog called, and when did I get her?", user_id="me", mode="fast")
            print("Answer:", out["answer"])
            print(f"(design {out['design']}, config {out['config']})")
            for c in out["citations"]:
                print("-", c["timestamp"], c["quote"])


if __name__ == "__main__":
    main()
