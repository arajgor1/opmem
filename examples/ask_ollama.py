"""Ask questions of your memory with a local model through Ollama. No key and no cloud.

Start Ollama with a larger context window first (`ask` sends long prompts):

    ollama pull llama3.2
    OLLAMA_CONTEXT_LENGTH=16384 ollama serve          # PowerShell: $env:OLLAMA_CONTEXT_LENGTH = "16384"
    python examples/ask_ollama.py

Any model Ollama serves works; a small model gives less accurate answers than a strong one.
"""
import tempfile
from pathlib import Path

from opmem import Memory

MODEL = "llama3.2"
BASE_URL = "http://localhost:11434/v1"


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        with Memory(path=str(Path(tmp) / "demo.db"), model=MODEL, base_url=BASE_URL) as mem:
            mem.add([{"role": "user", "content": "I adopted a dog named Biscuit in March."},
                     {"role": "assistant", "content": "Congratulations! Biscuit is a great name."}],
                    user_id="me", session_id="chat-1")
            mem.flush()                     # the model writes the save-time notes (one call per session)

            out = mem.ask("What is my dog called?", user_id="me")
            print("Answer:", out["answer"])
            for c in out["citations"]:
                print("-", c["timestamp"], c["quote"])


if __name__ == "__main__":
    main()
