"""opmem with no model and no API key: add, search, recall, forget.

Run it from any folder:

    python examples/library_quickstart.py

The first run downloads the embedding model (about 65 MB) once. The memory is written to a temporary folder that is
deleted when the script ends.
"""
import tempfile
from pathlib import Path

from opmem import Memory


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        path = str(Path(tmp) / "demo.db")
        with Memory(path=path) as mem:
            mem.add([{"role": "user", "content": "I adopted a dog named Biscuit in March."},
                     {"role": "assistant", "content": "Congratulations! Biscuit is a great name."}],
                    user_id="me", session_id="chat-1")
            mem.add([{"role": "user", "content": "My sister Lena moved to Lisbon last week."}],
                    user_id="me", session_id="chat-2")
            # You can also write the notes and names yourself; no model is then needed for them.
            mem.add("Yesterday I booked a flight to Osaka for 3 May.", user_id="me", session_id="trip",
                    notes=["Booked a flight to Osaka for 3 May (booked the day before this session)."],
                    names=["Osaka", "3 May"])
            mem.flush()                                  # wait for background indexing (optional)

            print("Search: what is my dog called?")
            for hit in mem.search("what is my dog called?", user_id="me", limit=3):
                print(f"  {hit['score']:.2f}  [{hit['session']}] {hit['quote']!r}")

            print("Recall: when do I fly to Osaka?")
            found = mem.recall("when do I fly to Osaka?", user_id="me", limit=2)
            for hit in found["results"]:
                print("  quote:", hit["quote"])
            for note in found["notes"]:
                print("  note: ", note["text"])

            print("Stats:", mem.stats("me"))
            print(mem.forget("me", session_id="chat-1"), "rounds deleted (session chat-1)")
            print("Sessions left:", [s["session_id"] for s in mem.export("me")["sessions"]])


if __name__ == "__main__":
    main()
