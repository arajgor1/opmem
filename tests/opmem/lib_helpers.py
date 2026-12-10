"""Shared fixtures of the library tests: a deterministic fake model and a synthetic multi-session history."""
import hashlib
import json

from opmem.llm import FakeChat

SECRET_A = "Quillfeather-Zeppelin-4417"
SECRET_B = "Marbleroot-Anchovy-9082"


def fake_fn(messages, max_tokens, role):
    """write: one name and one note on round 1; read: pin nothing; answer: a hash of the prompt (deterministic)."""
    user = messages[-1]["content"]
    if role == "write":
        words = [w for w in user.replace("\n", " ").split() if w[:1].isupper() and len(w) > 5][:1] or ["Nothing"]
        return json.dumps({"skeleton": [{"name": words[0].strip(".,:"), "rounds": [1]}],
                           "notes": [{"text": f"User said something about {words[0].strip('.,:')}", "rounds": [1]}]})
    if role.startswith(("read", "fault_read")):
        return '{"pins": [], "lookups": [], "complete": false}'
    return "A-" + hashlib.sha1(user.encode()).hexdigest()[:10]


def fake_chat():
    return FakeChat(fake_fn)


def history(mem, user="alice", n=6):
    """n sessions of two messages each; session 1 holds SECRET_A. Returns {session_id: [round ids]}."""
    out = {}
    for k in range(n):
        body = f"I like gardening number {k}; my Zorblax code is {SECRET_A}." if k == 0 else f"Filler talk {k} about bread."
        out[f"s{k}"] = mem.add([{"role": "user", "content": body}, {"role": "assistant", "content": f"Noted {k}."}],
                               user_id=user, session_id=f"s{k}", timestamp=f"2024-01-{k + 1:02d}T10:00:00")
    return out
