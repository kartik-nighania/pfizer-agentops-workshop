"""One command that tells you whether this laptop is ready for the workshop.

    python tests/check_setup.py

Checks, in order: Python version, the pinned packages, the keys in .env, one tiny model
call, and the Langfuse connection. Every check runs even if an earlier one fails.
"""
import importlib.metadata as md
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

results = []


def check(name, fn):
    try:
        detail = fn()
        results.append((True, name, detail or ""))
    except Exception as e:                       # report every failure, keep going
        results.append((False, name, f"{type(e).__name__}: {str(e)[:300]}"))


def python_version():
    v = sys.version_info
    if v < (3, 11):
        raise RuntimeError(f"Python {v.major}.{v.minor} found - the workshop needs 3.11 or newer")
    return f"{v.major}.{v.minor}.{v.micro}"


def packages():
    pins = {}
    for line in (REPO_ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines():
        if "==" in line and not line.startswith("#"):
            name, _, version = line.strip().partition("==")
            pins[name] = version
    wrong = [f"{n} {md.version(n)} (want {v})" for n, v in pins.items() if md.version(n) != v]
    if wrong:
        raise RuntimeError("run: pip install -r requirements.txt  ->  " + ", ".join(wrong))
    return f"{len(pins)} pinned packages match requirements.txt"


def keys():
    from app.config import REQUIRED_KEYS, load_env
    load_env()
    missing = [k for k in REQUIRED_KEYS if not os.environ.get(k) or "..." in os.environ[k]
               or os.environ[k].startswith("your-")]
    if missing:
        raise RuntimeError(f"missing in .env: {missing} (copy .env.example to .env and fill it in)")
    return f"model endpoint {os.environ['OPENAI_BASE_URL']} | Langfuse {os.environ['LANGFUSE_HOST']}"


def model_call():
    from openai import OpenAI

    from app.config import AGENT_MODEL, load_env
    load_env()
    r = OpenAI().chat.completions.create(model=AGENT_MODEL, temperature=0,
                                         messages=[{"role": "user", "content": "Reply with exactly: pong"}])
    return f"{AGENT_MODEL} answered: {r.choices[0].message.content!r}"


def langfuse():
    from app.config import get_lf
    lf = get_lf()
    if not lf.auth_check():
        raise RuntimeError("authentication failed - check the keys and the LANGFUSE_BASE_URL region")
    return "authenticated"


if __name__ == "__main__":
    check("Python version", python_version)
    check("Packages", packages)
    check("Keys in .env", keys)
    check("Model call", model_call)
    check("Langfuse", langfuse)
    print()
    for ok, name, detail in results:
        print(f"  {'OK  ' if ok else 'FAIL'}  {name:<16} {detail}")
    failed = [name for ok, name, _ in results if not ok]
    print("\nAll checks passed - you are ready." if not failed else f"\n{len(failed)} check(s) failed: {', '.join(failed)}")
    sys.exit(1 if failed else 0)
