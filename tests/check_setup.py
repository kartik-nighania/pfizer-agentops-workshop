"""One command that gets this laptop ready for the workshop, and tells you what is still wrong.

    python tests/check_setup.py              # Windows: py tests\\check_setup.py
    python tests/check_setup.py --no-install # only check, change nothing

Run it with any Python 3.11+, from anywhere. It first sets up what is missing:
  1. creates the virtual environment (.venv) if there is none, and continues inside it
  2. installs the packages from requirements.txt if any is missing or the wrong version
  3. creates .env from .env.example if there is none (you still fill in the keys)
Then it checks, in order: Python version, the environment and pip, the packages, the keys in
.env, one tiny model call, the Langfuse connection, and the local ports + shared database the
scaling demo uses. Every check runs even if an earlier one fails, and every failed line says
what to do.
"""
import importlib.metadata as md
import importlib.util
import os
import re
import shutil
import socket
import sqlite3
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

results = []


def check(name, fn):
    try:
        detail = fn()
        results.append((True, name, detail or ""))
    except ModuleNotFoundError as e:
        results.append((False, name, f"needs the package '{e.name}' - fix the Packages line first"))
    except Exception as e:                       # report every failure, keep going
        results.append((False, name, str(e)[:300] if type(e) is RuntimeError else f"{type(e).__name__}: {str(e)[:300]}"))


def python_version():
    v = sys.version_info
    if v < (3, 11):
        raise RuntimeError(f"Python {v.major}.{v.minor} found - the workshop needs 3.11 or newer")
    return f"{v.major}.{v.minor}.{v.micro}"


WINDOWS = os.name == "nt"
PY = r".venv\Scripts\python" if WINDOWS else ".venv/bin/python"
MAKE_VENV = (r"py -m venv .venv   then   .venv\Scripts\activate.bat" if WINDOWS
             else "python3 -m venv .venv   then   source .venv/bin/activate")


def environment():
    """Is this Python an isolated environment, and can it install packages?"""
    in_venv = sys.prefix != sys.base_prefix
    in_conda = (Path(sys.prefix) / "conda-meta").exists()
    if not (in_venv or in_conda):
        if importlib.util.find_spec("venv") is None or importlib.util.find_spec("ensurepip") is None:
            raise RuntimeError("this Python cannot create virtual environments - reinstall Python from "
                               "python.org (on Ubuntu/Debian: sudo apt install python3-venv)")
        if (REPO_ROOT / ".venv").exists():
            raise RuntimeError(f"a .venv folder exists but you are not using it - run this as:  "
                               f"{PY} tests/check_setup.py")
        raise RuntimeError(f"no virtual environment - from the repo folder run:  {MAKE_VENV}   "
                           f"then   pip install -r requirements.txt")
    if importlib.util.find_spec("pip") is None:
        raise RuntimeError(f"pip is missing from this environment - run:  {sys.executable} -m ensurepip --upgrade")
    kind = "conda environment" if in_conda and not in_venv else "virtual environment"
    return f"{kind} at {sys.prefix} | pip {md.version('pip')}"


def package_problems():
    """(missing, wrong version, how many wanted) against requirements.txt."""
    importlib.invalidate_caches()
    wanted = {}
    for line in (REPO_ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines():
        line = line.split("#")[0].strip()
        if line:
            name, _, version = line.partition("==")
            wanted[name.strip()] = version.strip()      # "" = any version
    missing, wrong = [], []
    for name, version in wanted.items():
        try:
            found = md.version(name)
        except md.PackageNotFoundError:
            missing.append(name)
            continue
        if version and found != version:
            wrong.append(f"{name} {found} (want {version})")
    return missing, wrong, len(wanted)


def packages():
    missing, wrong, total = package_problems()
    if missing or wrong:
        parts = ([f"not installed: {', '.join(missing)}"] if missing else []) \
            + ([f"wrong version: {', '.join(wrong)}"] if wrong else [])
        raise RuntimeError(f"run:  {sys.executable} -m pip install -r requirements.txt   ->   " + " | ".join(parts))
    return f"{total} packages match requirements.txt"


def missing_keys():
    from app.config import REQUIRED_KEYS, load_env
    load_env()
    return [k for k in REQUIRED_KEYS if not os.environ.get(k) or "..." in os.environ[k]
            or os.environ[k].startswith("your-")]


def keys():
    missing = missing_keys()
    if missing:
        raise RuntimeError(f"not filled in: {', '.join(missing)}  ->  open {REPO_ROOT / '.env'} and add them")
    return f"model endpoint {os.environ['OPENAI_BASE_URL']} | Langfuse {os.environ['LANGFUSE_HOST']}"


def model_call():
    from openai import OpenAI

    from app.config import AGENT_MODEL
    if "OPENAI_API_KEY" in missing_keys():
        raise RuntimeError("skipped - fix the Keys line first")
    r = OpenAI().chat.completions.create(model=AGENT_MODEL, temperature=0,
                                         messages=[{"role": "user", "content": "Reply with exactly: pong"}])
    return f"{AGENT_MODEL} answered: {r.choices[0].message.content!r}"


def langfuse():
    from app.config import get_lf
    if any(k.startswith("LANGFUSE") for k in missing_keys()):
        raise RuntimeError("skipped - fix the Keys line first")
    lf = get_lf()
    if not lf.auth_check():
        raise RuntimeError("authentication failed - check the keys and the LANGFUSE_BASE_URL region")
    return "authenticated"


def _scale_config():
    """The scale_demo block of config.yaml (read with a fallback, so this works before pip install)."""
    text = (REPO_ROOT / "config.yaml").read_text(encoding="utf-8")
    try:
        import yaml
        return yaml.safe_load(text)["scale_demo"]
    except ImportError:
        block = text.split("scale_demo:", 1)[1]
        host = re.search(r"host:\s*(\S+)", block).group(1)
        router = int(re.search(r"router_port:\s*(\d+)", block).group(1))
        names = re.findall(r"name:\s*([\w-]+),\s*port:\s*(\d+)", block)
        return {"host": host, "router_port": router, "state_db": re.search(r"state_db:\s*(\S+)", block).group(1),
                "instances": [{"name": n, "port": int(p)} for n, p in names]}


def scale_ports():
    """Can the router and the app copies listen on their ports on this laptop?"""
    cfg = _scale_config()
    host = cfg["host"]
    ports = {"router": cfg["router_port"], **{i["name"]: i["port"] for i in cfg["instances"]}}
    if len(set(ports.values())) != len(ports):
        raise RuntimeError(f"two entries share a port in config.yaml (scale_demo): {ports}")
    problems = []
    for name, port in ports.items():
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.settimeout(0.5)
            if s.connect_ex((host, port)) == 0:
                problems.append(f"{port} ({name}) is in use - is the demo already running?")
                continue
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if not WINDOWS:                      # a just-closed port is still bindable on macOS / Linux
                s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                s.bind((host, port))
            except OSError as e:                 # e.g. a port range Windows has reserved
                problems.append(f"{port} ({name}) cannot be opened: {e.strerror or e}")
    if problems:
        raise RuntimeError("; ".join(problems) + "  ->  change the ports under scale_demo in config.yaml")
    return f"free on {host}: " + ", ".join(f"{p} ({n})" for n, p in ports.items())


def shared_database():
    """Can two programs share one SQLite file in the data folder? (write-ahead mode, as the demo uses)"""
    folder = (REPO_ROOT / _scale_config()["state_db"]).parent
    probe = folder / "check_setup_probe.sqlite"
    try:
        a = sqlite3.connect(probe, timeout=5)
        mode = a.execute("PRAGMA journal_mode=WAL").fetchone()[0]
        a.execute("CREATE TABLE IF NOT EXISTS t (x)")
        a.execute("INSERT INTO t VALUES (1)")
        a.commit()
        b = sqlite3.connect(probe, timeout=5)    # a second connection, like the second app copy
        seen = b.execute("SELECT COUNT(*) FROM t").fetchone()[0]
        a.close()
        b.close()
    finally:
        for f in folder.glob("check_setup_probe.sqlite*"):
            f.unlink()
    if mode != "wal" or seen != 1:
        raise RuntimeError(f"shared SQLite file did not work in {folder} (mode {mode}) - is the repo on a "
                           f"network or synced drive? Move it to a local folder")
    return f"SQLite {sqlite3.sqlite_version}, write-ahead mode works in {folder.name}/"


VENV_PY = REPO_ROOT / ".venv" / ("Scripts/python.exe" if WINDOWS else "bin/python")
ACTIVATE = r".venv\Scripts\activate.bat" if WINDOWS else "source .venv/bin/activate"
INSIDE = "CHECK_SETUP_INSIDE_VENV"       # set when this script restarts itself inside .venv


def say(text):
    print(f"[setup] {text}", flush=True)


def prepare():
    """Create what is missing: the environment, the packages, the .env file. Never raises."""
    isolated = sys.prefix != sys.base_prefix or (Path(sys.prefix) / "conda-meta").exists()
    if not isolated and sys.version_info >= (3, 11):
        if not VENV_PY.exists():
            say(f"no virtual environment yet - creating {REPO_ROOT / '.venv'} (about a minute) ...")
            done = subprocess.run([sys.executable, "-m", "venv", str(REPO_ROOT / ".venv")])
            if done.returncode != 0 or not VENV_PY.exists():
                say("could not create the virtual environment - the Environment line below says what to do")
                return
        say("continuing inside .venv ...")
        code = subprocess.call([str(VENV_PY), str(Path(__file__).resolve()), *sys.argv[1:]],
                               env={**os.environ, INSIDE: "1"})
        sys.exit(code)
    if isolated:
        missing, wrong, _ = package_problems()
        if missing or wrong:
            say(f"installing packages from requirements.txt ({len(missing)} missing, {len(wrong)} wrong version) - "
                f"a few minutes the first time ...")
            done = subprocess.run([sys.executable, "-m", "pip", "install", "--disable-pip-version-check",
                                   "-r", str(REPO_ROOT / "requirements.txt")])
            if done.returncode != 0:
                say("pip could not install everything - read its error above (on a company network this is "
                    "usually the proxy or the package index; ask your instructor for the pip settings)")
    env_file, example = REPO_ROOT / ".env", REPO_ROOT / ".env.example"
    if not env_file.exists() and example.exists():
        shutil.copyfile(example, env_file)
        say("created .env from .env.example - open it and fill in your keys, then run this again")


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if "--no-install" not in sys.argv:
        prepare()
    check("Python version", python_version)
    check("Environment", environment)
    check("Packages", packages)
    check("Keys in .env", keys)
    check("Model call", model_call)
    check("Langfuse", langfuse)
    check("Demo ports", scale_ports)
    check("Shared database", shared_database)
    print()
    for ok, name, detail in results:
        print(f"  {'OK  ' if ok else 'FAIL'}  {name:<16} {detail}")
    failed = [name for ok, name, _ in results if not ok]
    print("\nAll checks passed - you are ready." if not failed else f"\n{len(failed)} check(s) failed: {', '.join(failed)}")
    if os.environ.get(INSIDE):
        print(f"\nThe environment lives in .venv - to use it in this terminal:  {ACTIVATE}\n"
              f"In VS Code / Cursor pick .venv as the Python interpreter and as the notebook kernel.")
    sys.exit(1 if failed else 0)
