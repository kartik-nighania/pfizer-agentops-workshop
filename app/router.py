"""The router of the scaling module: a tiny load balancer plus the chat page.

    python -m app.router              # starts the app copies from config.yaml, then the router
    python -m app.router --no-spawn   # router only - you start each `python -m app.server` yourself

Open http://127.0.0.1:8100 (config.yaml: scale_demo.router_port). The page lets you send each
message to a copy of your choice, or let the router pick (round-robin over the healthy copies),
and stop / start a copy to watch the conversation carry on. The router keeps no conversation
state either - everything it shows is read back from an app copy, which reads the shared database.
"""
import argparse
import atexit
import itertools
import socket
import subprocess
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path

import requests
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from app.config import CONFIG, REPO_ROOT

SCALE = CONFIG["scale_demo"]
HOST = SCALE["host"]
INSTANCES = {i["name"]: i["port"] for i in SCALE["instances"]}
PAGE = Path(__file__).with_name("chat_page.html")

# Calls to the app copies stay on this laptop: never send them through a corporate proxy.
http = requests.Session()
http.trust_env = False

PROCS: dict = {}            # name -> Popen, only for copies this router started
_round_robin = itertools.count()
_last_served: dict = {}     # thread_id -> the copy that answered its previous turn (a routing hint, not state)


def log(text):
    print(f"[router] {time.strftime('%H:%M:%S')}  {text}", flush=True)


def pick(thread_id, up):
    """The router's choice: the healthy copy that did NOT answer this thread's previous turn,
    so a conversation visibly hops between copies. Any healthy copy would be correct."""
    others = [n for n in up if n != _last_served.get(thread_id)]
    pool = others or up
    return pool[next(_round_robin) % len(pool)]


def url(name, path=""):
    return f"http://{HOST}:{INSTANCES[name]}{path}"


def port_free(port) -> bool:
    """Nothing is listening on the port (a connect test behaves the same on macOS and Windows)."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.5)
        return s.connect_ex((HOST, port)) != 0


def health(name):
    try:
        r = http.get(url(name, "/health"), timeout=1.5)
        return r.json() if r.ok else None
    except requests.RequestException:
        return None


def start_instance(name):
    if name in PROCS and PROCS[name].poll() is None:
        return
    if health(name):                # a copy left over from an earlier run: ask it to stop, then start fresh
        print(f"[router] {name} is still running from an earlier run - restarting it", flush=True)
        try:
            http.post(url(name, "/shutdown"), timeout=3)
        except requests.RequestException:
            pass
        for _ in range(40):
            if port_free(INSTANCES[name]):
                break
            time.sleep(0.25)
    if not port_free(INSTANCES[name]):
        raise RuntimeError(f"port {INSTANCES[name]} for {name} is already in use - "
                           f"change it under scale_demo.instances in config.yaml")
    PROCS[name] = subprocess.Popen([sys.executable, "-m", "app.server", "--name", name,
                                    "--port", str(INSTANCES[name])], cwd=str(REPO_ROOT))


def stop_instance(name):
    p = PROCS.get(name)
    if p and p.poll() is None:
        p.terminate()
        try:
            p.wait(timeout=10)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait(timeout=5)


def stop_all():
    for name in list(PROCS):
        stop_instance(name)


def wait_healthy(names, timeout):
    deadline, pending = time.time() + timeout, set(names)
    while pending and time.time() < deadline:
        for name in list(pending):
            if health(name):
                pending.discard(name)
                print(f"[router] {name} is up at {url(name)}", flush=True)
            elif name in PROCS and PROCS[name].poll() is not None:
                raise RuntimeError(f"{name} stopped while starting - read its error above")
        time.sleep(0.5)
    if pending:
        raise RuntimeError(f"{sorted(pending)} did not report healthy within {timeout}s")


class ChatIn(BaseModel):
    thread_id: str
    coordinator_id: str
    message: str
    target: str = "auto"        # "auto" = the router picks, or the name of one copy


def build_router(managed: bool) -> FastAPI:
    @asynccontextmanager
    async def lifespan(_app):
        yield
        stop_all()              # however the router is stopped, its app copies stop with it

    app = FastAPI(title="Vaccine Operations Assistant - router", lifespan=lifespan)

    @app.get("/", response_class=HTMLResponse)
    def page():
        return PAGE.read_text(encoding="utf-8")

    @app.get("/api/status")
    def status():
        out = []
        for name, port in INSTANCES.items():
            h = health(name)
            out.append({"name": name, "port": port, "up": bool(h), "health": h,
                        "can_control": managed and name in PROCS})
        from app.db import COORDINATORS
        return {"instances": out, "managed": managed, "state_db": SCALE["state_db"],
                "coordinators": [{"id": k, "name": v.get("name", "")} for k, v in COORDINATORS.items()]}

    def healthy():
        return [n for n in INSTANCES if health(n)]

    def any_healthy():
        up = healthy()
        if not up:
            raise HTTPException(status_code=503, detail="no app copy is running")
        return up[0]

    @app.post("/api/chat")
    def chat(body: ChatIn):
        up = healthy()
        if body.target == "auto":
            if not up:
                raise HTTPException(status_code=503, detail="no app copy is running - start one")
            name = pick(body.thread_id, up)
        elif body.target in INSTANCES:
            name = body.target
            if name not in up:
                raise HTTPException(status_code=503, detail=f"{name} is not running - pick another copy, "
                                                            f"or let the router choose")
        else:
            raise HTTPException(status_code=400, detail=f"unknown target {body.target!r}")
        who = "router's choice" if body.target == "auto" else "chosen on the page"
        log(f"{body.thread_id}  ->  {name}  ({who})  {body.message[:60]!r}")
        try:
            r = http.post(url(name, "/chat"), json=body.model_dump(exclude={"target"}),
                          timeout=SCALE["request_timeout_s"])
        except requests.RequestException as e:
            log(f"{body.thread_id}  <-  {name}  FAILED: {type(e).__name__}")
            raise HTTPException(status_code=502, detail=f"{name} did not answer: {type(e).__name__}")
        if not r.ok:
            log(f"{body.thread_id}  <-  {name}  error {r.status_code}")
            raise HTTPException(status_code=r.status_code, detail=r.json().get("detail", r.text))
        out = r.json()
        _last_served[body.thread_id] = name
        log(f"{body.thread_id}  <-  {name}  answered in {out['latency_s']}s  "
            f"(route: {', '.join(out['route']) or 'direct reply'})")
        return {**out, "chosen_by": "router" if body.target == "auto" else "you"}

    def read(path):
        r = http.get(url(any_healthy(), path), timeout=30)
        if not r.ok:
            raise HTTPException(status_code=r.status_code, detail=r.json().get("detail", r.text))
        return r.json()

    @app.get("/api/threads/{thread_id}")
    def thread(thread_id: str):
        return read(f"/threads/{thread_id}")

    @app.get("/api/threads/{thread_id}/checkpoints")
    def checkpoints(thread_id: str):
        return read(f"/threads/{thread_id}/checkpoints")

    @app.get("/api/threads/{thread_id}/checkpoints/{checkpoint_id}")
    def checkpoint(thread_id: str, checkpoint_id: str):
        return read(f"/threads/{thread_id}/checkpoints/{checkpoint_id}")

    @app.post("/api/instances/{name}/{action}")
    def control(name: str, action: str):
        if not managed or name not in INSTANCES:
            raise HTTPException(status_code=400, detail="this router did not start that copy")
        log(f"{action} {name}  (requested on the page)")
        if action == "stop":
            stop_instance(name)
        elif action == "start":
            try:
                start_instance(name)
                wait_healthy([name], SCALE["startup_timeout_s"])
            except RuntimeError as e:
                raise HTTPException(status_code=500, detail=str(e))
        else:
            raise HTTPException(status_code=400, detail="action must be stop or start")
        return {"name": name, "up": bool(health(name))}

    return app


def main():
    import uvicorn
    ap = argparse.ArgumentParser(description="Router + chat page for the scaling module")
    ap.add_argument("--no-spawn", action="store_true", help="do not start the app copies (you run them yourself)")
    ap.add_argument("--no-browser", action="store_true", help="do not open the chat page in the browser")
    args = ap.parse_args()
    port = SCALE["router_port"]
    if not port_free(port):
        raise SystemExit(f"port {port} is already in use - change scale_demo.router_port in config.yaml")
    try:
        if not args.no_spawn:
            atexit.register(stop_all)
            print(f"[router] starting {len(INSTANCES)} app copies: {', '.join(INSTANCES)} ...", flush=True)
            for name in INSTANCES:
                start_instance(name)
            wait_healthy(INSTANCES, SCALE["startup_timeout_s"])
        page = f"http://{HOST}:{port}"
        line = "=" * 64
        rows = [("Chat page (router)", page)] + [(f"App copy {n}", url(n)) for n in INSTANCES] \
            + [("Shared database", SCALE["state_db"])]
        print("\n" + line + "\n  Vaccine Operations Assistant - two apps, one conversation\n" + line, flush=True)
        for label, value in rows:
            print(f"  {label:<22}{value}", flush=True)
        print(line + f"\n  Open the chat page: {page}\n  Stop everything:    Ctrl+C in this window\n" + line + "\n",
              flush=True)
        if not args.no_browser:
            import threading
            import webbrowser
            threading.Timer(1.0, lambda: webbrowser.open(page)).start()
        uvicorn.run(build_router(managed=not args.no_spawn), host=HOST, port=port, log_level="warning")
    except RuntimeError as e:
        raise SystemExit(f"[router] {e}")
    finally:
        stop_all()


if __name__ == "__main__":
    main()
