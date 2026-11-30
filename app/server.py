"""One copy of the Vaccine Operations Assistant as a web server (the scaling module).

    python -m app.server --name app-1 --port 8101

The server keeps NOTHING in memory between requests: the conversation is saved as LangGraph
checkpoints in the shared SQLite file (config.yaml: scale_demo.state_db), keyed by thread_id.
Start a second copy on another port and either one can continue any conversation.
Normally you do not start this by hand - `python -m app.router` starts the copies for you.
"""
import argparse
import os
import sqlite3
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from app.config import CONFIG, REPO_ROOT, load_env

SCALE = CONFIG["scale_demo"]
STATE_DB = REPO_ROOT / SCALE["state_db"]


def _db():
    from app.db import shared_db
    return shared_db(STATE_DB)


class ChatRequest(BaseModel):
    thread_id: str = Field(min_length=1, max_length=80)
    coordinator_id: str = Field(pattern=r"^COORD-\d{4}$")
    message: str = Field(min_length=1, max_length=4000)


def _clean(text) -> str:
    """Message text for display: drop the '(authenticated coordinator_id: ...)' line we append."""
    text = text if isinstance(text, str) else str(text)
    return text.split("\n\n(authenticated coordinator_id:")[0]


def build_app(name: str) -> FastAPI:
    state = {"started": time.time(), "requests": 0, "graph": None}

    @asynccontextmanager
    async def lifespan(_app):
        from langgraph.checkpoint.sqlite import SqliteSaver

        from app import agent
        from app.db import DEVIATIONS, init_shared_db
        load_env()
        STATE_DB.parent.mkdir(parents=True, exist_ok=True)
        init_shared_db(STATE_DB)               # safe when several copies start at the same moment
        with _db() as c:                       # which copy answered which turn - also in the shared file
            c.execute("CREATE TABLE IF NOT EXISTS turns (thread_id TEXT, at TEXT, instance TEXT, coordinator_id TEXT, "
                      "question TEXT, answer TEXT, route TEXT, trace_id TEXT, trace_url TEXT, latency_s REAL)")
        DEVIATIONS.attach(STATE_DB)            # deviation reports: shared, not in this process
        conn = sqlite3.connect(str(STATE_DB), check_same_thread=False, timeout=30)
        conn.execute("PRAGMA busy_timeout=30000")
        saver = SqliteSaver(conn)
        for attempt in range(60):              # creating its tables can collide with another copy starting
            try:
                saver.setup()
                break
            except sqlite3.OperationalError:
                if attempt == 59:
                    raise
                time.sleep(0.25)
        agent.use_checkpointer(saver)          # conversation state: shared, not in this process
        state["graph"] = agent.get_agent()     # build once at start-up ("deploy")
        print(f"[{name}] ready - shared database: {STATE_DB}", flush=True)
        yield
        from app.config import get_lf
        get_lf().flush()
        conn.close()

    app = FastAPI(title=f"Vaccine Operations Assistant - {name}", lifespan=lifespan)

    def _thread(thread_id):
        return {"configurable": {"thread_id": thread_id}}

    @app.get("/health")
    def health():
        return {"instance": name, "pid": os.getpid(), "uptime_s": round(time.time() - state["started"]),
                "requests_served": state["requests"], "state_db": str(STATE_DB)}

    @app.post("/shutdown")
    def shutdown():
        """Stop this copy (used by the router to clear a copy left over from an earlier run)."""
        import threading
        print(f"[{name}] shutting down on request", flush=True)
        threading.Timer(0.3, lambda: os._exit(0)).start()
        return {"instance": name, "stopping": True}

    @app.post("/chat")
    def chat(req: ChatRequest):
        from app.agent import run_agent
        from app.config import get_lf
        state["requests"] += 1
        print(f"[{name}] thread {req.thread_id}: {req.message[:70]!r}", flush=True)
        try:
            out = run_agent(req.message, req.coordinator_id, thread_id=req.thread_id,
                            tags=["scale-demo", f"instance:{name}"])
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"{type(e).__name__}: {e}")
        get_lf().flush()
        with _db() as c:
            c.execute("INSERT INTO turns VALUES (?,?,?,?,?,?,?,?,?,?)",
                      (req.thread_id, datetime.now(timezone.utc).isoformat(), name, req.coordinator_id, req.message,
                       out["answer"], ", ".join(out["route"]), out["trace_id"], out["url"], out["latency_s"]))
        return {"instance": name, "thread_id": req.thread_id, "answer": out["answer"], "route": out["route"],
                "tools": [t["name"] for t in out["tool_calls"]], "messages_in_thread": out["n_messages"],
                "latency_s": out["latency_s"], "trace_url": out["url"]}

    @app.get("/threads/{thread_id}")
    def thread(thread_id: str):
        """The conversation as stored in the shared database - identical whichever copy you ask."""
        with _db() as c:
            rows = c.execute("SELECT at, instance, question, answer, route, trace_url, latency_s FROM turns "
                             "WHERE thread_id = ? ORDER BY at", (thread_id,)).fetchall()
        snap = state["graph"].get_state(_thread(thread_id))
        return {"read_by": name, "thread_id": thread_id,
                "messages_in_checkpoint": len(snap.values.get("messages", [])) if snap.values else 0,
                "turns": [dict(zip(("at", "instance", "question", "answer", "route", "trace_url", "latency_s"), r))
                          for r in rows]}

    def _summary(s):
        msgs = s.values.get("messages", []) if s.values else []
        return {"checkpoint_id": s.config["configurable"]["checkpoint_id"], "created_at": s.created_at,
                "step": (s.metadata or {}).get("step"), "next": list(s.next), "messages": len(msgs)}

    @app.get("/threads/{thread_id}/checkpoints")
    def checkpoints(thread_id: str, limit: int = 40):
        """Every saved step of the thread, newest first."""
        hist = state["graph"].get_state_history(_thread(thread_id), limit=limit)
        return {"read_by": name, "thread_id": thread_id, "checkpoints": [_summary(s) for s in hist]}

    @app.get("/threads/{thread_id}/checkpoints/{checkpoint_id}")
    def checkpoint(thread_id: str, checkpoint_id: str):
        """Time-travel: the full state as it was at one saved step."""
        cfg = {"configurable": {"thread_id": thread_id, "checkpoint_id": checkpoint_id}}
        s = state["graph"].get_state(cfg)
        if not s.values:
            raise HTTPException(status_code=404, detail="no such checkpoint")
        msgs = [{"type": m.type, "name": getattr(m, "name", None), "content": _clean(m.content)[:600],
                 "tool_calls": [t["name"] for t in (getattr(m, "tool_calls", None) or [])]}
                for m in s.values.get("messages", [])]
        return {"read_by": name, **_summary(s), "route_so_far": s.values.get("visited", []), "state_messages": msgs}

    return app


def main():
    import uvicorn
    ap = argparse.ArgumentParser(description="One copy of the Vaccine Operations Assistant")
    ap.add_argument("--name", default="app-1")
    ap.add_argument("--port", type=int, default=None, help="default: the port for this name in config.yaml")
    args = ap.parse_args()
    port = args.port or next((i["port"] for i in SCALE["instances"] if i["name"] == args.name), None)
    if port is None:
        raise SystemExit(f"no port for '{args.name}': pass --port or add it to scale_demo.instances in config.yaml")
    uvicorn.run(build_app(args.name), host=SCALE["host"], port=port, log_level="warning")


if __name__ == "__main__":
    main()
