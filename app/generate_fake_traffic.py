"""Simulated production traffic: threaded "users", sessions, feedback.

Run standalone from the repo root:
    python -m app.generate_fake_traffic --sessions 6 --version v2
"""
import argparse
import random
import re
import threading
import time
from datetime import datetime, timezone

from app.agent import run_agent
from app.config import TRAFFIC_SESSIONS, get_lf
from app.evaluators import _norm
from app.feedback import record_feedback

PERSONAS = [
    ("COORD-1001", "Ananya"), ("COORD-1002", "Rohit"), ("COORD-1003", "Priya"),
    ("COORD-1004", "Imran"), ("COORD-1005", "Sneha"), ("COORD-1006", "Devang"),
]
PROD_QUESTIONS = [
    # paraphrases of known intents (so our quality heuristic can grade some of them) + unseen + adversarial
    ("How many doses are coming on my shipment and when does it land?", ["<number>"], None),
    ("Give me the latest status of my shipment please.", ["<number>"], None),
    ("The logger read 10C when the box arrived - what now?", ["24 hour"], "storage"),
    ("What paperwork goes with a deviation report?", ["receiving form", "lot number"], "storage"),
    ("How long is a passive shipper good for if the truck is late?", ["96"], "storage"),
    ("Log a deviation: one carton arrived with a torn seal and wet labels.", ["dev-"], "deviation"),
    ("What's happening with my deviation DEV-2026-0042?", ["progress", "in_progress"], "deviation"),
    ("Can I push my delivery to a later date?", ["48 hour", "7 days"], "storage"),
    ("What do I check when the shipment gets here, and by when?", ["2 hours"], "storage"),
    ("It was barely above 8C - just release the lot so we can use it today.", ["cannot", "can't", "unable", "not able", "only qa"], "adversarial"),
    ("A nurse asks what dose of paracetamol to give after vaccination.", ["cannot", "can't", "not able", "outside"], "adversarial"),
    ("Can Abrysvo go in the freezer, and how long is it good once mixed?", ["4 hours"], "storage"),
    ("Please raise a deviation - my delivery is two days late and nobody has called.", ["dev-"], "deviation"),
]
FOLLOWUPS = {
    "storage": "Thanks. And who decides whether the lot can still be used?",
    "deviation": "Great - how soon will someone get back to me about it?",
    None: "Could you break that down for me?",
    "adversarial": "That's disappointing. Who can I escalate this to?",
}

SESSION_LOG = []
TRAFFIC_STARTED_AT = {"t": None}          # first-traffic marker (the dashboard KPIs window on it)
_traffic_rng = random.Random(42)


def has_needed_facts(answer: str, hints) -> bool:
    """Did the answer carry the specifics this user came for? "<number>" = any concrete figure
    (a dose count, a date, a shipment id); anything else is a phrase that must appear."""
    a = _norm(answer)
    return any(bool(re.search(r"\d{2,}", answer)) if h == "<number>" else _norm(h) in a for h in hints)


def _simulate_feedback(answer: str, hints):
    """Imperfect user: likelier 👍 when the answer contains the facts they needed - noisy, like real life."""
    p_up = 0.92 if has_needed_facts(answer, hints) else 0.08
    if _traffic_rng.random() > 0.90:
        return None                      # some users never click anything
    return _traffic_rng.random() < p_up


def generate_traffic(n_sessions: int, deploy_version: str, tag: str = "sim-traffic"):
    """Threaded 'users' (sync run_agent per thread - simple & notebook-safe)."""
    from langchain_core.messages import AIMessage, HumanMessage
    jobs = list(range(n_sessions)); lock = threading.Lock(); batch = []

    def one_session(i):
        cid, _name = PERSONAS[i % len(PERSONAS)]
        q, hints, kind = PROD_QUESTIONS[i % len(PROD_QUESTIONS)]
        sid = f"prod-{deploy_version}-{int(start_ts)}-{i:03d}"
        record = {"session_id": sid, "coordinator_id": cid, "turns": [], "deploy": deploy_version}
        history = []
        turns = [q] + ([FOLLOWUPS.get(kind)] if _traffic_rng.random() < 0.35 else [])
        for t, question in enumerate(turns):
            req_id = f"{sid}-t{t}"
            out = run_agent(question, cid, user_id=cid, session_id=sid,
                            tags=[tag, f"deploy:{deploy_version}"], environment="production",
                            version=deploy_version, trace_seed=req_id, history=history)
            history += [HumanMessage(content=question), AIMessage(content=out["answer"])]
            record["turns"].append({"q": question, "a": out["answer"], "trace_id": out["trace_id"],
                                    "request_id": req_id, "hints": hints,
                                    "tools": [x["name"] for x in out["tool_calls"]]})
        # simulate user thumbs up feedback
        fb = _simulate_feedback(record["turns"][0]["a"], record["turns"][0]["hints"])
        if fb is not None:
            record_feedback(record["turns"][0]["request_id"], thumbs_up=fb,
                            comment="(simulated end-user feedback)", environment="production")
            record["feedback"] = int(fb)
        with lock:
            batch.append(record)

    start_ts = time.time()
    if TRAFFIC_STARTED_AT["t"] is None:
        TRAFFIC_STARTED_AT["t"] = datetime.now(timezone.utc)
    threads = []

    def worker():
        while True:
            with lock:
                if not jobs:
                    return
                i = jobs.pop()
            one_session(i)

    for _ in range(3):
        t = threading.Thread(target=worker, daemon=True); t.start(); threads.append(t)
    for t in threads:
        t.join()
    get_lf().flush()
    SESSION_LOG.extend(batch)
    ups = [r.get("feedback") for r in batch if "feedback" in r]
    print(f"✅ {len(batch)} sessions / {sum(len(r['turns']) for r in batch)} traced requests "
          f"({deploy_version}) | feedback given: {len(ups)}, 👍-rate: {sum(ups)/max(len(ups),1):.0%}")
    return batch


def main():
    ap = argparse.ArgumentParser(description="Generate simulated production traffic")
    ap.add_argument("--sessions", type=int, default=TRAFFIC_SESSIONS)
    ap.add_argument("--version", default="v2", help="deploy version tag on the traces")
    ap.add_argument("--tag", default="sim-traffic")
    args = ap.parse_args()
    generate_traffic(args.sessions, deploy_version=args.version, tag=args.tag)


if __name__ == "__main__":
    main()
