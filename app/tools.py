"""Tools (the specialists' hands): shipment lookups, the storage-rules retriever, and the
deviation-desk tools."""
import json
import math
import random
import re
import time
from collections import Counter

from langchain.tools import tool
from pydantic import ValidationError

from app.config import get_lf
from app.db import COORDINATORS, DEVIATIONS, SHIPMENTS, STORAGE_KB, DeviationRequest

FLAKY_MODE = {"on": False, "fail_rate": 0.6}   # the tracing notebook flips this on for the timeout/retry demo
_flaky_rng = random.Random(7)


class TfidfRetriever:
    def __init__(self, docs: dict):
        self.ids = list(docs)
        self.tokenized = {i: self._tok(docs[i]) for i in self.ids}
        self.df = Counter(t for toks in self.tokenized.values() for t in set(toks))
        self.n = len(self.ids)

    @staticmethod
    def _tok(text):
        return re.findall(r"[a-z0-9%]+", text.lower())

    def _vec(self, toks):
        tf = Counter(toks)
        return {t: (1 + math.log(c)) * math.log(1 + self.n / (1 + self.df.get(t, 0))) for t, c in tf.items()}

    def search(self, query: str, k: int = 3):
        qv = self._vec(self._tok(query))
        scores = {}
        for i in self.ids:
            dv = self._vec(self.tokenized[i])
            dot = sum(qv[t] * dv.get(t, 0) for t in qv)
            norm = math.sqrt(sum(v * v for v in qv.values())) * math.sqrt(sum(v * v for v in dv.values()))
            scores[i] = dot / norm if norm else 0.0
        top = sorted(scores, key=scores.get, reverse=True)[:k]
        return [(i, round(scores[i], 3), STORAGE_KB[i]) for i in top]


retriever = TfidfRetriever(STORAGE_KB)


@tool
def get_coordinator(coordinator_id: str) -> str:
    """Look up a site coordinator's profile (name, site, contact details, employee id, shipment ids)."""
    c = COORDINATORS.get(coordinator_id)
    if not c:
        return f"ERROR: no coordinator with id {coordinator_id}"
    return json.dumps({"coordinator_id": coordinator_id, **c})


@tool
def get_shipment_summary(shipment_id: str) -> str:
    """Get a shipment's summary: product, doses, origin, destination, carrier, dispatch date, ETA,
    storage band and current status."""
    s = SHIPMENTS.get(shipment_id)
    if not s:
        return f"ERROR: no shipment with id {shipment_id}"
    return json.dumps({"shipment_id": shipment_id, **{k: v for k, v in s.items() if k != "temp_log"}})


def _fetch_temperature_log(shipment_id: str) -> str:
    """Simulated carrier data-logger call - times out sometimes when FLAKY_MODE is on."""
    s = SHIPMENTS.get(shipment_id)
    if not s or s["status"].startswith("delivered"):
        return f"ERROR: no active shipment with id {shipment_id}"
    if FLAKY_MODE["on"] and _flaky_rng.random() < FLAKY_MODE["fail_rate"]:
        time.sleep(1.0)
        raise TimeoutError("carrier data-logger service timed out after 1000ms")
    return json.dumps({"shipment_id": shipment_id, "storage_band": s["storage_band"], "readings": s["temp_log"]})


@tool
def get_temperature_log(shipment_id: str) -> str:
    """Get the data-logger readings for a shipment: min/max temperature (Celsius) at each checkpoint."""
    # Timeout-and-retry made VISIBLE: each attempt is its own span; failures carry level=ERROR.
    lf = get_lf()
    for attempt in (1, 2, 3):
        with lf.start_as_current_observation(as_type="span", name=f"temperature-log-attempt-{attempt}",
                                             input={"shipment_id": shipment_id}) as sp:
            try:
                data = _fetch_temperature_log(shipment_id)
                sp.update(output="ok")
                return data
            except TimeoutError as e:
                sp.update(level="ERROR", status_message=str(e), output={"error": str(e)})
                if attempt == 3:
                    return "ERROR: data-logger service unavailable after 3 attempts - please try again later"
                time.sleep(0.4 * attempt)   # backoff before retrying


@tool
def create_deviation_report(coordinator_id: str, category: str, description: str) -> str:
    """Raise a deviation report. category must be one of: temperature_excursion, delivery_delay,
    damaged_shipment, dose_count_mismatch, other. description must be at least 15 characters."""
    try:
        req = DeviationRequest(coordinator_id=coordinator_id, category=category, description=description)
    except ValidationError as e:
        return f"ERROR: invalid deviation report: {e.errors()[0]['msg']} (field: {e.errors()[0]['loc']})"
    rid = f"DEV-2026-{500 + len(DEVIATIONS):04d}"   # id derived from the table — no counter state
    DEVIATIONS[rid] = {**req.model_dump(), "status": "open", "created": "2026-07-20", "owner": "L1-ops-desk"}
    return json.dumps({"report_id": rid, "status": "open",
                       "sla": "acknowledged in 4 hours, closure target 5 working days",
                       "attach": "data-logger download (PDF), photos of the shipper and labels, "
                                 "the receiving form; the lot number is mandatory"})


@tool
def get_deviation_status(report_id: str) -> str:
    """Check the status of an existing deviation report by its DEV- id."""
    t = DEVIATIONS.get(report_id)
    if not t:
        return f"ERROR: no deviation report {report_id}"
    return json.dumps({"report_id": report_id, **t})


@tool
def search_storage_kb(query: str) -> str:
    """Search the storage and handling knowledge base. Returns the top-3 rules for the query."""
    # We wrap the retrieval in a dedicated 'retriever' observation so retrievals are
    # first-class citizens in the trace - filterable, chartable, and scorable on their own.
    lf = get_lf()
    with lf.start_as_current_observation(as_type="retriever", name=RETRIEVER_NAME,
                                         input={"query": query, "top_k": 3}) as ret:
        hits = retriever.search(query, k=3)
        chunks = [f"[{pid}] {text}" for pid, _score, text in hits]
        ret.update(output={"chunks": chunks, "scores": {pid: s for pid, s, _ in hits}})
    return "\n---\n".join(chunks)


RETRIEVER_NAME = "storage-kb-retriever"
SHIPMENT_TOOLS = [get_coordinator, get_shipment_summary, get_temperature_log]
STORAGE_TOOLS = [search_storage_kb]
DEVIATION_TOOLS = [create_deviation_report, get_deviation_status]
ALL_TOOLS = SHIPMENT_TOOLS + STORAGE_TOOLS + DEVIATION_TOOLS
