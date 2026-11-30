"""Reading traces back from Langfuse.

Langfuse's read path is the observations API (cursor-paginated, real-time): a trace is
the set of observations sharing a trace_id, and the request-level row is the ROOT
observation. These helpers give notebooks and jobs the small, stable surface they need:

    list_traces(...)         recent requests (root observations) as simple objects
    get_trace(trace_id)      one trace with all its observations, latency and cost
    trace_observations(id)   just the observations
    count_traces(...)        how many requests match
"""
import json
import time
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

from app.config import TRACE_NAME, get_lf

_ALL_FIELDS = "core,basic,io,model,usage,metrics,trace_context"


def _json(value):
    """Input/output come back as raw strings; give callers the dict/list they logged."""
    if isinstance(value, str):
        try:
            return json.loads(value)
        except ValueError:
            return value
    return value


def _clean(o):
    """API object (read-only) → a plain object with input/output parsed."""
    ns = SimpleNamespace(**{f: getattr(o, f) for f in type(o).model_fields})
    ns.input, ns.output = _json(ns.input), _json(ns.output)
    return ns


def _pages(limit=None, **filters):
    """Yield observations across cursor pages until `limit` items (None = all)."""
    lf, cursor, seen = get_lf(), None, 0
    while True:
        page = _retry(lambda: lf.api.observations.get_many(
            cursor=cursor, limit=min(limit - seen, 1000) if limit else 1000,
            request_options={"timeout_in_seconds": 60}, **filters))
        for o in page.data:
            yield o
            seen += 1
            if limit and seen >= limit:
                return
        cursor = getattr(page.meta, "cursor", None)
        if not cursor or not page.data:
            return


def _retry(call, attempts=3):
    """The read API is occasionally slow; a timeout should not kill a monitoring job."""
    for attempt in range(1, attempts + 1):
        try:
            return call()
        except Exception as e:
            if attempt == attempts or "timed out" not in str(e).lower() and "timeout" not in type(e).__name__.lower():
                raise
            time.sleep(2 * attempt)


def _since(since, hours_back):
    return since or (datetime.now(timezone.utc) - timedelta(hours=hours_back))


def list_traces(environment=None, since=None, name=TRACE_NAME, limit=50, hours_back=24, **filters):
    """Recent requests, newest first. Each item has: id (the trace id), name, input, output,
    latency (s), total_cost, user_id, session_id, start_time, tags."""
    rows = _pages(limit=limit, fields=_ALL_FIELDS, is_root_observation=True, name=name,
                  environment=environment, from_start_time=_since(since, hours_back), **filters)
    out = [SimpleNamespace(id=o.trace_id, observation_id=o.id, name=o.name, input=_json(o.input),
                           output=_json(o.output), latency=o.latency, total_cost=o.total_cost,
                           user_id=o.user_id, session_id=o.session_id, start_time=o.start_time,
                           environment=o.environment, tags=o.tags or []) for o in rows]
    return sorted(out, key=lambda t: t.start_time, reverse=True)


def trace_observations(trace_id, hours_back=24 * 7, since=None):
    """Every observation of one trace (spans, generations, tool calls, retrievals), oldest first.
    A time window keeps the query fast: pass `since` (e.g. the trace's start time) when you know it,
    or widen hours_back for older traces."""
    obs = [_clean(o) for o in _pages(fields=_ALL_FIELDS, trace_id=trace_id,
                                     from_start_time=_since(since, hours_back))]
    return sorted(obs, key=lambda o: o.start_time)


def get_trace(trace_id, hours_back=24 * 7):
    """One trace: its observations plus request-level latency (s) and total cost (USD)."""
    obs = trace_observations(trace_id, hours_back)
    if not obs:
        raise LookupError(f"trace {trace_id} not found yet - ingestion takes ~15-30 seconds")
    root = next((o for o in obs if o.is_root_observation), obs[0])
    ends = [o.end_time for o in obs if o.end_time]
    latency = (max(ends) - min(o.start_time for o in obs)).total_seconds() if ends else None
    return SimpleNamespace(id=trace_id, name=root.name, input=root.input, output=root.output,
                           observations=obs, latency=latency,
                           total_cost=sum(o.total_cost or 0 for o in obs),
                           user_id=root.user_id, session_id=root.session_id)


def count_traces(environment=None, since=None, name=TRACE_NAME, hours_back=24 * 7):
    """How many requests (root observations) match."""
    return sum(1 for _ in _pages(fields="core", is_root_observation=True, name=name,
                                 environment=environment, from_start_time=_since(since, hours_back)))
