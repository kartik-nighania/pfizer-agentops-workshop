"""Mock world loaded from data/: database.json holds the transactional records,
knowledge_base.json holds the storage-rules corpus the retriever searches.

Both files are read-only fixtures; runtime mutations (new deviation reports) stay in
memory and are never written back. Report ids are derived from the table itself
(500 + row count), so no counter state needs to persist anywhere.

The scaling module is the one exception: DEVIATIONS.attach(path) moves the deviation table
into a SQLite file, so several copies of the app see the same reports.
"""
import json
import sqlite3
import time
from collections.abc import MutableMapping
from contextlib import contextmanager
from typing import Literal

from pydantic import BaseModel, Field

from app.config import DATA_DIR

_db = json.loads((DATA_DIR / "database.json").read_text(encoding="utf-8"))
COORDINATORS = _db["COORDINATORS"]
SHIPMENTS = _db["SHIPMENTS"]


@contextmanager
def shared_db(path):
    """A short-lived connection to the shared SQLite file: commit on success, always close.
    Short-lived connections are safe across threads and across several app processes."""
    conn = sqlite3.connect(str(path), timeout=30)
    try:
        with conn:
            yield conn
    finally:
        conn.close()


def init_shared_db(path, attempts=60):
    """Put the file in WAL mode (readers never block the writer). Several copies of the app may
    start at the same moment, so retry while another one holds the file."""
    for attempt in range(attempts):
        try:
            with shared_db(path) as c:
                c.execute("PRAGMA journal_mode=WAL")
            return
        except sqlite3.OperationalError:
            if attempt == attempts - 1:
                raise
            time.sleep(0.25)


class DeviationTable(MutableMapping):
    """The deviation reports, used like a dict. In memory by default; after attach() every read
    and write goes to a shared SQLite file instead - nothing is kept in the process."""

    def __init__(self, seed: dict):
        self._seed, self._mem, self._path = dict(seed), dict(seed), None

    def attach(self, path):
        self._path = str(path)
        with self._conn() as c:
            c.execute("CREATE TABLE IF NOT EXISTS deviations (report_id TEXT PRIMARY KEY, body TEXT NOT NULL)")
            c.executemany("INSERT OR IGNORE INTO deviations VALUES (?, ?)",
                          [(k, json.dumps(v)) for k, v in self._seed.items()])

    def _conn(self):
        return shared_db(self._path)

    def __getitem__(self, key):
        if self._path is None:
            return self._mem[key]
        with self._conn() as c:
            row = c.execute("SELECT body FROM deviations WHERE report_id = ?", (key,)).fetchone()
        if row is None:
            raise KeyError(key)
        return json.loads(row[0])

    def __setitem__(self, key, value):
        if self._path is None:
            self._mem[key] = value
            return
        with self._conn() as c:
            c.execute("INSERT OR REPLACE INTO deviations VALUES (?, ?)", (key, json.dumps(value)))

    def __delitem__(self, key):
        if self._path is None:
            del self._mem[key]
            return
        with self._conn() as c:
            c.execute("DELETE FROM deviations WHERE report_id = ?", (key,))

    def __iter__(self):
        if self._path is None:
            return iter(list(self._mem))
        with self._conn() as c:
            return iter([r[0] for r in c.execute("SELECT report_id FROM deviations ORDER BY report_id")])

    def __len__(self):
        if self._path is None:
            return len(self._mem)
        with self._conn() as c:
            return c.execute("SELECT COUNT(*) FROM deviations").fetchone()[0]

    def __repr__(self):
        return repr(dict(self))


DEVIATIONS = DeviationTable(_db["DEVIATIONS"])
STORAGE_KB = json.loads((DATA_DIR / "knowledge_base.json").read_text(encoding="utf-8"))


class DeviationRequest(BaseModel):
    """Schema every deviation report must satisfy - our 'argument correctness' ground truth."""
    coordinator_id: str = Field(pattern=r"^COORD-\d{4}$")
    category: Literal["temperature_excursion", "delivery_delay", "damaged_shipment", "dose_count_mismatch", "other"]
    description: str = Field(min_length=15, description="What happened, in one or two sentences")
