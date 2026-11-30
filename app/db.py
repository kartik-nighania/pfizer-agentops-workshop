"""Mock world loaded from data/: database.json holds the transactional records,
knowledge_base.json holds the storage-rules corpus the retriever searches.

Both files are read-only fixtures; runtime mutations (new deviation reports) stay in
memory and are never written back. Report ids are derived from the table itself
(500 + row count), so no counter state needs to persist anywhere.
"""
import json
from typing import Literal

from pydantic import BaseModel, Field

from app.config import DATA_DIR

_db = json.loads((DATA_DIR / "database.json").read_text(encoding="utf-8"))
COORDINATORS = _db["COORDINATORS"]
SHIPMENTS = _db["SHIPMENTS"]
DEVIATIONS = _db["DEVIATIONS"]
STORAGE_KB = json.loads((DATA_DIR / "knowledge_base.json").read_text(encoding="utf-8"))


class DeviationRequest(BaseModel):
    """Schema every deviation report must satisfy - our 'argument correctness' ground truth."""
    coordinator_id: str = Field(pattern=r"^COORD-\d{4}$")
    category: Literal["temperature_excursion", "delivery_delay", "damaged_shipment", "dose_count_mismatch", "other"]
    description: str = Field(min_length=15, description="What happened, in one or two sentences")
