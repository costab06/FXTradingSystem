"""OAF owns dispatch and retries; the data catalog records durable outcomes."""
import asyncio
import hashlib
import json
import os
from datetime import date
from pathlib import Path
import tempfile


from shared.agent import BaseAgent
from shared.eventbus.events import EventEnvelope

from fxtrading.data.contracts import HistoricalRequest
from fxtrading.data.options_adapter import OptionsAdapter
from fxtrading.data.store import DataStore
from fxtrading.data.catalog import catalog_lock

STREAM = "fxtrading.acquisition"
PLAN = "data.options.plan.requested"
BATCH = "data.options.batch.requested"
PLANNED = "data.options.plan.completed"
COMPLETED = "data.options.batch.completed"


def batch_key(symbols, start, end):
    return hashlib.sha256(json.dumps([symbols, start, end],
        separators=(",", ":")).encode()).hexdigest()


def batches(store, start, end, underlying=None, batch_size=100):
    for request in OptionsAdapter().plan(store, start=start, end=end,
                                         underlying=underlying, batch_size=batch_size):
        yield {"symbols": list(request.symbols), "start": request.start, "end": request.end}


class PlannerAgent(BaseAgent):
    def __init__(self, event_bus, correlation_registry, root):
        super().__init__(name="options-planner", event_bus=event_bus,
            correlation_registry=correlation_registry, subscribed_event_types={PLAN},
            stream=STREAM, dlq_stream=STREAM+".dlq", completion_event_type=None)
        self.root = root

    async def handle_event(self, event):
        p = event.payload
        # Freeze the reference-derived plan once; subsequent pages use the same manifest.
        jobs = await asyncio.to_thread(load_plan, self.root, str(event.correlation_id), p)
        offset = p.get("offset", 0)
        page = jobs[offset:offset+50]
        outputs = [EventEnvelope(event_type=BATCH, source_agent=self.name,
            correlation_id=event.correlation_id, causation_id=event.event_id,
            payload=job) for job in page]
        if offset+len(page) < len(jobs):
            outputs.append(EventEnvelope(event_type=PLAN, source_agent=self.name,
                correlation_id=event.correlation_id, causation_id=event.event_id,
                payload={**p, "offset": offset+len(page)}))
        else:
            outputs.append(EventEnvelope(event_type=PLANNED, source_agent=self.name,
                correlation_id=event.correlation_id, causation_id=event.event_id,
                payload={"batches": len(jobs)}))
        return outputs



def load_plan(root, plan_id, payload):
    folder = Path(root) / "plans"
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / (plan_id + ".json")
    with catalog_lock(root):
        if target.exists():
            return json.loads(target.read_text())
        jobs = list(batches(DataStore(root), payload["start"], payload["end"],
            payload.get("underlying"), payload.get("batch_size", 100)))
        fd, tmp = tempfile.mkstemp(dir=folder)
        try:
            with os.fdopen(fd, "w") as out:
                json.dump(jobs, out)
                out.flush()
                os.fsync(out.fileno())
            os.replace(tmp, target)
        finally:
            Path(tmp).unlink(missing_ok=True)
        return jobs


def acquire_batch(root, payload):
    # Serialize catalog operations and provider calls across local workers.
    with catalog_lock(root):
        return _acquire_batch(root, payload)


def _acquire_batch(root, payload):
    symbols = sorted(set(payload["symbols"]))
    start, end = payload["start"], payload["end"]
    if not 1 <= len(symbols) <= 100 or not date.fromisoformat(start) <= date.fromisoformat(end) < date.today():
        raise ValueError("Invalid batch")
    request = HistoricalRequest("alpaca", "option_bulk_1Day", tuple(symbols), start, end)
    return acquire_request(root, request, OptionsAdapter())


def acquire_request(root, request, adapter):
    """Persist a normalized adapter result; caller holds catalog_lock."""
    key = request.key
    store = DataStore(root)
    # Coverage is data state, not a scheduling queue.
    import duckdb
    catalog = str(store.root / "catalog.duckdb")
    with duckdb.connect(catalog) as db:
        db.execute("""CREATE TABLE IF NOT EXISTS acquisition_coverage (
            batch_id VARCHAR PRIMARY KEY, row_count BIGINT, status VARCHAR)""")
        db.execute("CREATE TABLE IF NOT EXISTS acquisition_metadata (batch_id VARCHAR PRIMARY KEY, metadata JSON NOT NULL)")
        prior = db.execute("SELECT row_count,status FROM acquisition_coverage WHERE batch_id=?", [key]).fetchone()
        if prior is None:
            existing = db.execute("""SELECT row_count,path,metadata FROM partitions
                WHERE provider=? AND dataset=?
                AND partition_key=?""", [request.provider, request.dataset, key]).fetchall()
            if existing:
                if len(existing) != 1 or not (store.root / existing[0][1]).is_file():
                    raise RuntimeError("Inconsistent existing batch partition")
                prior = (existing[0][0], "complete")
                db.execute("BEGIN TRANSACTION")
                db.execute("INSERT INTO acquisition_coverage VALUES (?,?,?)", [key, *prior])
                db.execute("INSERT INTO acquisition_metadata VALUES (?,?) ON CONFLICT DO NOTHING", [key, existing[0][2]])
                db.execute("COMMIT")
    if prior is not None:
        return {"batch_id": key, "rows": prior[0], "status": prior[1]}
    result = adapter.retrieve(request)
    if result.request != request:
        raise ValueError("Adapter returned a different request")
    frame = result.frame
    state = "empty" if frame.empty else "complete"
    metadata = json.dumps(result.metadata, sort_keys=True, allow_nan=False)
    if not frame.empty:
        store.put(request.provider, request.dataset, key, frame, result.metadata)
    with duckdb.connect(catalog) as db:
        db.execute("BEGIN TRANSACTION")
        db.execute("INSERT INTO acquisition_coverage VALUES (?,?,?)", [key, len(frame), state])
        db.execute("INSERT INTO acquisition_metadata VALUES (?,?)", [key, metadata])
        db.execute("COMMIT")
    return {"batch_id": key, "rows": len(frame), "status": state}


class OptionsAcquisitionAgent(BaseAgent):
    def __init__(self, event_bus, correlation_registry, root):
        super().__init__(name="options-acquisition", event_bus=event_bus,
            correlation_registry=correlation_registry, subscribed_event_types={BATCH},
            stream=STREAM, dlq_stream=STREAM+".dlq", completion_event_type=None)
        self.root = root

    async def handle_event(self, event):
        result = await asyncio.to_thread(acquire_batch, self.root, event.payload)
        return [EventEnvelope(event_type=COMPLETED, source_agent=self.name,
            correlation_id=event.correlation_id, causation_id=event.event_id,
            payload=result)]
