"""Validate completed option batches using existing OAF delivery semantics."""
import argparse
import asyncio
import json
import os
from pathlib import Path

import duckdb
import pandas as pd
from shared.agent import BaseAgent
from shared.eventbus.events import EventEnvelope
from shared.eventbus.redis import RedisEventBus
from shared.correlation.registry import CorrelationRegistry

from .acquisition import STREAM, COMPLETED, catalog_lock, batch_key
from fxtrading.data.quality import validate_bars
from fxtrading.data.coverage import observed_coverage
from fxtrading.data.availability import daily_option_availability

VALIDATED = "data.options.batch.validated"
FAILED = "data.options.batch.validation_failed"
VERSION = 1


def validate_batch(root, payload):
    root = Path(root)
    key = payload["batch_id"]
    with catalog_lock(root):
        with duckdb.connect(str(root / "catalog.duckdb"), read_only=True) as db:
            state = db.execute("SELECT row_count,status FROM acquisition_coverage WHERE batch_id=?", [key]).fetchone()
            parts = db.execute("""SELECT path,metadata,digest FROM partitions
                WHERE provider='alpaca' AND dataset='option_bulk_1Day' AND partition_key=?""", [key]).fetchall()
    if state is None or tuple(state) != (payload["rows"], payload["status"]):
        raise RuntimeError("Completion event disagrees with catalog")
    report = {"batch_id": key, "version": VERSION, "rows": state[0], "status": state[1]}
    coverage = []
    if state == (0, "empty") and not parts:
        report["valid"] = True
    elif state[1] == "complete" and len(parts) == 1:
        path, meta, digest = parts[0]
        meta = json.loads(meta)
        frame = pd.read_parquet(root / path)
        report.update(validate_bars(frame))
        report["digest"] = digest
        checks = report["errors"]
        checks["row_count_mismatch"] = int(len(frame) != state[0])
        checks["unexpected_symbol"] = int((~frame.symbol.isin(meta["symbols"])).sum())
        checks["batch_key_mismatch"] = int(batch_key(sorted(set(meta["symbols"])), meta["start"], meta["end"]) != key)
        try:
            daily_option_availability(frame.timestamp)
            dates = frame.timestamp.dt.tz_convert("America/New_York").dt.strftime("%Y-%m-%d")
            checks["outside_requested_interval"] = int(((dates < meta["start"]) | (dates > meta["end"])).sum())
        except ValueError:
            checks["invalid_session_timestamp"] = 1
        report["valid"] = not any(checks.values())
        if not checks["duplicate_keys"] and not checks["null_keys"]:
            coverage = json.loads(observed_coverage(frame).to_json(orient="records", date_format="iso"))
    else:
        raise RuntimeError("Inconsistent batch storage")
    with catalog_lock(root):
        with duckdb.connect(str(root / "catalog.duckdb")) as db:
            db.execute("""CREATE TABLE IF NOT EXISTS option_validation (
                batch_id VARCHAR, version INTEGER, valid BOOLEAN, report JSON,
                coverage JSON, PRIMARY KEY(batch_id,version))""")
            db.execute("""INSERT INTO option_validation VALUES (?,?,?,?,?)
                ON CONFLICT(batch_id,version) DO UPDATE SET
                valid=excluded.valid,report=excluded.report,coverage=excluded.coverage""",
                [key, VERSION, report["valid"], json.dumps(report), json.dumps(coverage)])
    return report


class OptionsValidationAgent(BaseAgent):
    def __init__(self, bus, registry, root):
        super().__init__(name="options-validation", event_bus=bus,
            correlation_registry=registry, subscribed_event_types={COMPLETED},
            stream=STREAM, dlq_stream=STREAM+".dlq", completion_event_type=None)
        self.root = root

    async def handle_event(self, event):
        report = await asyncio.to_thread(validate_batch, self.root, event.payload)
        return [EventEnvelope(event_type=VALIDATED if report["valid"] else FAILED,
            source_agent=self.name, correlation_id=event.correlation_id,
            causation_id=event.event_id, payload=report)]


async def run(args):
    bus = RedisEventBus(args.redis_url)
    try:
        if not await bus.health():
            raise RuntimeError("Redis unavailable")
        await OptionsValidationAgent(bus, CorrelationRegistry(bus.redis), args.root).run()
    finally:
        await bus.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", default="data/multiasset")
    p.add_argument("--redis-url", default=os.environ.get("OAF_REDIS_URL","redis://127.0.0.1:6379/0"))
    asyncio.run(run(p.parse_args()))


if __name__ == "__main__":
    main()
