"""Observed and requested contract coverage are distinct."""
import json
from pathlib import Path
import duckdb
import pandas as pd

def observed_coverage(frame):
    if frame.duplicated(["symbol","timestamp"]).any():
        raise ValueError("Canonical bars required")
    return frame.groupby("symbol").timestamp.agg(
        first_observed="min", last_observed="max", bar_count="size").reset_index()

def requested_coverage(root, plan_id):
    from fxtrading.workflows.acquisition import batch_key
    root = Path(root)
    from uuid import UUID
    plan_id = str(UUID(plan_id))
    jobs = json.loads((root / "plans" / (plan_id + ".json")).read_text())
    with duckdb.connect(str(root / "catalog.duckdb"), read_only=True) as db:
        states = dict(db.execute("SELECT batch_id,status FROM acquisition_coverage").fetchall())
    rows = []
    for job in jobs:
        symbols = sorted(set(job["symbols"]))
        key = batch_key(symbols, job["start"], job["end"])
        for symbol in symbols:
            rows.append((symbol, job["start"], job["end"], states.get(key,"pending")))
    return pd.DataFrame(rows, columns=["symbol","requested_start","requested_end","batch_status"])
