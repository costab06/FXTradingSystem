"""Observe acquisition plans without changing OAF workflow state."""
import argparse
import json
import time
from pathlib import Path

import duckdb

from .acquisition import batch_key
from fxtrading.data.catalog import locked_catalog


def snapshot(root):
    root = Path(root)
    with locked_catalog(root) as db:
        coverage = dict((key, (rows, status)) for key, rows, status in
            db.execute("SELECT batch_id,row_count,status FROM acquisition_coverage").fetchall())
        validation = {}
        if db.execute("SELECT count(*) FROM information_schema.tables WHERE table_name='option_validation'").fetchone()[0]:
            validation = dict(db.execute("SELECT batch_id,valid FROM option_validation WHERE version=1").fetchall())
    result = []
    for path in sorted((root / "plans").glob("*.json")):
        jobs = json.loads(path.read_text())
        keys = {batch_key(sorted(set(j["symbols"])), j["start"], j["end"]) for j in jobs}
        done = [coverage[k] for k in keys if k in coverage and coverage[k][1] in ("complete", "empty")]
        completed_keys = {k for k in keys if k in coverage and coverage[k][1] in ("complete", "empty")}
        passed = sum(validation.get(k) is True for k in completed_keys)
        failed = sum(validation.get(k) is False for k in completed_keys)
        result.append({"passed": passed, "failed": failed, "plan": path.stem, "total": len(keys), "done": len(done),
            "empty": sum(status == "empty" for _, status in done),
            "rows": sum(rows for rows, _ in done)})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default="data/multiasset")
    parser.add_argument("--watch", type=float, default=0)
    args = parser.parse_args()
    if args.watch < 0:
        parser.error("Watch interval must be nonnegative")
    previous = {}
    while True:
        try:
            plans = snapshot(args.root)
        except duckdb.IOException:
            if not args.watch:
                raise
            time.sleep(args.watch)
            continue
        now = time.monotonic()
        for p in plans:
            total, done = p["total"], p["done"]
            old = previous.get(p["plan"])
            rate = (done-old[1])/(now-old[0]) if old and now > old[0] else 0
            eta = f"{(total-done)/rate/60:.1f} min" if rate > 0 else "unknown"
            print(f'{p["plan"]}: {done}/{total} ({100*done/max(total,1):.1f}%) '
                  f'rows={p["rows"]:,} empty={p["empty"]} '
                  f'rate={rate*60:.1f} batches/min ETA={eta} '
                  f'validated={p["passed"]+p["failed"]}/{total} '
                  f'passed={p["passed"]} failed={p["failed"]} '
                  f'awaiting_validation={done-p["passed"]-p["failed"]}', flush=True)
            previous[p["plan"]] = (now, done)
        if not args.watch:
            break
        time.sleep(args.watch)


if __name__ == "__main__":
    main()
