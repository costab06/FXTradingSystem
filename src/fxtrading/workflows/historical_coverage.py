"""Report requested and observed coverage without reacquiring data."""
import argparse
import json
from pathlib import Path
from uuid import UUID

import duckdb
import pandas as pd
from fxtrading.data.catalog import locked_catalog
from .historical import decode


def coverage(root, plan_id):
    root = Path(root)
    plan_id = str(UUID(plan_id))
    requests = [decode(p) for p in json.loads(
        (root/"historical_plans"/(plan_id+".json")).read_text())]
    with locked_catalog(root) as db:
        states = {k:(n,s) for k,n,s in db.execute(
            "SELECT batch_id,row_count,status FROM acquisition_coverage").fetchall()}
        metadata = {k:json.loads(m) for k,m in db.execute("SELECT batch_id,metadata FROM acquisition_metadata").fetchall()} if "acquisition_metadata" in {x[0] for x in db.execute("SHOW TABLES").fetchall()} else {}
        parts = {}
        for p,d,k,path,meta in db.execute("SELECT provider,dataset,partition_key,path,metadata FROM partitions").fetchall():
            parts.setdefault((p,d,k), []).append((path,json.loads(meta)))
    rows = []
    with duckdb.connect(":memory:") as db:
        db.execute("SET TimeZone='UTC'")
        for req in requests:
            state = states.get(req.key)
            part = parts.get((req.provider,req.dataset,req.key))
            observed = {}
            rejected = metadata.get(req.key, {}).get("rejected_symbols", {})
            if state and state[1]=="complete":
                if not part or len(part)!=1:
                    raise RuntimeError("Missing partition "+req.key)
                path,meta = part[0]
                rejected = meta.get("rejected_symbols",{})
                observed = {s:(n,a,b) for s,n,a,b in db.execute(
                    "SELECT symbol,count(*),min(timestamp),max(timestamp) FROM read_parquet(?) GROUP BY symbol",
                    [str(root/path)]).fetchall()}
            for symbol in req.symbols:
                n,a,b = observed.get(symbol,(0,None,None))
                status = ("pending" if state is None else
                          "provider_rejected" if symbol in rejected else
                          "observed" if n else
                          "empty_unknown" if state[1]=="empty" and req.key not in metadata else "no_observations")
                rows.append(dict(batch_id=req.key,provider=req.provider,dataset=req.dataset,
                    symbol=symbol,requested_start=req.start,requested_end=req.end,
                    status=status,bar_count=n,first_observed=a,last_observed=b,
                    rejection_reason=rejected.get(symbol)))
    return pd.DataFrame(rows)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("plan_id")
    p.add_argument("--root",default="data/multiasset")
    p.add_argument("--output")
    args=p.parse_args()
    frame=coverage(args.root,args.plan_id)
    print(frame.groupby("status").agg(symbol_windows=("symbol","size"),
        unique_symbols=("symbol","nunique"),bars=("bar_count","sum")).to_string())
    if args.output:
        frame.to_parquet(args.output,index=False)


if __name__=="__main__":
    main()
