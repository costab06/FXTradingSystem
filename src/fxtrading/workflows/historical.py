"""Provider-independent historical workflow; OAF owns event delivery."""
import argparse
import asyncio
from dataclasses import asdict
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import tempfile

import pandas as pd
from shared.agent import BaseAgent
from shared.eventbus.events import EventEnvelope
from shared.eventbus.redis import RedisEventBus
from shared.correlation.registry import CorrelationRegistry
from fxtrading.data.contracts import HistoricalRequest, HistoricalResult
from fxtrading.data.options_adapter import OptionsAdapter
from fxtrading.data.equity_adapter import EquityAdapter
from fxtrading.data.macro_adapter import MacroAdapter
from fxtrading.data.fx_adapter import FXAdapter
from fxtrading.data.fx_minute_adapter import FXMinuteAdapter
from fxtrading.data.catalog import catalog_lock, locked_catalog
from fxtrading.data.store import DataStore
from .acquisition import acquire_request

STREAM = "fxtrading.historical"
PLAN, BATCH, PLANNED, COMPLETED, VALIDATED, FAILED = (
    "data.history."+s for s in ("plan.requested","batch.requested","plan.dispatched",
                                "batch.completed","batch.validated","batch.validation_failed"))
PLAN_COMPLETE = "data.history.plan.validated"
ADAPTERS = {("alpaca","option_bulk_1Day"): OptionsAdapter(),
            ("alpaca","equity_bulk_1Day_iex"): EquityAdapter(),
            ("alpaca","equity_bulk_1Day_sip"): EquityAdapter(),
            ("fred","observations"): MacroAdapter(),
            ("alfred","observations"): MacroAdapter(vintage=True),
            ("oanda","fx_daily"): FXAdapter(),
            ("oanda","fx_minute"): FXMinuteAdapter()}


def decode(p):
    return HistoricalRequest(p["provider"],p["dataset"],tuple(p["symbols"]),
                             p["start"],p["end"],tuple(tuple(x) for x in p["parameters"]))


def freeze_plan(root, plan_id, payload):
    folder = Path(root)/"historical_plans"
    folder.mkdir(parents=True,exist_ok=True)
    target = folder/(plan_id+".json")
    with catalog_lock(root):
        if target.exists():
            return json.loads(target.read_text())
        adapter = ADAPTERS[(payload["provider"],payload["dataset"])]
        jobs = [asdict(r) for r in adapter.plan(DataStore(root), **payload["arguments"])]
        if not jobs or any((r["provider"],r["dataset"]) != (payload["provider"],payload["dataset"]) for r in jobs):
            raise ValueError("Empty or inconsistent plan")
        fd,tmp = tempfile.mkstemp(dir=folder)
        try:
            with os.fdopen(fd,"w") as out:
                json.dump(jobs,out)
                out.flush()
                os.fsync(out.fileno())
            os.replace(tmp,target)
        finally:
            Path(tmp).unlink(missing_ok=True)
        return jobs


def acquire(root,payload):
    req = decode(payload)
    with catalog_lock(root):
        result = acquire_request(root,req,ADAPTERS[(req.provider,req.dataset)])
    return {"request":asdict(req),**result}


def validate(root,payload):
    req = decode(payload["request"])
    if req.key != payload["batch_id"]:
        raise ValueError("Batch key mismatch")
    with locked_catalog(root) as db:
        state = db.execute("SELECT row_count,status FROM acquisition_coverage WHERE batch_id=?",[req.key]).fetchone()
        parts = db.execute("SELECT path,metadata,digest FROM partitions WHERE provider=? AND dataset=? AND partition_key=?",
                           [req.provider,req.dataset,req.key]).fetchall()
        stored = db.execute("SELECT metadata FROM acquisition_metadata WHERE batch_id=?", [req.key]).fetchone() if "acquisition_metadata" in {x[0] for x in db.execute("SHOW TABLES").fetchall()} else None
    if state != (payload["rows"],payload["status"]):
        raise RuntimeError("Completion disagrees with catalog")
    if state == (0,"empty") and not parts:
        frame,meta,digest = pd.DataFrame(),json.loads(stored[0]) if stored else {},None
    elif state[1]=="complete" and len(parts)==1:
        path,meta,digest = parts[0]
        frame,meta = pd.read_parquet(Path(root)/path),json.loads(meta)
    else:
        raise RuntimeError("Inconsistent storage")
    report = ADAPTERS[(req.provider,req.dataset)].validate(HistoricalResult(req,frame,meta))
    report["errors"]["row_count_mismatch"] = int(len(frame)!=state[0])
    report.update(valid=not any(report["errors"].values()),batch_id=req.key,
                  provider=req.provider,dataset=req.dataset,digest=digest,version=1)
    with locked_catalog(root,read_only=False) as db:
        db.execute("""CREATE TABLE IF NOT EXISTS historical_validation
          (batch_id VARCHAR, version INTEGER, valid BOOLEAN, report JSON, PRIMARY KEY(batch_id,version))""")
        db.execute("""INSERT INTO historical_validation VALUES (?,?,?,?)
          ON CONFLICT(batch_id,version) DO UPDATE SET valid=excluded.valid,report=excluded.report""",
          [req.key,1,report["valid"],json.dumps(report)])
    return report


class HistoricalAgent(BaseAgent):
    def __init__(self,bus,registry,root,role):
        super().__init__(name="historical-"+role,event_bus=bus,correlation_registry=registry,
            subscribed_event_types=({"planner":{PLAN},"worker":{BATCH},"validator":{COMPLETED},
                                     "completion":{PLANNED,VALIDATED,FAILED}}[role]),
            stream=STREAM,dlq_stream=STREAM+".dlq",
            completion_event_type=PLAN_COMPLETE if role=="completion" else None)
        self.root,self.role=root,role

    async def handle_event(self,event):
        p=event.payload
        def emit(kind,payload):
            return EventEnvelope(event_type=kind,source_agent=self.name,
                correlation_id=event.correlation_id,causation_id=event.event_id,payload=payload)
        if self.role=="planner":
            jobs=await asyncio.to_thread(freeze_plan,self.root,str(event.correlation_id),p)
            offset=p.get("offset",0)
            page=jobs[offset:offset+50]
            out=[emit(BATCH,j) for j in page]
            out.append(emit(PLAN,{**p,"offset":offset+len(page)}) if offset+len(page)<len(jobs)
                       else emit(PLANNED,{"batches":len(jobs)}))
            return out
        if self.role=="worker":
            return [emit(COMPLETED,await asyncio.to_thread(acquire,self.root,p))]
        if self.role=="completion":
            from .historical_status import snapshot
            plan = str(event.correlation_id)
            # OAF atomically indexes the completion event with its source commit.
            key = f"oaf:workflow:completion:{plan}:{PLAN_COMPLETE}"
            if await self.event_bus.redis.get(key):
                return []
            report = (await asyncio.to_thread(snapshot,self.root)).get(plan)
            if report and report["complete"] and report["valid"]:
                return [emit(PLAN_COMPLETE,report)]
            return []
        report=await asyncio.to_thread(validate,self.root,p)
        return [emit(VALIDATED if report["valid"] else FAILED,report)]


async def run(args):
    bus=RedisEventBus(args.redis_url)
    try:
        if not await bus.health():
            raise RuntimeError("Redis unavailable")
        registry=CorrelationRegistry(bus.redis)
        if args.command!="plan":
            await HistoricalAgent(bus,registry,args.root,args.command).run()
            return
        if not args.start or not args.end or (not args.symbols and not args.all_symbols):
            raise ValueError("Specify dates and explicit symbols or --all-symbols")
        job={"provider":"alpaca","dataset":"equity_bulk_1Day_"+args.feed,
             "arguments":{"start":args.start,"end":args.end,"symbols":args.symbols,
                          "batch_size":args.batch_size,"feed":args.feed}}
        if args.dataset in ("fred", "alfred"):
            job={"provider":args.dataset,"dataset":"observations",
                 "arguments":{"start":args.start,"end":args.end,"symbols":args.symbols}}
        if args.dataset in ("fx","fx-minute"):
            job={"provider":"oanda","dataset":"fx_daily" if args.dataset=="fx" else "fx_minute",
                 "arguments":{"start":args.start,"end":args.end,"symbols":args.symbols}}
        record=await registry.create(PLAN,datetime.now(timezone.utc),job)
        await bus.publish(STREAM,EventEnvelope(event_type=PLAN,source_agent="historical-cli",
            correlation_id=record.correlation_id,payload=job))
        print("Submitted plan",record.correlation_id)
    finally:
        await bus.close()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("command",choices=["planner","worker","validator","completion","plan"])
    p.add_argument("--root",default="data/multiasset")
    p.add_argument("--redis-url",default=os.environ.get("OAF_REDIS_URL","redis://127.0.0.1:6379/0"))
    p.add_argument("--start")
    p.add_argument("--end")
    g=p.add_mutually_exclusive_group()
    g.add_argument("--symbols",nargs="+")
    g.add_argument("--all-symbols",action="store_true")
    p.add_argument("--dataset",choices=["equities","fred","alfred","fx","fx-minute"],default="equities")
    p.add_argument("--feed",choices=["iex","sip"],default="sip")
    p.add_argument("--batch-size",type=int,default=100)
    asyncio.run(run(p.parse_args()))


if __name__=="__main__":
    main()
