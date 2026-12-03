"""Run the OAF acquisition example locally with one storage worker."""
import argparse
import asyncio
import os
from datetime import datetime, timezone

from shared.correlation.registry import CorrelationRegistry
from shared.eventbus.redis import RedisEventBus
from shared.eventbus.events import EventEnvelope

from .acquisition import STREAM, BATCH, PLAN, PlannerAgent, OptionsAcquisitionAgent, batches, catalog_lock
from fxtrading.data.store import DataStore


async def main_async(args):
    bus = RedisEventBus(args.redis_url)
    registry = CorrelationRegistry(bus.redis)
    try:
        if not await bus.health():
            raise RuntimeError("Redis unavailable")
        if args.command == "worker":
            await OptionsAcquisitionAgent(bus, registry, args.root).run()
        elif args.command == "planner":
            await PlannerAgent(bus, registry, args.root).run()
        elif args.command == "plan":
            if not args.start or not args.end:
                raise ValueError("Specify start and end")
            job = {"start": args.start, "end": args.end,
                   "underlying": args.underlying, "batch_size": args.batch_size}
            record = await registry.create(PLAN, datetime.now(timezone.utc), job)
            await bus.publish(STREAM, EventEnvelope(event_type=PLAN,
                source_agent="acquisition-cli", correlation_id=record.correlation_id,
                payload=job))
            print(f"Submitted plan {record.correlation_id}")
        else:
            if not args.start or not args.end or not args.underlying:
                raise ValueError("Specify start, end and underlying")
            if not 1 <= args.limit <= 100:
                raise ValueError("Limit must be between 1 and 100")
            from itertools import islice
            with catalog_lock(args.root):
                jobs = list(islice(batches(DataStore(args.root), args.start, args.end,
                args.underlying, args.batch_size), args.offset, args.offset+args.limit))
            for job in jobs:
                record = await registry.create(BATCH, datetime.now(timezone.utc), job)
                await bus.publish(STREAM, EventEnvelope(event_type=BATCH,
                    source_agent="acquisition-cli", correlation_id=record.correlation_id,
                    payload=job))
            print(f"Submitted {len(jobs)} OAF batch events; offset {args.offset}")
    finally:
        await bus.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=["worker", "planner", "plan", "submit"])
    p.add_argument("--root", default="data/multiasset")
    p.add_argument("--redis-url", default=os.environ.get("OAF_REDIS_URL", "redis://127.0.0.1:6379/0"))
    p.add_argument("--start")
    p.add_argument("--end")
    p.add_argument("--underlying", nargs="+")
    p.add_argument("--batch-size", type=int, default=100)
    p.add_argument("--limit", type=int, default=10)
    p.add_argument("--offset", type=int, default=0)
    args = p.parse_args()
    if args.offset < 0:
        p.error("Offset must be nonnegative")
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
