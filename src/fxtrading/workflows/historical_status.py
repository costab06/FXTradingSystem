"""Read durable historical plan progress without interfering with OAF."""
import argparse
import json
from pathlib import Path
import time
from uuid import UUID

from fxtrading.data.catalog import locked_catalog
from .historical import decode


def snapshot(root):
    root = Path(root)
    plans = {}
    for path in sorted((root/"historical_plans").glob("*.json")):
        UUID(path.stem)
        requests = [decode(p) for p in json.loads(path.read_text())]
        plans[path.stem] = {r.key for r in requests}
    if not plans:
        return {}
    with locked_catalog(root) as db:
        tables = {r[0] for r in db.execute("SHOW TABLES").fetchall()}
        acquired = dict((k,(n,s)) for k,n,s in db.execute(
            "SELECT batch_id,row_count,status FROM acquisition_coverage").fetchall()) if "acquisition_coverage" in tables else {}
        validated = dict(db.execute("SELECT batch_id,valid FROM historical_validation WHERE version=1").fetchall()) if "historical_validation" in tables else {}
    result = {}
    for plan,keys in plans.items():
        done = {k for k in keys if k in acquired and acquired[k][1] in ("complete","empty")}
        checked = done & validated.keys()
        passed = sum(bool(validated[k]) for k in checked)
        result[plan] = dict(total=len(keys),acquired=len(done),
            rows=sum(acquired[k][0] for k in done),
            empty=sum(acquired[k][1]=="empty" for k in done),
            validated=len(checked),passed=passed,failed=len(checked)-passed,
            awaiting_validation=len(done-checked),
            complete=bool(keys) and len(checked)==len(keys),
            valid=bool(keys) and passed==len(keys))
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",default="data/multiasset")
    p.add_argument("--watch",type=float,default=0)
    p.add_argument("--json",action="store_true")
    args=p.parse_args()
    if args.watch<0:
        p.error("Watch interval must be nonnegative")
    while True:
        reports=snapshot(args.root)
        if args.json:
            print(json.dumps(reports,indent=2),flush=True)
        else:
            for key,r in reports.items():
                print(f"{key}: {r['acquired']}/{r['total']} ({100*r['acquired']/max(1,r['total']):.1f}%) "
                      f"rows={r['rows']:,} empty={r['empty']} validated={r['validated']}/{r['total']} "
                      f"passed={r['passed']} failed={r['failed']} awaiting_validation={r['awaiting_validation']} "
                      f"complete={r['complete']} valid={r['valid']}",flush=True)
        if not args.watch:
            break
        time.sleep(args.watch)


if __name__=="__main__":
    main()
