"""Independent reconciliation of stored OANDA daily candles."""
import argparse
import json
import duckdb
import pandas as pd
from .catalog import locked_catalog
from .history import HistoricalReader
from .fx_adapter import FXAdapter, PAIRS, PARAMS
from .contracts import HistoricalRequest, HistoricalResult

def audit(root):
    reader = HistoricalReader(root)
    with locked_catalog(root) as db:
        parts = db.execute("SELECT path,row_count FROM partitions WHERE provider='oanda' AND dataset='fx_daily'").fetchall()
        coverage = dict((k,(n,s)) for k,n,s in db.execute("SELECT batch_id,row_count,status FROM acquisition_coverage").fetchall())
    paths = [str(reader.root/p) for p,n in parts]
    with duckdb.connect() as db:
        raw = db.execute("SELECT count(*) FROM read_parquet(?)",[paths]).fetchone()[0]
    f = reader.fx_daily("1900-01-01T00:00:00Z","2200-01-01T00:00:00Z",sessions="all")
    f["year"] = f.session_date.str[:4].astype(int)
    f["weekday"] = pd.to_datetime(f.session_date).dt.day_of_week
    f["spread_pips"] = (f.ask_close-f.bid_close)*f.symbol.map(lambda s:100 if s.endswith("JPY") else 10000)
    reports = []
    adapter = FXAdapter()
    errors = 0
    expected_rows = 0
    empty = []
    missing_batches = []
    for req in adapter.plan(None,start="2002-01-01",end="2026-12-02"):
        state = coverage.get(req.key)
        if state is None:
            missing_batches.append(req.key)
        else:
            expected_rows += state[0]
            if state[1]=="empty":
                empty.append({"symbol":req.symbols[0],"year":req.start[:4]})
    for (symbol,year),g in f.groupby(["symbol","year"]):
        req = HistoricalRequest("oanda","fx_daily",(symbol,),f"{year}-01-01",g.session_date.max(),PARAMS)
        report = adapter.validate(HistoricalResult(req,g,{}))
        errors += sum(report["errors"].values())
        regular = g[g.weekday.isin([6,0,1,2,3])]
        expected = pd.date_range(g.session_date.min(),g.session_date.max())
        expected = expected[expected.day_of_week.isin([6,0,1,2,3])]
        absent = sorted(set(expected.strftime("%Y-%m-%d"))-set(regular.session_date))
        reports.append({"symbol":symbol,"year":int(year),"rows":len(g),
            "first":g.session_date.min(),"last":g.session_date.max(),
            "regular":len(regular),"weekend":len(g)-len(regular),
            "absent_regular_dates_within_observed_span":absent,
            "weekday_statistics":[{"weekday":int(day),"rows":len(h),
                "median_updates":float(h.volume.median()),
                "median_close_spread_pips":float(h.spread_pips.median())}
                for day,h in g.groupby("weekday")]})
    catalog = sum(n for p,n in parts)
    return {"partitions":len(parts),"catalog_rows":catalog,"raw_rows":raw,
        "canonical_rows":len(f),"identical_duplicates":raw-len(f),
        "plan_rows":expected_rows,"pairs":sorted(f.symbol.unique().tolist()),
        "empty_batches":empty,"missing_batches":missing_batches,"validation_errors":int(errors),
        "annual":reports,"valid":bool(raw==catalog and len(f)==expected_rows and not errors
            and not missing_batches and set(f.symbol)==set(PAIRS))}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",default="data/multiasset")
    args=p.parse_args()
    result=audit(args.root)
    print(json.dumps(result,indent=2))
    if not result["valid"]:
        raise SystemExit(1)

if __name__=="__main__":
    main()
