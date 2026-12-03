"""Audit immutable historical bar partitions without materializing pandas frames."""
import argparse
import json
from pathlib import Path
import re

import duckdb
from .catalog import locked_catalog


def audit(root, provider, dataset, *, keys=("symbol", "timestamp"), memory_limit="2GB"):
    root = Path(root).resolve()
    if not keys or len(set(keys)) != len(keys) or any(not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", k) for k in keys):
        raise ValueError("Invalid observation keys")
    with locked_catalog(root) as catalog:
        entries = catalog.execute("SELECT path,row_count FROM partitions WHERE provider=? AND dataset=?", [provider,dataset]).fetchall()
    if not entries:
        raise ValueError("No matching partitions")
    paths = [str(root / p) for p, _ in entries]
    quoted = ",".join('"' + k + '"' for k in keys)
    nulls = " OR ".join('"' + k + '" IS NULL' for k in keys)
    scratch = root / "audit_tmp"
    scratch.mkdir(exist_ok=True)
    with duckdb.connect(config={"memory_limit": memory_limit, "temp_directory": str(scratch), "threads": "2"}) as db:
        db.execute("SET TimeZone='UTC'")
        db.read_parquet(paths, union_by_name=True).create_view("raw_bars")
        raw, null_count = db.execute(f"SELECT count(*), count(*) FILTER (WHERE {nulls}) FROM raw_bars").fetchone()
        db.execute("CREATE TEMP TABLE canonical AS SELECT DISTINCT * FROM raw_bars")
        canonical, symbols, first, last = db.execute("SELECT count(*),count(DISTINCT symbol),min(timestamp),max(timestamp) FROM canonical").fetchone()
        conflicts, conflict_rows = db.execute(f"""SELECT count(*),coalesce(sum(n),0) FROM
            (SELECT count(*) n FROM canonical GROUP BY {quoted} HAVING count(*)>1)""").fetchone()
        invalid = db.execute("""SELECT count(*) FROM canonical WHERE
            open IS NULL OR high IS NULL OR low IS NULL OR close IS NULL OR volume IS NULL
            OR NOT isfinite(open) OR NOT isfinite(high) OR NOT isfinite(low) OR NOT isfinite(close)
            OR NOT isfinite(volume) OR least(open,high,low,close,volume)<0
            OR high<greatest(open,low,close) OR low>least(open,high,close)""").fetchone()[0]
        by_underlying = []
        if dataset == "option_bulk_1Day":
            by_underlying = [{"option_root": r[0], "contracts": r[1], "rows": r[2]}
                for r in db.execute("""SELECT regexp_extract(symbol,'^(.+)[0-9]{6}[CP][0-9]{8}$',1) AS option_root,
                    count(DISTINCT symbol),count(*) FROM canonical GROUP BY 1 ORDER BY 1""").fetchall()]
    expected = sum(n for _,n in entries)
    return {"provider":provider,"dataset":dataset,"partitions":len(paths),
        "catalog_rows":expected,"raw_rows":raw,"canonical_distinct_rows":canonical,
        "identical_duplicate_rows":raw-canonical,"conflicting_keys":conflicts,
        "conflicting_rows":conflict_rows,"null_key_rows":null_count,
        "invalid_bar_rows":invalid,"unique_symbols":symbols,
        "first_observation":str(first),"last_observation":str(last),
        "by_option_root":by_underlying,
        "valid":raw==expected and not (conflicts or null_count or invalid)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",default="data/multiasset")
    p.add_argument("--provider",default="alpaca")
    p.add_argument("--dataset",default="option_bulk_1Day")
    p.add_argument("--memory-limit",default="2GB")
    args = p.parse_args()
    report = audit(args.root,args.provider,args.dataset,memory_limit=args.memory_limit)
    print(json.dumps(report,indent=2))
    raise SystemExit(0 if report["valid"] else 1)


if __name__ == "__main__":
    main()
