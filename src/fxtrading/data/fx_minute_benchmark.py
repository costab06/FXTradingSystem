"""Read-only provider benchmark; no catalog or Redis mutations."""
import argparse
import asyncio
import os
import tempfile
import time
from pathlib import Path
import httpx
import pandas as pd
from .fx_adapter import PAIRS, SIDES, FIELDS
from ..market.feeds.dukascopy import DukascopyHistory

def oanda(pair, start, end):
    base = os.environ.get("OANDA_API_BASE_URL","https://api-fxpractice.oanda.com").rstrip("/")
    if base.endswith("/v3"):
        base = base[:-3]
    if base not in ("https://api-fxpractice.oanda.com","https://api-fxtrade.oanda.com"):
        raise ValueError("Unrecognized OANDA host")
    instrument = pair[:3]+"_"+pair[3:]
    rows = []
    calls = 0
    with httpx.Client(timeout=90,headers={"Authorization":"Bearer "+os.environ["OANDA_API_KEY"]}) as client:
        lo = start
        while lo < end:
            hi = min(end,lo+pd.Timedelta(days=3))
            params = {"price":"MBA","granularity":"M1","from":lo.isoformat(),"to":hi.isoformat(),
                      "smooth":"false","includeFirst":"true"}
            calls += 1
            for attempt in range(5):
                try:
                    response = client.get(base+"/v3/instruments/"+instrument+"/candles",params=params)
                except httpx.TransportError:
                    if attempt == 4:
                        raise RuntimeError(f"OANDA transport failure at {lo}") from None
                    time.sleep(2**attempt)
                    continue
                if response.status_code == 200:
                    break
                if response.status_code not in (408,429,500,502,503,504) or attempt == 4:
                    raise RuntimeError(f"OANDA HTTP {response.status_code} at {lo}")
                try:
                    delay = float(response.headers.get("Retry-After",0))
                except ValueError:
                    delay = 0
                time.sleep(min(300,max(2**attempt,delay)))
            data = response.json()
            if data["instrument"] != instrument or data["granularity"] != "M1":
                raise ValueError("Unexpected response")
            for c in data["candles"]:
                t = pd.Timestamp(c["time"])
                if not lo <= t < hi:
                    continue
                if not c["complete"]:
                    raise ValueError("Incomplete historical candle")
                row = {"timestamp":t,"volume":c["volume"]}
                for side in SIDES:
                    for field in FIELDS:
                        row[side+"_"+field] = float(c[side][field[0]])
                rows.append(row)
            lo = hi
            time.sleep(.3)
    return pd.DataFrame(rows), calls

async def dukascopy(pair,start,end):
    frames = []
    hours = pd.date_range(start,end,freq="h",inclusive="left")
    async with DukascopyHistory(max_concurrent=3) as hist:
        for i in range(0,len(hours),24):
            ticks = await asyncio.gather(*(hist.fetch_hour(pair,h.to_pydatetime()) for h in hours[i:i+24]))
            for batch in ticks:
                if not batch:
                    continue
                f = hist.to_dataframe(batch).sort_index(kind="stable")
                bars = f[["bid","ask","mid"]].resample("min").ohlc()
                bars.columns = ["_".join(c) for c in bars.columns]
                bars["volume"] = f["bid"].resample("min").count()
                frames.append(bars.dropna().reset_index())
    return (pd.concat(frames,ignore_index=True) if frames else pd.DataFrame()),len(hours)

def summarize(name,frame,calls,elapsed,pair):
    print(name,"seconds:",round(elapsed,2),"logical requests:",calls,"rows:",len(frame),flush=True)
    if frame.empty:
        return frame
    frame["timestamp"] = pd.to_datetime(frame.timestamp,utc=True)
    if frame.timestamp.duplicated().any() or not (frame.timestamp==frame.timestamp.dt.floor("min")).all():
        raise ValueError("Duplicate or misaligned minute")
    frame["symbol"] = pair
    frame["available_at"] = frame.timestamp+pd.Timedelta(minutes=1)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)/"sample.parquet"
        frame.to_parquet(path,index=False,compression="zstd")
        print("bytes:",path.stat().st_size,"bytes/row:",round(path.stat().st_size/len(frame),2))
    print("first:",frame.timestamp.min(),"last:",frame.timestamp.max())
    print("median close spread pips:",((frame.ask_close-frame.bid_close)*(100 if pair.endswith("JPY") else 10000)).median())
    print("absent calendar minutes within observed span:",int((frame.timestamp.max()-frame.timestamp.min()).total_seconds()/60)+1-len(frame))
    return frame

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pair",choices=PAIRS,default="EURUSD")
    p.add_argument("--start",default="2025-01-01")
    p.add_argument("--end",default="2025-02-01",help="Exclusive UTC date")
    p.add_argument("--provider",choices=["oanda","dukascopy","both"],default="both")
    a=p.parse_args()
    start,end=pd.Timestamp(a.start,tz="UTC"),pd.Timestamp(a.end,tz="UTC")
    if not pd.Timedelta(0)<end-start<=pd.Timedelta(days=31) or start!=start.normalize() or end!=end.normalize():
        raise ValueError("Use UTC dates spanning at most 31 days")
    frames={}
    for name in ("oanda","dukascopy"):
        if a.provider not in (name,"both"):
            continue
        t=time.monotonic()
        f,calls=oanda(a.pair,start,end) if name=="oanda" else asyncio.run(dukascopy(a.pair,start,end))
        frames[name]=summarize(name,f,calls,time.monotonic()-t,a.pair)
    if len(frames)==2 and all(not f.empty for f in frames.values()):
        x,y=frames["oanda"],frames["dukascopy"]
        joined=x.merge(y,on="timestamp",suffixes=("_oanda","_dukascopy"),validate="one_to_one")
        print("Common minutes:",len(joined),"OANDA only:",len(x)-len(joined),"Dukascopy only:",len(y)-len(joined))
        diff=(joined.mid_close_oanda-joined.mid_close_dukascopy).abs()*(100 if a.pair.endswith("JPY") else 10000)
        print("Absolute midpoint close difference pips:",diff.quantile([.5,.95,.99,1]).to_dict())

if __name__=="__main__":
    main()
