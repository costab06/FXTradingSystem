"""UTC calendar-month partitions; inclusive request dates."""
from calendar import monthrange
from datetime import date, timedelta
import numpy as np
import pandas as pd
from .contracts import HistoricalRequest, HistoricalResult
from .fx_adapter import PAIRS, SIDES, FIELDS
from .fx_minute_benchmark import oanda

PARAMS = (("granularity","M1"),("price","MBA"),("schema","1"))
COLUMNS = ["symbol","timestamp","available_at","volume"] + [s+"_"+f for s in SIDES for f in FIELDS]

class FXMinuteAdapter:
    def plan(self, store, *, start, end, symbols=None):
        a,b = date.fromisoformat(start),date.fromisoformat(end)
        if a>b:
            raise ValueError("Invalid interval")
        for symbol in sorted(set(symbols or PAIRS)):
            if symbol not in PAIRS:
                raise ValueError("Unknown FX pair")
            cursor=a
            while cursor<=b:
                last=min(b,date(cursor.year,cursor.month,monthrange(cursor.year,cursor.month)[1]))
                yield HistoricalRequest("oanda","fx_minute",(symbol,),cursor.isoformat(),last.isoformat(),PARAMS)
                cursor=last+timedelta(days=1)

    def retrieve(self, request):
        if (request.provider,request.dataset,request.parameters)!=("oanda","fx_minute",PARAMS) or len(request.symbols)!=1 or request.symbols[0] not in PAIRS:
            raise ValueError("Invalid minute request")
        lo=pd.Timestamp(request.start,tz="UTC")
        hi=pd.Timestamp(request.end,tz="UTC")+pd.Timedelta(days=1)
        if hi-lo>pd.Timedelta(days=31) or hi>pd.Timestamp.now(tz="UTC"):
            raise ValueError("Request must be a completed interval of at most 31 days")
        frame,calls=oanda(request.symbols[0],lo,hi)
        if frame.empty:
            frame=pd.DataFrame(columns=COLUMNS)
        else:
            frame["timestamp"]=pd.to_datetime(frame.timestamp,utc=True)
            frame["available_at"]=frame.timestamp+pd.Timedelta(minutes=1)
            frame["symbol"]=request.symbols[0]
            frame=frame[COLUMNS].sort_values("timestamp").reset_index(drop=True)
        return HistoricalResult(request,frame,{"logical_requests":calls,"response_rows":len(frame),
            "availability":"minute_end_proxy","volume":"price_update_count","compression":"zstd"})

    def validate(self,result):
        f,r=result.frame,result.request
        lo=pd.Timestamp(r.start,tz="UTC")
        hi=pd.Timestamp(r.end,tz="UTC")+pd.Timedelta(days=1)
        minutes=int((hi-lo)/pd.Timedelta(minutes=1))
        errors={"response_count":int(result.metadata.get("response_rows")!=len(f)),
                "request_count":int(result.metadata.get("logical_requests")!=(minutes+4319)//4320)}
        warnings={"absent_calendar_minutes":max(0,minutes-len(f)),
                  "sparse_calendar_coverage":int(len(f)<minutes*.5)}
        if f.empty:
            return {"valid":not any(errors.values()),"rows":0,"errors":errors,"warnings":warnings}
        if not set(COLUMNS).issubset(f.columns):
            errors["missing_columns"]=1
            return {"valid":False,"rows":len(f),"errors":errors,"warnings":warnings}
        t=pd.to_datetime(f.timestamp,utc=True)
        available=pd.to_datetime(f.available_at,utc=True)
        errors.update(duplicate_keys=int(f.duplicated(["symbol","timestamp"]).sum()),
            unexpected_symbol=int((~f.symbol.isin(r.symbols)).sum()),
            nulls=int(f[COLUMNS].isna().any(axis=1).sum()),
            outside_window=int(((t<lo)|(t>=hi)).sum()),
            alignment=int((t!=t.dt.floor("min")).sum()),
            availability=int((available!=t+pd.Timedelta(minutes=1)).sum()))
        for side in SIDES:
            o,h,l,c=(f[side+"_"+x] for x in FIELDS)
            errors[side+"_ohlc"]=int((~np.isfinite(o)|~np.isfinite(h)|~np.isfinite(l)|~np.isfinite(c)|(l<=0)|(h<o)|(h<c)|(l>o)|(l>c)).sum())
        errors["crossed_prices"]=int(sum((f["bid_"+x]>f["ask_"+x]).sum() for x in FIELDS))
        errors["volume"]=int((~np.isfinite(f.volume)|(f.volume<0)|(f.volume%1!=0)).sum())
        gaps=t.sort_values().diff().dt.total_seconds().div(60).dropna()
        warnings["largest_internal_gap_minutes"]=int(gaps.max()) if len(gaps) else 0
        return {"valid":not any(errors.values()),"rows":len(f),"errors":errors,"warnings":warnings}
