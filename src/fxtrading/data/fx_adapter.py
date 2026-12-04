"""OANDA daily candles, labeled by New York session opening date."""
from datetime import date, datetime, time, timedelta
from itertools import combinations
from zoneinfo import ZoneInfo
import os
import httpx
import numpy as np
import pandas as pd
from .contracts import HistoricalRequest, HistoricalResult

CURRENCIES = ("EUR","GBP","AUD","NZD","USD","CAD","CHF","JPY")
PAIRS = tuple(a+b for a,b in combinations(CURRENCIES,2))
NY = ZoneInfo("America/New_York")
PARAMS = (("alignment","17-America/New_York"),("price","MBA"),("schema","1"))
FIELDS = ("open","high","low","close")
SIDES = ("bid","ask","mid")


def boundary(day):
    return pd.Timestamp(datetime.combine(date.fromisoformat(day),time(17),NY)).tz_convert("UTC")


class FXAdapter:
    def plan(self, store, *, start, end, symbols=None):
        a,b = date.fromisoformat(start),date.fromisoformat(end)
        if a>b:
            raise ValueError("Invalid interval")
        for symbol in sorted(set(symbols or PAIRS)):
            if symbol not in PAIRS:
                raise ValueError("Unknown FX pair: "+symbol)
            cursor = a
            while cursor<=b:
                last = min(b,date(cursor.year,12,31))
                yield HistoricalRequest("oanda","fx_daily",(symbol,),cursor.isoformat(),last.isoformat(),PARAMS)
                cursor = last+timedelta(days=1)

    def retrieve(self, request):
        if (request.provider,request.dataset,request.parameters)!=("oanda","fx_daily",PARAMS) or len(request.symbols)!=1 or request.symbols[0] not in PAIRS:
            raise ValueError("Invalid FX request")
        symbol = request.symbols[0]
        instrument = symbol[:3]+"_"+symbol[3:]
        base = os.environ.get("OANDA_API_BASE_URL","https://api-fxpractice.oanda.com").rstrip("/")
        if base.endswith("/v3"):
            base = base[:-3]
        if base not in ("https://api-fxpractice.oanda.com","https://api-fxtrade.oanda.com"):
            raise ValueError("Unrecognized OANDA API host")
        lo = boundary(request.start)
        hi = boundary((date.fromisoformat(request.end)+timedelta(days=1)).isoformat())
        if hi-lo>pd.Timedelta(days=367):
            raise ValueError("FX request exceeds annual window")
        with httpx.Client(timeout=60,headers={"Authorization":"Bearer "+os.environ["OANDA_API_KEY"]}) as client:
            response = client.get(base+"/v3/instruments/"+instrument+"/candles",params={
                "price":"MBA","granularity":"D","from":lo.isoformat(),"to":hi.isoformat(),
                "dailyAlignment":17,"alignmentTimezone":"America/New_York","smooth":"false","includeFirst":"true"})
            if response.status_code!=200:
                raise RuntimeError(f"OANDA HTTP {response.status_code} for {instrument}")
            payload = response.json()
        if payload["instrument"]!=instrument or payload["granularity"]!="D":
            raise ValueError("Unexpected candle response")
        rows = []
        incomplete = 0
        for candle in payload["candles"]:
            stamp = pd.Timestamp(candle["time"])
            if not lo<=stamp<hi:
                continue
            if not candle["complete"]:
                incomplete += 1
                continue
            local = stamp.tz_convert(NY)
            row = {"symbol":symbol,"timestamp":stamp,"session_date":local.date().isoformat(),
                   "available_at":boundary((local.date()+timedelta(days=1)).isoformat()),
                   "volume":candle["volume"]}
            for side in SIDES:
                for field in FIELDS:
                    row[side+"_"+field] = float(candle[side][field[0]])
            rows.append(row)
        return HistoricalResult(request,pd.DataFrame(rows),{"alignment":"17-America/New_York",
            "availability":"session_end_proxy","volume":"price_update_count","incomplete":incomplete,
            "response_candles":len(payload["candles"]),"source_host":base})

    def validate(self,result):
        f,r = result.frame,result.request
        errors = {"incomplete":int(result.metadata.get("incomplete",0))}
        if f.empty:
            errors["unverified_empty"] = int("response_candles" not in result.metadata)
            return {"valid":not any(errors.values()),"rows":0,"errors":errors,"warnings":{"empty":1}}
        errors["duplicate_keys"] = int(f.duplicated(["symbol","timestamp"]).sum())
        errors["unexpected_symbol"] = int((~f.symbol.isin(r.symbols)).sum())
        errors["nulls"] = int(f.isna().any(axis=1).sum())
        errors["outside_window"] = int(((f.session_date<r.start)|(f.session_date>r.end)).sum())
        errors["alignment"] = sum(t!=boundary(d) for t,d in zip(f.timestamp,f.session_date))
        errors["availability"] = sum(t!=boundary((date.fromisoformat(d)+timedelta(days=1)).isoformat()) for t,d in zip(f.available_at,f.session_date))
        for side in SIDES:
            o,h,l,c = (f[side+"_"+x] for x in FIELDS)
            errors[side+"_ohlc"] = int((~np.isfinite(o)|~np.isfinite(h)|~np.isfinite(l)|~np.isfinite(c)|(l<=0)|(h<o)|(h<c)|(l>o)|(l>c)).sum())
        errors["crossed_prices"] = int(sum((f["bid_"+x]>f["ask_"+x]).sum() for x in FIELDS))
        errors["volume"] = int((~np.isfinite(f.volume)|(f.volume<0)|(f.volume%1!=0)).sum())
        return {"valid":not any(errors.values()),"rows":len(f),"errors":errors,"warnings":{}}
