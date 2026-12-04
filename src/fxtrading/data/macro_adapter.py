"""Macroeconomic observations retain provider real-time intervals."""
from datetime import date
import time
import httpx
import numpy as np
import pandas as pd
from . import fred
from .contracts import HistoricalRequest, HistoricalResult


class MacroAdapter:
    def __init__(self, vintage=False):
        self.vintage = vintage
        self.provider = "alfred" if vintage else "fred"

    def plan(self, store, *, start, end, symbols=None):
        for symbol in sorted(set(symbols or (fred.VINTAGE_SERIES if self.vintage else fred.SERIES))):
            yield HistoricalRequest(self.provider, "observations", (symbol,), start, end,
                                    (("schema", "2"),))

    def retrieve(self, request):
        if (request.provider, request.dataset, request.parameters) != (self.provider, "observations", (("schema", "2"),)) or len(request.symbols) != 1:
            raise ValueError("Invalid macro request")
        with httpx.Client(timeout=90) as client:
            frame = fred.observations(client, request.symbols[0], request.start, request.end,
                                      vintage=self.vintage)
        time.sleep(0.6)
        return HistoricalResult(request, frame, {
            "series_id": request.symbols[0], "start": request.start, "end": request.end,
            "vintage": self.vintage, "schema_version": 2,
            "availability_precision": "date" if self.vintage else "unknown",
            "realtime_window_start": request.start if self.vintage else None,
            "realtime_window_end": request.end if self.vintage else None})

    def validate(self, result):
        frame, req = result.frame, result.request
        keys = ["series_id", "observation_date", "realtime_start", "realtime_end"]
        errors, warnings = {}, {}
        if frame.empty or not set(keys + ["value"]).issubset(frame.columns):
            return {"valid": False, "rows": len(frame), "errors": {"empty_or_missing_columns": 1}, "warnings": {}}
        errors["null_keys"] = int(frame[keys].isna().any(axis=1).sum())
        errors["duplicate_keys"] = int(frame.duplicated(keys).sum())
        errors["unexpected_series"] = int((~frame.series_id.isin(req.symbols)).sum())
        try:
            for col in keys[1:]:
                for value in frame[col]:
                    if date.fromisoformat(value).isoformat() != value:
                        raise ValueError("Noncanonical date")
            errors["outside_observation_window"] = int(((frame.observation_date < req.start) | (frame.observation_date > req.end)).sum())
            errors["reversed_realtime_interval"] = int((frame.realtime_start > frame.realtime_end).sum())
            ordered = frame.sort_values(keys)
            previous = ordered.groupby(keys[:2]).realtime_end.shift()
            errors["overlapping_intervals"] = int((previous.notna() & (ordered.realtime_start <= previous.fillna(""))).sum())
            if self.vintage:
                errors["outside_realtime_window"] = int(((frame.realtime_start < req.start) | (frame.realtime_end > req.end)).sum())
        except (ValueError, TypeError):
            errors["invalid_dates"] = 1
        numeric = pd.to_numeric(frame.value, errors="coerce")
        errors["invalid_values"] = int((frame.value.notna() & ~np.isfinite(numeric)).sum())
        warnings["missing_values"] = int(frame.value.isna().sum())
        return {"valid": not any(errors.values()), "rows": len(frame), "errors": errors, "warnings": warnings}
