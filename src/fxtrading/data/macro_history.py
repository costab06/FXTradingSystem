"""Date-level macro history; never substitute latest FRED for ALFRED."""
from datetime import date, timedelta
from .history import HistoricalReader, HistoricalConflict

KEYS = ("series_id", "observation_date", "realtime_start", "realtime_end")
OBS_KEYS = ["series_id", "observation_date"]


class MacroHistory:
    def __init__(self, root):
        self.reader = HistoricalReader(root)

    def _read(self, provider, symbols, start, end):
        if isinstance(symbols, str):
            symbols = [symbols]
        return self.reader.read(provider, "observations", keys=KEYS,
            time_column="observation_date", symbol_column="series_id",
            symbols=symbols, start=start, end=end, date_only=True)

    def latest(self, symbols, start, end):
        """Retrospective FRED snapshot, not historical information."""
        frame = self._read("fred", symbols, start, end)
        if frame.duplicated(OBS_KEYS).any():
            raise HistoricalConflict("Multiple FRED snapshots; select a retrieval explicitly")
        return frame

    def revisions(self, symbols, start, end):
        """All recorded ALFRED intervals, including missing values."""
        return self._read("alfred", symbols, start, end)

    def first_recorded(self, symbols, start, end):
        """Earliest recorded interval, not necessarily original release."""
        return self.revisions(symbols, start, end).drop_duplicates(OBS_KEYS).reset_index(drop=True)

    def as_of(self, symbols, start, end, *, information_date):
        """Inclusive vintage boundaries; unavailable observations are absent."""
        day = date.fromisoformat(information_date).isoformat()
        if isinstance(symbols, str):
            symbols = [symbols]
        elif symbols is not None:
            symbols = list(symbols)
        # Establish series-level vintage horizon independently of requested
        # observation dates, so an empty observation window is not an error.
        history = self.revisions(symbols, "1900-01-01", "2200-01-01")
        horizons = history.groupby("series_id").realtime_end.max()
        if symbols is not None and set(symbols) - set(horizons.index):
            raise ValueError("Requested series lacks validated vintage history")
        if (horizons < day).any():
            raise ValueError("Information date exceeds recorded vintage horizon")
        frame = self.revisions(symbols, start, end)
        selected = frame.loc[(frame.realtime_start <= day) &
                             (frame.realtime_end >= day) &
                             (frame.observation_date <= day)]
        if selected.duplicated(OBS_KEYS).any():
            raise HistoricalConflict("Ambiguous vintage intervals")
        return selected.reset_index(drop=True)

    def for_decision(self, symbols, start, end, *, decision_date):
        """Use the preceding calendar day; no intraday release assumption."""
        day = date.fromisoformat(decision_date) - timedelta(days=1)
        return self.as_of(symbols, start, end, information_date=day.isoformat())
