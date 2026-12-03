"""Explicit conservative availability assumptions, not provider guarantees."""
import pandas as pd

def daily_option_availability(timestamps):
    """Next Eastern calendar midnight, returned in UTC.

    Reject naive timestamps and unexpected session labels.
    Does not establish actual publication or revision times.
    """
    idx = pd.DatetimeIndex(timestamps)
    if idx.tz is None or idx.hasnans:
        raise ValueError("Timezone-aware non-null timestamps required")
    local = idx.tz_convert("America/New_York")
    if not (local == local.normalize()).all():
        raise ValueError("Expected Eastern midnight daily session labels")
    return (local.tz_localize(None) + pd.DateOffset(days=1)).tz_localize(
        "America/New_York").tz_convert("UTC")
