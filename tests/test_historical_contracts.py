import hashlib
import json

import pandas as pd
import pytest

from fxtrading.data.contracts import HistoricalRequest, HistoricalResult
from fxtrading.data.catalog import catalog_lock
from fxtrading.workflows.acquisition import acquire_request


def request(dataset="option_bulk_1Day", parameters=()):
    return HistoricalRequest("alpaca", dataset, ("B", "A", "A"),
                             "2024-02-01", "2024-02-02", parameters)


def test_legacy_key():
    expected = hashlib.sha256(json.dumps(
        [["A", "B"], "2024-02-01", "2024-02-02"],
        separators=(",", ":")).encode()).hexdigest()
    assert request().key == expected


def test_dataset_and_parameters_separate_keys():
    assert len({request().key, request("equity_daily").key,
                request("equity_daily", (("feed", "iex"),)).key,
                request("equity_daily", (("feed", "sip"),)).key}) == 4


def test_invalid_interval():
    with pytest.raises(ValueError):
        HistoricalRequest("alpaca", "equity_daily", ("A",), "2024-02-02", "2024-02-01")


@pytest.mark.parametrize("empty", [True, False])
def test_shared_acquisition_idempotency(tmp_path, empty):
    class Adapter:
        calls = 0

        def retrieve(self, req):
            self.calls += 1
            return HistoricalResult(req, pd.DataFrame({"symbol": [] if empty else ["A"]}), {})

    adapter = Adapter()
    req = request("equity_daily")
    with catalog_lock(tmp_path):
        first = acquire_request(tmp_path, req, adapter)
        second = acquire_request(tmp_path, req, adapter)
    assert first == second
    assert first["status"] == ("empty" if empty else "complete")
    assert adapter.calls == 1
