"""SchwabClient transport errors."""
import pytest


def test_schwab_timeout_becomes_market_data_unavailable_so_chains_fall_back():
    import requests
    from src.data.models import MarketDataUnavailable
    from src.data.schwab import SchwabClient

    class Slow:
        def request(self, *a, **k):
            raise requests.exceptions.ReadTimeout("Read timed out. (read timeout=20)")

    c = SchwabClient.__new__(SchwabClient)
    c.http, c._token = Slow(), lambda: "tok"
    with pytest.raises(MarketDataUnavailable, match="ReadTimeout"):
        c._request("GET", "/marketdata/v1/chains")
