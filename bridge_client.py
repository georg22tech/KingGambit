import json
from datetime import datetime, timedelta, timezone
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode, urlparse
from urllib.request import Request, urlopen

import pandas as pd


class MT5BridgeClient:
    def __init__(self, base_url, token, timeout=30):
        self.base_url = base_url.strip().rstrip("/")
        self.token = token.strip()
        self.timeout = timeout
        parsed = urlparse(self.base_url)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            raise ValueError("Bridge URL must begin with http:// or https://.")
        if not self.token:
            raise ValueError("Bridge token cannot be empty.")

    def _get(self, path, params=None):
        url = f"{self.base_url}{path}"
        if params:
            url = f"{url}?{urlencode(params)}"
        request = Request(
            url,
            headers={
                "Authorization": f"Bearer {self.token}",
                "Accept": "application/json",
            },
        )
        try:
            with urlopen(request, timeout=self.timeout) as response:
                return json.loads(response.read().decode("utf-8"))
        except HTTPError as exc:
            try:
                detail = json.loads(exc.read().decode("utf-8")).get("detail", str(exc))
            except (json.JSONDecodeError, UnicodeDecodeError):
                detail = str(exc)
            raise RuntimeError(f"Bridge request failed: {detail}") from exc
        except URLError as exc:
            raise RuntimeError(f"Cannot reach MT5 bridge: {exc.reason}") from exc

    def health(self):
        return self._get("/health")

    def search_symbols(self, query="", limit=1000):
        payload = self._get("/symbols", {"query": query, "limit": limit})
        return payload["symbols"]

    def get_bars(self, symbol, timeframe="M30", days=365):
        end = datetime.now(timezone.utc)
        start = end - timedelta(days=days)
        payload = self._get(
            f"/bars/{quote(symbol, safe='')}",
            {
                "timeframe": timeframe,
                "date_from": start.isoformat(),
                "date_to": end.isoformat(),
            },
        )
        data = pd.DataFrame(payload["bars"])
        if not data.empty:
            data["time"] = pd.to_datetime(data["time"], utc=True)
        return data
