"""Quelle 'wikipedia_de': zufällige Artikel als Klartext über die öffentliche MediaWiki-API."""
from __future__ import annotations

import json
from collections.abc import Iterator
from urllib.parse import urlencode

from .net import NetError, PoliteClient

API = "https://de.wikipedia.org/w/api.php"
PARAMS = {
    "action": "query", "format": "json", "formatversion": "2",
    "generator": "random", "grnnamespace": "0", "grnlimit": "1",
    "prop": "extracts", "explaintext": "1", "maxlag": "5",
}


class WikipediaSource:
    name = "wikipedia_de"

    def __init__(self, client: PoliteClient, max_requests: int = 100_000, max_failures: int = 3) -> None:
        self.client = client
        self.max_requests = max_requests
        self.max_failures = max_failures

    def iter_documents(self) -> Iterator[str]:
        failures = 0
        url = f"{API}?{urlencode(PARAMS)}"
        for n in range(1, self.max_requests + 1):
            try:
                data = json.loads(self.client.get_text(url, check_robots=False))
            except (NetError, json.JSONDecodeError) as e:
                failures += 1
                print(f"  WARNUNG: Wikipedia-Abruf fehlgeschlagen ({e})", flush=True)
                if failures >= self.max_failures:
                    print("  WARNUNG: zu viele Fehler – wikipedia_de wird übersprungen.", flush=True)
                    return
                continue
            failures = 0
            for page in (data.get("query") or {}).get("pages", []):
                text = page.get("extract") or ""
                if n % 25 == 0:
                    print(f"  [wikipedia_de] {n} Artikel abgerufen (zuletzt: {page.get('title')})", flush=True)
                if text:
                    yield text
