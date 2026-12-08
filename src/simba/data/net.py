"""Höfliche HTTP-Abrufe: User-Agent aus der Konfig, Rate-Limit je Host, robots.txt. Siehe docs/03."""
from __future__ import annotations

import time
import urllib.error
import urllib.request
import urllib.robotparser
from urllib.parse import urlparse


class NetError(Exception):
    """Netzwerkfehler, den Quellen als 'überspringen' behandeln."""


class PoliteClient:
    def __init__(self, user_agent: str, requests_per_second: float = 1.0, timeout: float = 30.0) -> None:
        self.user_agent = user_agent
        self.min_interval = 1.0 / max(requests_per_second, 1e-6)
        self.timeout = timeout
        self._last: dict[str, float] = {}
        self._robots: dict[str, urllib.robotparser.RobotFileParser | None] = {}

    def _wait(self, host: str) -> None:
        last = self._last.get(host)
        if last is not None:
            delay = self.min_interval - (time.monotonic() - last)
            if delay > 0:
                time.sleep(delay)
        self._last[host] = time.monotonic()

    def _raw_get(self, url: str) -> bytes:
        host = urlparse(url).netloc
        self._wait(host)
        req = urllib.request.Request(url, headers={"User-Agent": self.user_agent})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return resp.read()
        except (urllib.error.URLError, OSError, ValueError) as e:
            raise NetError(f"{url}: {e}") from e

    def allowed(self, url: str) -> bool:
        """robots.txt prüfen; ist robots.txt nicht erreichbar, gilt 'erlaubt'."""
        p = urlparse(url)
        base = f"{p.scheme}://{p.netloc}"
        if base not in self._robots:
            rp = urllib.robotparser.RobotFileParser()
            try:
                rp.parse(self._raw_get(base + "/robots.txt").decode("utf-8", "replace").splitlines())
                self._robots[base] = rp
            except NetError:
                self._robots[base] = None
        rp = self._robots[base]
        return True if rp is None else rp.can_fetch(self.user_agent, url)

    def get_text(self, url: str, check_robots: bool = True, retries: int = 2) -> str:
        if check_robots and not self.allowed(url):
            raise NetError(f"robots.txt verbietet {url}")
        err: Exception | None = None
        for attempt in range(retries + 1):
            try:
                return self._raw_get(url).decode("utf-8", "replace")
            except NetError as e:
                err = e
                if "429" in str(e) or "503" in str(e):
                    time.sleep(5 * (attempt + 1))
        raise NetError(str(err))
