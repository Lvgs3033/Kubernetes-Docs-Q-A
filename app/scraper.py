"""Polite fetching: robots.txt, rate limiting, retries, on-disk cache."""
from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from urllib.parse import urlparse
from urllib.robotparser import RobotFileParser

import requests

from .config import Settings
from .urls import slug_for

log = logging.getLogger(__name__)

RETRY_STATUS = {429, 500, 502, 503, 504}


@dataclass
class FetchResult:
    url: str
    status: str  # cached | fetched | failed | blocked
    path: str | None = None
    http_status: int | None = None
    error: str | None = None


class RobotsPolicy:
    def __init__(self, parser: RobotFileParser | None, deny_all: bool, token: str, reason: str = ""):
        self.parser = parser
        self.deny_all = deny_all
        self.token = token
        self.reason = reason

    def can_fetch(self, url: str) -> bool:
        if self.deny_all:
            return False
        if self.parser is None:
            return True
        return self.parser.can_fetch(self.token, url)

    def crawl_delay(self) -> float:
        if self.parser is None:
            return 0.0
        try:
            return float(self.parser.crawl_delay(self.token) or 0.0)
        except Exception:  # noqa: BLE001
            return 0.0


class Fetcher:
    def __init__(self, settings: Settings, session=None, sleep=time.sleep, clock=time.monotonic):
        self.s = settings
        self.session = session or requests.Session()
        self.sleep = sleep
        self.clock = clock
        self._robots: dict[str, RobotsPolicy] = {}
        self._last_request: dict[str, float] = {}
        self._token = settings.user_agent.split("/")[0].strip() or "*"

    # ---- paths -----------------------------------------------------------
    def raw_path(self, url: str) -> Path:
        return self.s.raw_dir / f"{slug_for(url)}.html"

    # ---- politeness ------------------------------------------------------
    def _headers(self) -> dict:
        return {"User-Agent": self.s.user_agent, "Accept": "text/html,application/xhtml+xml"}

    def _throttle(self, host: str, delay: float) -> None:
        last = self._last_request.get(host)
        if last is not None:
            wait = delay - (self.clock() - last)
            if wait > 0:
                self.sleep(wait)
        self._last_request[host] = self.clock()

    def _policy(self, url: str) -> RobotsPolicy:
        p = urlparse(url)
        origin = f"{p.scheme}://{p.netloc}"
        if origin in self._robots:
            return self._robots[origin]
        robots_url = f"{origin}/robots.txt"
        self._throttle(p.netloc, self.s.request_delay)
        policy: RobotsPolicy
        try:
            r = self.session.get(robots_url, headers=self._headers(), timeout=self.s.request_timeout)
            if r.status_code == 200:
                rp = RobotFileParser()
                rp.parse(r.text.splitlines())
                policy = RobotsPolicy(rp, False, self._token)
                log.info("robots.txt loaded from %s", robots_url)
            elif 400 <= r.status_code < 500:
                policy = RobotsPolicy(None, False, self._token)  # no robots.txt => allowed
                log.info("no robots.txt (%s) - crawling allowed", r.status_code)
            else:
                policy = RobotsPolicy(None, True, self._token, f"robots.txt unavailable (HTTP {r.status_code})")  # be conservative
                log.warning("robots.txt returned %s - treating site as disallowed", r.status_code)
        except requests.RequestException as e:
            policy = RobotsPolicy(None, True, self._token, f"could not fetch robots.txt ({type(e).__name__}) - check your network")
            log.warning("could not fetch robots.txt (%s) - treating site as disallowed", e)
        self._robots[origin] = policy
        return policy

    # ---- fetching --------------------------------------------------------
    def fetch(self, url: str, force: bool = False) -> FetchResult:
        path = self.raw_path(url)
        if path.exists() and not force:
            log.info("cached   %s", url)
            return FetchResult(url, "cached", str(path))

        policy = self._policy(url)
        if not policy.can_fetch(url):
            log.warning("blocked by robots.txt: %s", url)
            return FetchResult(url, "blocked", error=policy.reason or "disallowed by robots.txt")

        host = urlparse(url).netloc
        delay = max(self.s.request_delay, policy.crawl_delay())
        last_error = "unknown error"
        http_status = None
        for attempt in range(1, self.s.max_retries + 1):
            self._throttle(host, delay)
            try:
                resp = self.session.get(url, headers=self._headers(), timeout=self.s.request_timeout)
            except requests.RequestException as e:
                last_error = f"{type(e).__name__}: {e}"
                log.warning("attempt %d/%d failed for %s: %s", attempt, self.s.max_retries, url, last_error)
                self.sleep(2**attempt)
                continue

            http_status = resp.status_code
            if resp.status_code == 200:
                ctype = resp.headers.get("Content-Type", "")
                if "html" not in ctype.lower():
                    return FetchResult(url, "failed", http_status=200, error=f"unexpected content-type {ctype!r}")
                path.parent.mkdir(parents=True, exist_ok=True)
                tmp = path.with_suffix(".tmp")
                tmp.write_bytes(resp.content)
                os.replace(tmp, path)
                log.info("fetched  %s", url)
                return FetchResult(url, "fetched", str(path), 200)
            if resp.status_code in RETRY_STATUS:
                last_error = f"HTTP {resp.status_code}"
                retry_after = resp.headers.get("Retry-After", "")
                wait = int(retry_after) if retry_after.isdigit() else 2**attempt
                log.warning("HTTP %s for %s - retrying in %ss", resp.status_code, url, wait)
                self.sleep(min(wait, 30))
                continue
            log.error("HTTP %s for %s - skipping", resp.status_code, url)
            return FetchResult(url, "failed", http_status=resp.status_code, error=f"HTTP {resp.status_code}")

        return FetchResult(url, "failed", http_status=http_status, error=last_error)


def write_report(settings: Settings, results: list[FetchResult], duplicates, invalid) -> None:
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "results": [asdict(r) for r in results],
        "duplicate_urls_skipped": [{"raw": raw, "canonical": canon} for raw, canon in duplicates],
        "invalid_urls": invalid,
    }
    settings.report_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
