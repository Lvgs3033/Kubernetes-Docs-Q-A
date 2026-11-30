import dataclasses

import pytest

from app.config import Settings
from app.scraper import Fetcher
from app.urls import load_urls, normalize_url


def test_normalize_drops_fragment_and_adds_slash():
    a = normalize_url("https://x.io/docs/service")
    b = normalize_url("https://x.io/docs/service/#defining-a-service")
    assert a == b == "https://x.io/docs/service/"
    with pytest.raises(ValueError):
        normalize_url("not a url")


def test_load_urls_dedupes(tmp_path):
    f = tmp_path / "u.txt"
    f.write_text("https://x.io/a/\nhttps://x.io/a\nhttps://x.io/a/#frag\n\n# c\nhttps://x.io/b/\n")
    ul = load_urls(f)
    assert ul.urls == ["https://x.io/a/", "https://x.io/b/"]
    assert len(ul.duplicates) == 2


class Resp:
    def __init__(self, status=200, text="", ctype="text/html", headers=None):
        self.status_code, self.text, self.content = status, text, text.encode()
        self.headers = {"Content-Type": ctype, **(headers or {})}


class FakeSession:
    def __init__(self, routes):
        self.routes, self.calls = routes, []

    def get(self, url, headers=None, timeout=None):
        self.calls.append(url)
        return self.routes.get(url, Resp(404))


def make_fetcher(tmp_path, routes):
    s = dataclasses.replace(Settings(), data_dir=tmp_path, request_delay=1.0, max_retries=2)
    sleeps = []
    f = Fetcher(s, FakeSession(routes), sleep=sleeps.append, clock=lambda: 0.0)
    return f, sleeps


def test_fetch_caches_and_handles_404(tmp_path):
    routes = {
        "https://x.io/robots.txt": Resp(200, "User-agent: *\nDisallow: /private/\n", "text/plain"),
        "https://x.io/ok/": Resp(200, "<html>ok</html>"),
    }
    f, _ = make_fetcher(tmp_path, routes)
    assert f.fetch("https://x.io/ok/").status == "fetched"
    n = len(f.session.calls)
    assert f.fetch("https://x.io/ok/").status == "cached"   # no refetch
    assert len(f.session.calls) == n
    r = f.fetch("https://x.io/missing/")
    assert r.status == "failed" and r.http_status == 404
    assert f.fetch("https://x.io/private/page/").status == "blocked"  # robots.txt respected
    assert "https://x.io/private/page/" not in f.session.calls


def test_rate_limit_sleeps_between_requests(tmp_path):
    routes = {"https://x.io/a/": Resp(200, "<html>a</html>"), "https://x.io/b/": Resp(200, "<html>b</html>")}
    f, sleeps = make_fetcher(tmp_path, routes)
    f.fetch("https://x.io/a/")
    f.fetch("https://x.io/b/")
    assert any(abs(s - 1.0) < 1e-6 for s in sleeps)  # clock frozen at 0 => full delay each time


def test_retries_on_503_then_fails(tmp_path):
    routes = {"https://x.io/flaky/": Resp(503)}
    f, _ = make_fetcher(tmp_path, routes)
    r = f.fetch("https://x.io/flaky/")
    assert r.status == "failed"
    assert f.session.calls.count("https://x.io/flaky/") == 2  # max_retries
