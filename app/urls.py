"""Loading, normalising and de-duplicating the URL list."""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlparse, urlunparse


def normalize_url(raw: str) -> str:
    """Canonical form used as the page identity.

    - drops the #fragment (same page, different anchor)
    - adds a trailing slash to paths without a file extension
      (the docs site redirects /service -> /service/)
    """
    raw = raw.strip()
    p = urlparse(raw)
    if p.scheme not in ("http", "https") or not p.netloc:
        raise ValueError(f"not a valid http(s) URL: {raw!r}")
    path = p.path or "/"
    last = path.rsplit("/", 1)[-1]
    if not path.endswith("/") and "." not in last:
        path += "/"
    return urlunparse((p.scheme.lower(), p.netloc.lower(), path, "", p.query, ""))


def slug_for(url: str) -> str:
    """Stable, readable file-name stem for a URL."""
    p = urlparse(url)
    readable = re.sub(r"[^a-zA-Z0-9]+", "-", p.path).strip("-")[-70:] or "root"
    return f"{readable}-{hashlib.sha1(url.encode()).hexdigest()[:8]}"


@dataclass
class UrlList:
    urls: list[str] = field(default_factory=list)
    duplicates: list[tuple[str, str]] = field(default_factory=list)  # (raw, canonical)
    invalid: list[str] = field(default_factory=list)


def load_urls(path: Path) -> UrlList:
    result = UrlList()
    seen: set[str] = set()
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        try:
            canon = normalize_url(line)
        except ValueError:
            result.invalid.append(line)
            continue
        if canon in seen:
            result.duplicates.append((line, canon))
            continue
        seen.add(canon)
        result.urls.append(canon)
    return result
