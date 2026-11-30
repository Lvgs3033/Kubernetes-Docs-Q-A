"""Command line: python -m app.cli {scrape,index,run,stats}"""
from __future__ import annotations

import argparse
import logging
import sys

from .config import get_settings
from .embeddings import Embedder
from .parsing import load_page, parse_html, save_page
from .scraper import Fetcher, write_report
from .store import get_collection, index_pages
from .urls import load_urls, slug_for

log = logging.getLogger("app.cli")


def cmd_scrape(force: bool) -> int:
    s = get_settings()
    ul = load_urls(s.urls_file)
    for raw, canon in ul.duplicates:
        log.warning("duplicate URL skipped: %s (same page as %s)", raw, canon)
    for bad in ul.invalid:
        log.warning("invalid URL skipped: %s", bad)

    fetcher = Fetcher(s)
    results = [fetcher.fetch(u, force=force) for u in ul.urls]
    write_report(s, results, ul.duplicates, ul.invalid)

    ok = 0
    for r in results:
        if r.status in ("cached", "fetched") and r.path:
            html = open(r.path, "rb").read()
            page = parse_html(html, r.url)
            save_page(page, s.pages_dir / f"{slug_for(r.url)}.json")
            ok += 1
            log.info("parsed   %-90s %3d blocks  %s", r.url, len(page.blocks), page.title)
    failed = [r for r in results if r.status in ("failed", "blocked")]
    print(f"\nScrape summary: {ok} pages ok, {len(failed)} failed/blocked, "
          f"{len(ul.duplicates)} duplicate URL(s) skipped")
    for r in failed:
        print(f"  ! {r.status.upper():8} {r.url}  ({r.error})")
    return 0 if ok else 1


def cmd_index(prune: bool) -> int:
    s = get_settings()
    ul = load_urls(s.urls_file)
    pages = []
    for u in ul.urls:
        p = s.pages_dir / f"{slug_for(u)}.json"
        if p.exists():
            pages.append(load_page(p))
        else:
            log.warning("no parsed page for %s (scrape failed?) - skipping", u)
    if not pages:
        print("No parsed pages found. Run `python -m app.cli scrape` first.")
        return 1
    report = index_pages(pages, get_collection(s), Embedder(s.embed_model), s, prune=prune)
    print(
        f"\nIndex summary: {len(report.added)} added, {len(report.updated)} updated, "
        f"{len(report.unchanged)} unchanged, {len(report.removed)} pruned; "
        f"{report.total_chunks} chunks in the collection"
    )
    return 0


def cmd_stats() -> int:
    s = get_settings()
    col = get_collection(s)
    metas = col.get(include=["metadatas"])["metadatas"]
    per_page: dict[str, int] = {}
    for m in metas:
        per_page[m["url"]] = per_page.get(m["url"], 0) + 1
    print(f"{len(metas)} chunks across {len(per_page)} pages")
    for url, n in sorted(per_page.items()):
        print(f"  {n:4d}  {url}")
    return 0


def main(argv=None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(message)s", datefmt="%H:%M:%S")
    ap = argparse.ArgumentParser(prog="python -m app.cli")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sc = sub.add_parser("scrape", help="fetch (politely) and parse the pages in urls.txt")
    sc.add_argument("--force", action="store_true", help="refetch pages even if cached")
    ix = sub.add_parser("index", help="chunk, embed and store parsed pages (idempotent)")
    ix.add_argument("--no-prune", action="store_true", help="keep chunks of pages no longer in urls.txt")
    rn = sub.add_parser("run", help="scrape + index")
    rn.add_argument("--force", action="store_true")
    sub.add_parser("stats", help="show what is in the vector database")
    args = ap.parse_args(argv)

    if args.cmd == "scrape":
        return cmd_scrape(args.force)
    if args.cmd == "index":
        return cmd_index(not args.no_prune)
    if args.cmd == "stats":
        return cmd_stats()
    rc = cmd_scrape(args.force)
    return rc or cmd_index(True)


if __name__ == "__main__":
    sys.exit(main())
