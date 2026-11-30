#!/usr/bin/env python
"""Evaluate retrieval accuracy and out-of-scope refusals on a labeled question set.

Usage:
  python scripts/evaluate.py                       # full pipeline (needs LLM key)
  python scripts/evaluate.py --retrieval-only      # no LLM calls; refusal = similarity gate only
  python scripts/evaluate.py --questions my.json   # use the labeled set you were given
  python scripts/evaluate.py --retrieval-only --sweep   # similarity-threshold trade-off table

Accepted question format (JSON list or JSONL). Per item:
  question            (required)
  answerable          true/false   (aliases: in_scope; or out_of_scope / should_refuse = inverse)
  expected_urls       list of page URLs (aliases: expected_url, source, sources, url)
  expected_section    optional substring that should appear in a retrieved section heading
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.api import get_qa  # noqa: E402
from app.errors import AppError  # noqa: E402
from app.urls import normalize_url  # noqa: E402


def load_questions(path: Path) -> list[dict]:
    text = Path(path).read_text(encoding="utf-8").strip()
    if text.startswith("["):
        raw = json.loads(text)
    else:
        raw = [json.loads(line) for line in text.splitlines() if line.strip()]
    items = []
    for i, r in enumerate(raw, 1):
        if "answerable" in r:
            answerable = bool(r["answerable"])
        elif "in_scope" in r:
            answerable = bool(r["in_scope"])
        elif "out_of_scope" in r:
            answerable = not r["out_of_scope"]
        elif "should_refuse" in r:
            answerable = not r["should_refuse"]
        else:
            answerable = bool(r.get("expected_urls") or r.get("expected_url") or r.get("source"))
        urls = r.get("expected_urls") or r.get("expected_url") or r.get("sources") or r.get("source") or r.get("url") or []
        if isinstance(urls, str):
            urls = [urls]
        items.append(
            {
                "id": r.get("id", f"q{i:02d}"),
                "question": r["question"],
                "answerable": answerable,
                "expected_urls": [normalize_url(u) for u in urls],
                "expected_section": r.get("expected_section"),
            }
        )
    return items


def first_rank(urls: list[str], expected: list[str]) -> int | None:
    for i, u in enumerate(urls, 1):
        if normalize_url(u) in expected:
            return i
    return None


def pct(n: int, d: int) -> str:
    return f"{n}/{d} ({100 * n / d:.1f}%)" if d else "n/a"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", default="eval/questions.json")
    ap.add_argument("--k", type=int, default=5, help="top-k used for retrieval metrics")
    ap.add_argument("--retrieval-only", action="store_true")
    ap.add_argument("--sweep", action="store_true", help="show refusal-threshold trade-off")
    ap.add_argument("--delay", type=float, default=4.5, help="seconds between LLM calls (free Gemini tier is rate-limited)")
    ap.add_argument("--json-out", help="write per-question results to this file")
    args = ap.parse_args()

    questions = load_questions(Path(args.questions))
    qa = get_qa()
    qa.s = type(qa.s)(**{**vars(qa.s), "top_k": args.k})  # honour --k

    rows, failures = [], []
    for q in questions:
        row = {"id": q["id"], "question": q["question"], "answerable": q["answerable"]}
        try:
            if args.retrieval_only:
                result, refused = qa.retrieve_only(q["question"])
                retrieved, top_sim = result.hits, result.top_similarity
                cited_urls = None
                reason = "no_relevant_content" if refused else None
            else:
                ans = qa.ask(q["question"])
                retrieved, top_sim, refused, reason = ans.retrieved, ans.top_similarity, ans.refused, ans.refusal_reason
                cited_urls = [s.url for s in ans.sources]
                time.sleep(args.delay)
        except AppError as e:
            print(f"ERROR on {q['id']}: {e.code}: {e.message}")
            return 2
        urls = [h.url for h in retrieved]
        rank = first_rank(urls, q["expected_urls"]) if q["answerable"] else None
        section_ok = None
        if q["answerable"] and q["expected_section"]:
            section_ok = any(q["expected_section"].lower() in h.section.lower() for h in retrieved)
        row.update(rank=rank, refused=refused, reason=reason, top_similarity=round(top_sim, 3),
                   retrieved=[f"{h.url} :: {h.section}" for h in retrieved],
                   cited=cited_urls, section_ok=section_ok)
        rows.append(row)

        if q["answerable"]:
            if rank is None:
                failures.append((q, row, "RETRIEVAL MISS: expected page not in top-%d" % args.k))
            if refused:
                failures.append((q, row, f"FALSE REFUSAL ({reason})"))
            elif cited_urls is not None and not any(normalize_url(u) in q["expected_urls"] for u in cited_urls):
                failures.append((q, row, "WRONG CITATION: cited pages do not include an expected page"))
        elif not refused:
            failures.append((q, row, "MISSED REFUSAL: answered an out-of-scope question"))

    ans_rows = [r for r in rows if r["answerable"]]
    oos_rows = [r for r in rows if not r["answerable"]]
    print("\n" + "=" * 70)
    print(f"Questions: {len(rows)} ({len(ans_rows)} answerable, {len(oos_rows)} out-of-scope)  "
          f"mode={'retrieval-only' if args.retrieval_only else 'full pipeline'}  k={args.k}")
    print("=" * 70)
    for k in sorted({1, 3, args.k}):
        hit = sum(1 for r in ans_rows if r["rank"] and r["rank"] <= k)
        print(f"Retrieval Hit@{k:<2}: {pct(hit, len(ans_rows))}")
    mrr = sum(1 / r["rank"] for r in ans_rows if r["rank"]) / len(ans_rows) if ans_rows else 0
    print(f"Retrieval MRR   : {mrr:.3f}")
    sect = [r for r in ans_rows if r["section_ok"] is not None]
    if sect:
        print(f"Section hit@{args.k}  : {pct(sum(r['section_ok'] for r in sect), len(sect))}")
    print(f"Out-of-scope correctly refused: {pct(sum(r['refused'] for r in oos_rows), len(oos_rows))}")
    print(f"In-scope wrongly refused      : {pct(sum(r['refused'] for r in ans_rows), len(ans_rows))}")
    if not args.retrieval_only:
        cit = [r for r in ans_rows if r["cited"] is not None and not r["refused"]]
        good = sum(1 for r in cit if any(normalize_url(u) in
                   next(q["expected_urls"] for q in questions if q["id"] == r["id"]) for u in r["cited"]))
        print(f"Answers citing an expected page: {pct(good, len(cit))}")

    if failures:
        print(f"\nFAILURES ({len(failures)})")
        print("-" * 70)
        for q, row, why in failures:
            print(f"[{q['id']}] {why}\n   Q: {q['question']}\n   top similarity: {row['top_similarity']}")
            if q["expected_urls"]:
                print(f"   expected: {', '.join(q['expected_urls'])}")
            for line in row["retrieved"][:3]:
                print(f"   got:      {line}")
            print()
    else:
        print("\nNo failures.")

    if args.sweep:
        print("\nThreshold sweep (best dense cosine similarity vs. refusal gate)")
        print(f"{'threshold':>9} | {'oos refused':>14} | {'in-scope wrongly refused':>26}")
        for t in [x / 100 for x in range(30, 81, 5)]:
            oos = sum(1 for r in oos_rows if r["top_similarity"] < t)
            wrong = sum(1 for r in ans_rows if r["top_similarity"] < t)
            print(f"{t:9.2f} | {pct(oos, len(oos_rows)):>14} | {pct(wrong, len(ans_rows)):>26}")

    if args.json_out:
        Path(args.json_out).write_text(json.dumps(rows, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
