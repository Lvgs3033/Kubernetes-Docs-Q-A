# Kubernetes Docs Q&A 

A small service that scrapes 12 Kubernetes v1.33 documentation pages, indexes them, and answers
questions **only** from that content, with page + section references. Questions the docs don't
cover are refused with a clear `refused: true` signal.

```
urls.txt ─► scraper ─► parser ─► chunker ─► embeddings ─► ChromaDB ─┐
 (robots, rate limit,  (clean HTML →  (heading-aware,    (bge-small)                 │
  cache, retries)       blocks)        code atomic)                                  ▼
                                                  question ─► hybrid retrieval ─► similarity gate ─► LLM (JSON) ─► answer + sources
                                                              (dense + BM25, RRF)   (refuse if low)   (refuse if not covered)
```

## 1. Setup (clean machine)

Requires Python 3.10+ and internet access (docs site, first-run model download ~130 MB, LLM API).

```bash
git clone <your-repo-url> && cd appmixo-docs-qa
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env                 # Windows: copy .env.example .env
# edit .env and set LLM_API_KEY (free Gemini key: https://aistudio.google.com/apikey)

python -m app.cli run                # scrape + index  (≈ 20 s: 1 s politeness delay per request)
uvicorn app.api:app --reload         # start the API on http://127.0.0.1:8000  (docs: /docs)
```

Ask a question:

```bash
curl -s localhost:8000/ask -H 'content-type: application/json' \
  -d '{"question": "What is a headless Service?"}' | python -m json.tool

# out-of-scope -> refused
curl -s localhost:8000/ask -H 'content-type: application/json' \
  -d '{"question": "What is the capital of France?"}' | python -m json.tool
```

Example response shape:

```json
{
  "question": "...",
  "answer": "...markdown answer grounded in the docs...",
  "refused": false,
  "refusal_reason": null,
  "sources": [{"title": "Service", "url": ".../service/", "section": "Service > Headless Services",
               "link": ".../service/#headless-services"}]
}
```
A refusal returns `"refused": true`, `"refusal_reason": "no_relevant_content" | "not_covered_by_docs"`, `"sources": []`.

### Commands

| Command | What it does |
|---|---|
| `python -m app.cli scrape [--force]` | fetch + parse pages (cached pages are not refetched unless `--force`) |
| `python -m app.cli index [--no-prune]` | chunk, embed, store. Safe to re-run |
| `python -m app.cli run` | scrape + index |
| `python -m app.cli stats` | chunks per page in the DB |
| `python scripts/evaluate.py` | quality report (see §4) |
| `pytest` | unit + API tests (no network / API key needed) |

### Error responses

All errors share `{"error": {"code", "message", "details?"}}`:

| Situation | HTTP | code |
|---|---|---|
| missing / blank (<3 chars) / too long (>1000) / non-string question | 422 | `invalid_request` |
| index empty (forgot to run indexing) | 503 | `index_not_ready` |
| ChromaDB failure | 503 | `vector_store_unavailable` |
| embedding model can't load | 503 | `embedding_model_unavailable` |
| `LLM_API_KEY` missing | 503 | `llm_not_configured` |
| LLM auth / rate-limit (free Gemini tier is rate-limited) / timeout / network / invalid output | 502 | `llm_error` |
| anything else | 500 | `internal_error` |

## 2. Design choices

**Scraping & cleaning** (`app/scraper.py`, `app/parsing.py`)
- URLs are normalised (fragment dropped, trailing slash added), so `…/service`, `…/service/` and
  `…/service/#defining-a-service` collapse to **one** page → the duplicate is logged and skipped.
- The broken URL (`…/pods/does-not-exist/`) returns 404 → logged as failed in `data/scrape_report.json`,
  the run continues, and it is never indexed. 429/5xx are retried with backoff; 4xx are not.
- Polite: `robots.txt` is fetched and obeyed (incl. `Crawl-delay`; if it is unreachable we assume *disallowed*),
  ≥1 s between requests, descriptive User-Agent, and raw HTML is cached in `data/raw/` so nothing is refetched.
- Parsing uses BeautifulSoup. It selects the main content container, drops nav/sidebar/banner/footer/feedback/
  "edit this page"/heading-anchor widgets, and converts the rest into typed blocks: headings, paragraphs,
  nested lists, markdown tables, `> **Note:**` callouts and code. Code is read with `get_text()` on the `<pre>`
  with **no whitespace normalisation**, so indentation and blank lines are preserved exactly (tested).

**Chunking** (`app/chunking.py`)
- Chunks follow the heading hierarchy (`Pods > Pod lifecycle > …`); each carries its page URL, section path
  and heading anchor (so sources can deep-link). The breadcrumb is part of the embedded text.
- Target ≤1400 chars (~350 tokens, safely within the embedder's 512-token window).
- **Code blocks are atomic**: never split. A lead-in line ending in ":" ("Here is a manifest:") travels with its code.
  A code block larger than the limit becomes its own oversized chunk rather than being cut.
  Long tables split by rows with the header repeated; long prose splits on sentence boundaries.

**Idempotent indexing** (`app/store.py`)
- Deterministic chunk ids (`sha1(url)[:10]-NNNN`) + a per-page signature (content hash + chunk settings +
  embedding model). Re-running: unchanged pages are skipped; a changed page is upserted and its stale chunks deleted;
  pages dropped from `urls.txt` are pruned. Covered by tests.

**Embedding model: `BAAI/bge-small-en-v1.5` via `fastembed`** – strong retrieval quality for its size (384-d),
runs locally on CPU through ONNX (no PyTorch, no API key, no cost, reproducible on a clean machine).

**Vector DB: ChromaDB (persistent, cosine)** – zero-ops embedded store; trivial to run from the README; supports
metadata filters used for per-page replacement. Qdrant/Pinecone would be the choice at larger scale/multi-user.

**Retrieval: hybrid dense + BM25 with Reciprocal Rank Fusion.** Kubernetes docs are full of exact identifiers
(`maxSurge`, `ClusterIP`, `startupProbe`) where lexical matching beats embeddings; dense handles paraphrases.

**LLM: Google Gemini Flash (default `gemini-3.6-flash`) via Gemini's OpenAI-compatible endpoint** – fast, cheap,
free tier available through Google AI Studio, large context, and good at strict JSON output. The `openai` client is
used against `https://generativelanguage.googleapis.com/v1beta/openai/`, so the model is just an env var (`LLM_MODEL`)
and can be swapped without code changes. `temperature=0`. *Note:* `gemini-2.0-flash` was announced for shutdown
(June 1, 2026) and is no longer served; `gemini-3.6-flash` is Google's listed replacement. Check
https://ai.google.dev/gemini-api/docs/deprecations if a model name is rejected.

**Refusal: two layers.**
1. *Similarity gate* – if the best dense cosine similarity is below `MIN_SIMILARITY` (default 0.50) we refuse
   without calling the LLM (cheap, and clearly unrelated questions never reach the model).
2. *LLM gate* – the prompt forces `{"answerable": bool, ...}` and forbids outside knowledge. This catches
   on-topic-sounding questions the pages don't actually cover.
The threshold is tunable: `python scripts/evaluate.py --retrieval-only --sweep` prints the trade-off.

## 3. Project layout

```
app/        config, urls, scraper, parsing, chunking, embeddings, store, retrieval, llm, qa, api, cli
scripts/    evaluate.py
eval/       questions.json   (sample labeled set, see §4)
tests/      parsing, chunking, scraper politeness, idempotent indexing, API errors, QA logic
data/       created at runtime: raw HTML cache, parsed pages, Chroma DB, scrape report
```

## 4. Evaluation

```bash
python scripts/evaluate.py                          # full pipeline (needs Gemini key; waits 4.5 s between calls for free-tier limits)
python scripts/evaluate.py --retrieval-only --sweep # retrieval + gate only, plus threshold table
python scripts/evaluate.py --questions path/to/provided_questions.json   # use the official labeled set
```

Reports: Hit@1/3/5 and MRR (is an expected page in the top-k), out-of-scope questions correctly refused,
in-scope questions wrongly refused, answers citing an expected page, and every failure with the retrieved
sections. The loader accepts JSON or JSONL with `question`, `answerable`/`in_scope`, `expected_urls`/`source`.

`eval/questions.json` is **my own** 23-question starter set (17 in-scope, 6 out-of-scope) – replace/extend it
with the provided labeled questions.

### Results

> ⚠️ Fill this in with your real run before submitting:
>
> | Metric | Result |
> |---|---|
> | Hit@1 | _x/17_ |
> | Hit@3 | _x/17_ |
> | Hit@5 | _x/17_ |
> | MRR | _x_ |
> | Out-of-scope refused | _x/6_ |
> | In-scope wrongly refused | _x/17_ |

## 5. Known limitations

- Dense similarity gate threshold (0.50) is a starting point; bge-small scores are compressed, so tune it with `--sweep` on your questions.
- Only the 12 listed pages are indexed; follow-up/“see also” pages are out of scope by design, so such questions are refused.
- HTML parsing is tuned for the Kubernetes/Docsy layout; other sites would need new selectors.
- Single-turn Q&A: no conversation memory. No reranker; no answer-level faithfulness check beyond the LLM's JSON gate.
- Chroma + in-process BM25 are fine for hundreds of chunks, not millions.
- `robots.txt` unreachable ⇒ treated as disallowed (conservative); just re-run.

## 6. What I would improve

- Cross-encoder reranker (e.g. `bge-reranker-base`) over the top 20 before the LLM.
- Calibrate the refusal threshold automatically on a held-out set; add an answer-grounding check (NLI/citation verification).
- Streaming answers, response caching, request rate limiting/auth on the API.
- Conditional GET (ETag/Last-Modified) so changed pages are detected without full refetch; scheduled refresh.
- Docker image + CI running `pytest` and the evaluation.

## 7. What broke (and how it was fixed)

- Anchor fragments and a missing trailing slash made one page look like three URLs → canonical URL normalisation.
- Callouts like `<div class="alert alert-info"><strong>Note:</strong>…` initially became `**Info:** **Note:** …` → label now taken from the content first, CSS class only as fallback.
- If `robots.txt` can't be fetched the scraper reported "disallowed by robots.txt", which was misleading → blocked results now carry the real reason.

## 8. AI tools used

Claude (Anthropic) was used to help design and write the code, tests and this README. I reviewed, ran and
understood all of it. *(Edit this section so it accurately describes your own use.)*
