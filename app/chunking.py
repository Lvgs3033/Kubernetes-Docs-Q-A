"""Heading-aware chunking. Code blocks are atomic: never split, never merged mid-way."""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

from .parsing import Block, Page

CHUNK_VERSION = "1"  # bump when chunking logic changes (forces re-index)
MIN_CHUNK_CHARS = 25


@dataclass
class Chunk:
    chunk_id: str
    url: str
    title: str
    section_path: list[str]
    anchor: str
    body: str
    index: int
    has_code: bool

    @property
    def section(self) -> str:
        return " > ".join(self.section_path)

    @property
    def document(self) -> str:
        """Text that is embedded and shown to the LLM: breadcrumb + body."""
        return f"{self.section}\n\n{self.body}"


def render(block: Block) -> str:
    if block.kind == "code":
        fence = "```"
        while fence in block.text:
            fence += "`"
        return f"{fence}{block.lang}\n{block.text}\n{fence}"
    return block.text


def _hard_split(text: str, limit: int) -> list[str]:
    words, pieces, cur = text.split(" "), [], ""
    for w in words:
        if cur and len(cur) + 1 + len(w) > limit:
            pieces.append(cur)
            cur = w
        else:
            cur = f"{cur} {w}" if cur else w
    if cur:
        pieces.append(cur)
    return pieces


def split_long(block: Block, limit: int) -> list[Block]:
    """Split an over-long paragraph/list/table on natural boundaries."""
    text = block.text
    if len(text) <= limit or block.kind == "code":
        return [block]
    if block.kind == "table":
        lines = text.split("\n")
        header, rows = lines[:2], lines[2:]
        parts, cur = [], []
        for row in rows:
            if cur and len("\n".join(header + cur + [row])) > limit:
                parts.append(cur)
                cur = []
            cur.append(row)
        if cur:
            parts.append(cur)
        return [Block("table", "\n".join(header + p)) for p in parts] or [block]

    if block.kind == "list":
        units, sep = text.split("\n"), "\n"
    else:
        units, sep = re.split(r"(?<=[.!?])\s+", text), " "
    flat: list[str] = []
    for u in units:
        flat.extend(_hard_split(u, limit) if len(u) > limit else [u])
    pieces, cur = [], ""
    for u in flat:
        if cur and len(cur) + len(sep) + len(u) > limit:
            pieces.append(cur)
            cur = u
        else:
            cur = f"{cur}{sep}{u}" if cur else u
    if cur:
        pieces.append(cur)
    return [Block(block.kind, p) for p in pieces]


def _join(blocks: list[Block]) -> str:
    out = ""
    prev: Block | None = None
    for b in blocks:
        r = render(b)
        if prev is None:
            out = r
        else:
            sep = "\n" if (prev.kind == "list" and b.kind == "list") else "\n\n"
            out += sep + r
        prev = b
    return out.strip()


def build_chunks(page: Page, max_chars: int = 1400) -> list[Chunk]:
    chunks: list[Chunk] = []
    url_hash = hashlib.sha1(page.url.encode()).hexdigest()[:10]
    stack: list[tuple[int, str, str]] = []  # (level, heading, anchor)
    cur: list[Block] = []
    cur_len = 0

    def path_and_anchor():
        path = [t for _, t, _ in stack] or [page.title]
        anchor = stack[-1][2] if stack else ""
        return path, anchor

    def emit(blocks: list[Block]):
        body = _join(blocks)
        has_code = any(b.kind == "code" for b in blocks)
        if len(body) < MIN_CHUNK_CHARS and not has_code:
            return
        path, anchor = path_and_anchor()
        idx = len(chunks)
        chunks.append(Chunk(f"{url_hash}-{idx:04d}", page.url, page.title, path, anchor, body, idx, has_code))

    def flush(keep_lead_in: bool = False) -> list[Block]:
        """Emit the current chunk. Optionally return a trailing 'Example:' style
        paragraph so it stays together with the code block that follows."""
        nonlocal cur, cur_len
        carry: list[Block] = []
        if keep_lead_in and len(cur) > 1 and cur[-1].kind == "para" and cur[-1].text.rstrip().endswith(":"):
            carry = [cur.pop()]
        if cur:
            emit(cur)
        cur, cur_len = list(carry), sum(len(render(b)) for b in carry)
        return carry

    def add(block: Block):
        nonlocal cur_len
        r = render(block)
        if block.kind == "code":
            if cur and cur_len + len(r) > max_chars:
                flush(keep_lead_in=True)
            cur.append(block)
            cur_len += len(r)
            if cur_len > max_chars:  # oversized atomic code block: its own chunk
                flush()
            return
        if cur and cur_len + len(r) > max_chars:
            flush()
        cur.append(block)
        cur_len += len(r) + 2

    for block in page.blocks:
        if block.kind == "heading":
            flush()
            while stack and stack[-1][0] >= block.level:
                stack.pop()
            stack.append((block.level, block.text, block.anchor))
            continue
        for piece in split_long(block, max_chars):
            add(piece)
    flush()
    return chunks
