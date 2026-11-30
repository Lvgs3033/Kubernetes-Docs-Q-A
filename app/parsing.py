"""HTML -> structured blocks (headings, paragraphs, lists, tables, notes, code).

Design rules
- Pick the main content container, then strip navigation/banner/footer clutter.
- Code is taken with get_text() on the <pre>: no whitespace normalisation, so
  indentation and blank lines survive byte-for-byte.
- Everything else is flattened to light markdown (backticks for inline code,
  pipe tables, "- " lists, "> **Note:**" callouts).
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

from bs4 import BeautifulSoup, Comment, NavigableString, Tag

HEADINGS = {"h1", "h2", "h3", "h4", "h5", "h6"}

# tags that never carry useful text
SKIP_TAGS = {
    "script", "style", "noscript", "template", "svg", "button", "form", "iframe",
    "img", "picture", "video", "audio", "canvas", "input", "select", "textarea",
    "link", "meta",
}
# structural clutter, removed inside the content root
NOISE_TAGS = {"nav", "header", "footer"}
NOISE_SELECTORS = [
    ".td-sidebar", ".td-toc", ".td-page-meta", ".td-breadcrumbs", ".td-heading-self-link",
    ".pre-footer", "#pre-footer", "[class*=feedback]", "#announcement", ".announcement",
    ".banner", "[role=banner]", "[role=navigation]", "[aria-label=breadcrumb]",
    ".breadcrumb", ".header-anchor", ".headerlink", ".anchorjs-link", ".edit-page",
    "#TableOfContents",
]
ROOT_SELECTORS = ["div.td-content", "main article", "article", "main", "[role=main]", "body"]

BLOCK_TAGS = {
    "p", "pre", "ul", "ol", "li", "table", "dl", "dt", "dd", "div", "section", "article",
    "main", "blockquote", "details", "figure", "figcaption", "hr", "aside", "address",
    "fieldset", "summary", *HEADINGS,
}
NOTE_LABELS = ["note", "caution", "warning", "tip", "important", "danger", "info"]


@dataclass
class Block:
    kind: str  # heading | para | list | table | code | note
    text: str
    level: int = 0  # heading level
    anchor: str = ""  # heading id
    lang: str = ""  # code language


@dataclass
class Page:
    url: str
    title: str
    blocks: list[Block] = field(default_factory=list)

    @property
    def content_hash(self) -> str:
        payload = json.dumps([self.title, [asdict(b) for b in self.blocks]], sort_keys=True)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def to_dict(self) -> dict:
        return {
            "url": self.url,
            "title": self.title,
            "content_hash": self.content_hash,
            "blocks": [asdict(b) for b in self.blocks],
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Page":
        return cls(d["url"], d["title"], [Block(**b) for b in d["blocks"]])


def save_page(page: Page, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(page.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")


def load_page(path: Path) -> Page:
    return Page.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


# --------------------------------------------------------------------------
# inline text
# --------------------------------------------------------------------------
def _inline(nodes) -> str:
    parts: list[str] = []
    for n in nodes:
        if isinstance(n, Comment):
            continue
        if isinstance(n, NavigableString):
            parts.append(re.sub(r"\s+", " ", str(n)))
            continue
        if not isinstance(n, Tag) or n.name in SKIP_TAGS:
            continue
        if n.name == "code":
            t = n.get_text()
            parts.append(f"`{t}`" if t.strip() else "")
        elif n.name == "br":
            parts.append("\n")
        elif n.name in ("strong", "b"):
            t = _inline(n.children).strip()
            parts.append(f" **{t}** " if t else "")
        elif n.name in ("p", "li", "div", "dt", "dd"):
            parts.append(" " + _inline(n.children) + " ")
        else:
            parts.append(_inline(n.children))
    text = "".join(parts)
    text = re.sub(r"[ \t]*\n[ \t]*", "\n", text)
    text = re.sub(r" {2,}", " ", text)
    # tidy spaces introduced around bold markers / punctuation
    text = re.sub(r"\*\* ([.,;:!?)])", r"**\1", text)
    return text.strip()


def inline_text(tag: Tag) -> str:
    return _inline(tag.children)


# --------------------------------------------------------------------------
# code
# --------------------------------------------------------------------------
def extract_code(el: Tag) -> tuple[str, str]:
    """Return (code, language). Whitespace inside the code is preserved exactly."""
    pres = [el] if el.name == "pre" else el.find_all("pre")
    if not pres:
        return "", ""
    pre = pres[-1]  # with Hugo line-number tables the code is in the last <pre>
    for ln in pre.select(".lnt, .ln, .linenos"):
        ln.decompose()
    code_tag = pre.find("code") or pre
    classes = (code_tag.get("class") or []) + (pre.get("class") or [])
    lang = code_tag.get("data-lang", "")
    if not lang:
        for c in classes:
            if c.startswith("language-"):
                lang = c[len("language-"):]
    text = code_tag.get_text().replace("\r\n", "\n")
    return text.strip("\n"), lang


# --------------------------------------------------------------------------
# block walking
# --------------------------------------------------------------------------
def _classes(tag: Tag) -> list[str]:
    return tag.get("class") or []


def walk(node: Tag, out: list[Block]) -> None:
    buf: list = []

    def flush():
        text = _inline(buf)
        buf.clear()
        if text:
            out.append(Block("para", text))

    for child in node.children:
        if isinstance(child, Comment):
            continue
        if isinstance(child, NavigableString):
            buf.append(child)
            continue
        if not isinstance(child, Tag) or child.name in SKIP_TAGS:
            continue
        if child.name not in BLOCK_TAGS:
            buf.append(child)  # inline element
            continue
        flush()
        handle_block(child, out)
    flush()


def handle_block(el: Tag, out: list[Block]) -> None:
    name = el.name
    classes = _classes(el)

    if name in HEADINGS:
        text = inline_text(el).strip(" #¶")
        if text:
            out.append(Block("heading", text, level=int(name[1]), anchor=el.get("id", "")))
    elif name == "p":
        text = inline_text(el)
        if text:
            out.append(Block("para", text))
    elif name == "pre":
        code, lang = extract_code(el)
        if code.strip():
            out.append(Block("code", code, lang=lang))
    elif name in ("ul", "ol"):
        emit_list(el, out, 0)
    elif name == "table":
        if "lntable" in classes:
            code, lang = extract_code(el)
            if code.strip():
                out.append(Block("code", code, lang=lang))
        else:
            emit_table(el, out)
    elif name == "dl":
        for c in el.children:
            if not isinstance(c, Tag):
                continue
            if c.name == "dt":
                t = inline_text(c)
                if t:
                    out.append(Block("para", f"**{t}**"))
            elif c.name == "dd":
                walk(c, out)
    elif name == "hr":
        return
    elif name == "div" and ("highlight" in classes or "chroma" in classes):
        code, lang = extract_code(el)
        if code.strip():
            out.append(Block("code", code, lang=lang))
    elif name == "div" and "alert" in classes:
        emit_note(el, out)
    else:  # div, section, article, blockquote, details, li, ... -> look inside
        walk(el, out)


def emit_note(el: Tag, out: list[Block]) -> None:
    label = ""
    heading = el.find(class_="alert-heading")
    if heading is not None:
        label = heading.get_text(" ", strip=True).rstrip(":")
        heading.decompose()
    inner: list[Block] = []
    walk(el, inner)
    if not inner:
        return
    first = inner[0]
    if first.kind == "para":
        plain = first.text.replace("*", "").strip().lower()
        already_labelled = any(plain.startswith(w + ":") for w in NOTE_LABELS)
        if already_labelled:  # e.g. "**Note:** text" is already a callout
            first.text = "> " + first.text
        else:
            if not label:
                tokens = classes_lower(el)
                label = next((w.capitalize() for w in NOTE_LABELS if w in tokens and w != "info"), "Note")
            first.text = f"> **{label}:** {first.text}"
        first.kind = "note"
    out.extend(inner)


def classes_lower(el: Tag) -> list[str]:
    out = []
    for c in _classes(el):
        out.extend(c.lower().split("-"))
        out.append(c.lower())
    return out


def emit_list(lst: Tag, out: list[Block], depth: int) -> None:
    ordered = lst.name == "ol"
    try:
        n = int(lst.get("start") or 1)
    except ValueError:
        n = 1
    for li in lst.find_all("li", recursive=False):
        marker = f"{n}." if ordered else "-"
        n += 1
        buf: list = []
        first = True

        def flush_item():
            nonlocal first
            text = _inline(buf)
            buf.clear()
            if text:
                prefix = f"{marker} " if first else "  "
                out.append(Block("list", "  " * depth + prefix + text))
                first = False

        for child in li.children:
            if isinstance(child, Comment):
                continue
            if isinstance(child, NavigableString):
                buf.append(child)
            elif not isinstance(child, Tag) or child.name in SKIP_TAGS:
                continue
            elif child.name == "p":
                buf.append(child)
                buf.append(NavigableString(" "))
            elif child.name in ("ul", "ol"):
                flush_item()
                emit_list(child, out, depth + 1)
            elif child.name in BLOCK_TAGS:
                flush_item()
                handle_block(child, out)
            else:
                buf.append(child)
        flush_item()


def _cell(cell: Tag) -> str:
    text = inline_text(cell).replace("|", "\\|")
    return text.replace("\n", "<br>")


def emit_table(tbl: Tag, out: list[Block]) -> None:
    rows = []
    for tr in tbl.find_all("tr"):
        cells = [_cell(c) for c in tr.find_all(["th", "td"], recursive=False)]
        if cells:
            rows.append(cells)
    if not rows:
        return
    width = max(len(r) for r in rows)
    rows = [r + [""] * (width - len(r)) for r in rows]
    lines = ["| " + " | ".join(rows[0]) + " |", "| " + " | ".join(["---"] * width) + " |"]
    lines += ["| " + " | ".join(r) + " |" for r in rows[1:]]
    out.append(Block("table", "\n".join(lines)))


# --------------------------------------------------------------------------
# page level
# --------------------------------------------------------------------------
def _select_root(soup: BeautifulSoup) -> Tag:
    for sel in ROOT_SELECTORS:
        found = soup.select_one(sel)
        if found is not None and found.get_text(strip=True):
            return found
    return soup


def _clean(root: Tag, soup: BeautifulSoup) -> None:
    # keep the file name of downloadable code samples, drop the copy widgets
    for icon in root.select(".copy-code-icon"):
        name = ""
        a = icon.find("a")
        if a is not None:
            name = a.get("download") or a.get_text(strip=True)
        if name:
            p = soup.new_tag("p")
            p.string = f"Example file: `{name}`"
            icon.replace_with(p)
        else:
            icon.decompose()
    for sel in NOISE_SELECTORS:
        for el in root.select(sel):
            if not el.decomposed:
                el.decompose()
    for tag in root.find_all(list(NOISE_TAGS | SKIP_TAGS)):
        if not tag.decomposed:
            tag.decompose()


def parse_html(html: str | bytes, url: str) -> Page:
    soup = BeautifulSoup(html, "html.parser")
    title_tag = soup.find("title")
    root = _select_root(soup)
    _clean(root, soup)
    blocks: list[Block] = []
    walk(root, blocks)

    title = next((b.text for b in blocks if b.kind == "heading" and b.level == 1), "")
    if not title and title_tag is not None:
        title = title_tag.get_text(strip=True).split("|")[0].strip()
    return Page(url=url, title=title or url, blocks=blocks)
