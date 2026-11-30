from pathlib import Path

from app.chunking import build_chunks
from app.parsing import parse_html

HTML = (Path(__file__).parent / "sample_page.html").read_text()
EXPECTED_CODE = """apiVersion: v1
kind: Pod
metadata:
  name: nginx

spec:
  containers:
  - name: nginx
    image: nginx:1.14.2
    ports:
    - containerPort: 80"""


def page():
    return parse_html(HTML, "https://x.io/pods/")


def test_clutter_removed_content_kept():
    text = "\n".join(b.text for b in page().blocks)
    for junk in ("KubeCon", "Sidebar link", "Edit this page", "Copyright", "Was this page helpful", "Home Docs"):
        assert junk not in text
    assert "smallest deployable unit" in text
    assert "`kubectl get pods`" in text
    assert page().title == "Pods"


def test_code_exact():
    codes = [b for b in page().blocks if b.kind == "code"]
    assert len(codes) == 1
    assert codes[0].text == EXPECTED_CODE  # indentation + blank line preserved byte-for-byte
    assert codes[0].lang == "yaml"


def test_lists_notes_tables():
    blocks = page().blocks
    lists = [b.text for b in blocks if b.kind == "list"]
    assert "- Pending" in lists and "  - sub item" in lists
    note = next(b for b in blocks if b.kind == "note")
    assert note.text.startswith("> **Note:**")
    table = next(b for b in blocks if b.kind == "table").text
    assert "| Value | Description |" in table and "container \\| running" in table


def test_chunks_keep_heading_and_never_split_code():
    chunks = build_chunks(page(), max_chars=200)  # tiny limit forces lots of splitting
    code_chunks = [c for c in chunks if "```yaml" in c.body]
    assert len(code_chunks) == 1
    assert EXPECTED_CODE in code_chunks[0].body
    c = code_chunks[0]
    assert c.section_path == ["Pods", "Example"] and c.anchor == "example"
    assert "Here is a manifest:" in c.body  # lead-in paragraph travels with its code
    assert all(ch.url == "https://x.io/pods/" for ch in chunks)
    assert len({ch.chunk_id for ch in chunks}) == len(chunks)


def test_oversized_code_is_one_chunk():
    big = "x: 1\n" * 200
    html = f"<main><h1>T</h1><h2 id='a'>A</h2><pre><code>{big}</code></pre></main>"
    chunks = build_chunks(parse_html(html, "https://x.io/t/"), max_chars=300)
    assert sum(big.strip("\n") in c.body for c in chunks) == 1
