import dataclasses
import hashlib

import pytest
from fastapi.testclient import TestClient

from app import api
from app.config import Settings
from app.errors import LLMError, VectorStoreError
from app.parsing import Block, Page
from app.qa import Answer, Source
from app.retrieval import Retriever
from app.store import get_collection, index_pages


class FakeEmbedder:
    model_name = "fake"

    def _vec(self, text):
        h = hashlib.sha256(text.encode()).digest()
        return [b / 255 for b in h[:16]]

    def embed_passages(self, texts):
        return [self._vec(t) for t in texts]

    def embed_query(self, t):
        return self._vec(t)


def mk_page(text="Pods run containers and are the smallest unit in Kubernetes."):
    return Page("https://x.io/p/", "P", [Block("heading", "P", 1, "p"), Block("para", text),
                                         Block("heading", "Sub", 2, "sub"), Block("para", "Another paragraph with enough text.")])


@pytest.fixture
def env(tmp_path):
    s = dataclasses.replace(Settings(), data_dir=tmp_path)
    return s, get_collection(s), FakeEmbedder()


def test_reindex_is_idempotent_and_replaces_changed_pages(env):
    s, col, emb = env
    r1 = index_pages([mk_page()], col, emb, s)
    n = col.count()
    assert r1.added and n == 2
    r2 = index_pages([mk_page()], col, emb, s)         # same content again
    assert r2.unchanged and col.count() == n            # no duplicates
    changed = mk_page("COMPLETELY NEW TEXT about something else entirely, long enough.")
    r3 = index_pages([changed], col, emb, s)
    assert r3.updated and col.count() == n
    docs = " ".join(col.get()["documents"])
    assert "COMPLETELY NEW TEXT" in docs and "smallest unit" not in docs   # old chunks gone


def test_prune_removes_pages_not_in_list(env):
    s, col, emb = env
    index_pages([mk_page()], col, emb, s)
    other = Page("https://x.io/other/", "O", [Block("heading", "O", 1), Block("para", "x" * 60)])
    index_pages([other], col, emb, s, prune=True)
    assert {m["url"] for m in col.get()["metadatas"]} == {"https://x.io/other/"}


def test_retriever_empty_index_raises(env):
    from app.errors import IndexNotReady
    s, col, emb = env
    with pytest.raises(IndexNotReady):
        Retriever(col, emb, s).search("anything")


def test_retriever_returns_hits_with_sources(env):
    s, col, emb = env
    index_pages([mk_page()], col, emb, s)
    res = Retriever(col, emb, s).search("Pods run containers")
    assert res.hits and res.hits[0].url == "https://x.io/p/"
    assert res.hits[0].link.startswith("https://x.io/p/#")


# ---------------- API ----------------
class StubQA:
    def __init__(self, behaviour):
        self.behaviour = behaviour
        self.retriever = type("R", (), {"count": lambda self: 3})()

    def ask(self, q):
        if isinstance(self.behaviour, Exception):
            raise self.behaviour
        return self.behaviour


def client_with(behaviour):
    api.app.dependency_overrides[api.get_qa] = lambda: StubQA(behaviour)
    return TestClient(api.app, raise_server_exceptions=False)


def teardown_function(_):
    api.app.dependency_overrides.clear()


def test_api_answer_with_sources():
    src = Source("Pods", "https://x.io/p/", "Pods > Sub", "https://x.io/p/#sub")
    c = client_with(Answer("A Pod is...", False, None, [src]))
    r = c.post("/ask", json={"question": "What is a Pod?"})
    assert r.status_code == 200
    body = r.json()
    assert body["refused"] is False and body["sources"][0]["section"] == "Pods > Sub"


def test_api_refusal_signal():
    c = client_with(Answer("I can't answer that", True, "no_relevant_content", []))
    body = c.post("/ask", json={"question": "capital of France?"}).json()
    assert body["refused"] is True and body["refusal_reason"] == "no_relevant_content" and body["sources"] == []


@pytest.mark.parametrize("payload", [{}, {"question": ""}, {"question": "   "}, {"question": "x" * 1001}, {"question": 5}])
def test_api_bad_input_422(payload):
    r = client_with(Answer("x", False)).post("/ask", json=payload)
    assert r.status_code == 422 and r.json()["error"]["code"] == "invalid_request"


def test_api_vector_store_failure_503():
    r = client_with(VectorStoreError("db down")).post("/ask", json={"question": "hello there"})
    assert r.status_code == 503 and r.json()["error"]["code"] == "vector_store_unavailable"


def test_api_llm_failure_502():
    r = client_with(LLMError("llm down")).post("/ask", json={"question": "hello there"})
    assert r.status_code == 502 and r.json()["error"]["code"] == "llm_error"


def test_api_unexpected_error_500():
    r = client_with(RuntimeError("boom")).post("/ask", json={"question": "hello there"})
    assert r.status_code == 500 and r.json()["error"]["code"] == "internal_error"
