import dataclasses

from app.config import Settings
from app.llm import LLMOutput, parse_output
from app.qa import DocsQA
from app.retrieval import Hit, SearchResult
import pytest
from app.errors import LLMError


def hit(i, url="https://x.io/a/", sec="A > B"):
    return Hit(f"id{i}", "doc", url, "A", sec, "b", 0.1, 0.8)


class R:
    def __init__(self, sim, hits):
        self.res = SearchResult(hits, sim)

    def search(self, q, k=None):
        return self.res


class L:
    def __init__(self, out):
        self.out, self.called = out, False

    def answer(self, q, hits):
        self.called = True
        return self.out


S = dataclasses.replace(Settings(), min_similarity=0.5)


def test_low_similarity_refuses_without_calling_llm():
    llm = L(LLMOutput(True, "x", [1]))
    a = DocsQA(R(0.3, [hit(1)]), llm, S).ask("capital of France?")
    assert a.refused and a.refusal_reason == "no_relevant_content" and not llm.called


def test_llm_can_refuse():
    a = DocsQA(R(0.7, [hit(1)]), L(LLMOutput(False, "", [])), S).ask("q")
    assert a.refused and a.refusal_reason == "not_covered_by_docs"


def test_answer_cites_only_used_passages_and_dedupes():
    hits = [hit(1, "https://x.io/a/", "A > B"), hit(2, "https://x.io/c/", "C"), hit(3, "https://x.io/a/", "A > B")]
    a = DocsQA(R(0.8, hits), L(LLMOutput(True, "ans", [1, 3, 9])), S).ask("q")
    assert not a.refused and [s.url for s in a.sources] == ["https://x.io/a/"]


def test_answer_without_valid_citation_falls_back_to_top_hit():
    a = DocsQA(R(0.8, [hit(1), hit(2, "https://x.io/c/")]), L(LLMOutput(True, "ans", [])), S).ask("q")
    assert [s.url for s in a.sources] == ["https://x.io/a/"]


def test_parse_output_variants():
    assert parse_output('{"answerable": true, "answer": "hi", "sources": [1]}').source_numbers == [1]
    assert parse_output('```json\n{"answerable": false, "answer": ""}\n```').answerable is False
    assert parse_output('Sure! {"answerable": true, "answer": "x", "sources": ["2"]}').source_numbers == [2]
    with pytest.raises(LLMError):
        parse_output("not json at all")
    with pytest.raises(LLMError):
        parse_output('{"answer": "no flag"}')
