"""The question-answering pipeline: retrieve -> gate -> generate -> cite."""
from __future__ import annotations

import logging
from dataclasses import dataclass, field

from .config import Settings
from .retrieval import Hit, Retriever

log = logging.getLogger(__name__)

REFUSAL_MESSAGE = "I can't answer that: the provided Kubernetes documentation pages don't cover it."


@dataclass
class Source:
    title: str
    url: str
    section: str
    link: str


@dataclass
class Answer:
    answer: str
    refused: bool
    refusal_reason: str | None = None
    sources: list[Source] = field(default_factory=list)
    top_similarity: float = 0.0
    retrieved: list[Hit] = field(default_factory=list)  # for evaluation/debugging


def to_sources(hits: list[Hit]) -> list[Source]:
    seen, out = set(), []
    for h in hits:
        key = (h.url, h.section)
        if key not in seen:
            seen.add(key)
            out.append(Source(h.title, h.url, h.section, h.link))
    return out


class DocsQA:
    def __init__(self, retriever: Retriever, llm, settings: Settings):
        self.retriever, self.llm, self.s = retriever, llm, settings

    def retrieve_only(self, question: str):
        """Retrieval + the similarity gate, no LLM call (used by the evaluator)."""
        result = self.retriever.search(question, self.s.top_k)
        refused = (not result.hits) or result.top_similarity < self.s.min_similarity
        return result, refused

    def ask(self, question: str) -> Answer:
        result, gated = self.retrieve_only(question)
        if gated:
            log.info("refused (similarity %.3f < %.3f): %s", result.top_similarity, self.s.min_similarity, question)
            return Answer(REFUSAL_MESSAGE, True, "no_relevant_content", [], result.top_similarity, result.hits)

        out = self.llm.answer(question, result.hits)
        if not out.answerable:
            return Answer(REFUSAL_MESSAGE, True, "not_covered_by_docs", [], result.top_similarity, result.hits)

        cited = [result.hits[n - 1] for n in out.source_numbers if 1 <= n <= len(result.hits)]
        sources = to_sources(cited or result.hits[:1])  # always cite something for an answer
        return Answer(out.answer, False, None, sources, result.top_similarity, result.hits)
