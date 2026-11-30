"""Local embeddings via fastembed (ONNX, no PyTorch, no API key)."""
from __future__ import annotations

import logging
import threading

from .errors import EmbeddingError

log = logging.getLogger(__name__)

# bge models are trained with this instruction on the *query* side only.
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class Embedder:
    def __init__(self, model_name: str):
        self.model_name = model_name
        self._model = None
        self._lock = threading.Lock()

    def _load(self):
        if self._model is None:
            with self._lock:
                if self._model is None:
                    try:
                        from fastembed import TextEmbedding

                        log.info("loading embedding model %s (first run downloads it)", self.model_name)
                        self._model = TextEmbedding(model_name=self.model_name)
                    except Exception as e:  # noqa: BLE001
                        raise EmbeddingError(f"could not load embedding model {self.model_name!r}: {e}") from e
        return self._model

    def embed_passages(self, texts: list[str]) -> list[list[float]]:
        try:
            return [v.tolist() for v in self._load().embed(texts)]
        except EmbeddingError:
            raise
        except Exception as e:  # noqa: BLE001
            raise EmbeddingError(f"embedding failed: {e}") from e

    def embed_query(self, text: str) -> list[float]:
        return self.embed_passages([QUERY_PREFIX + text])[0]
