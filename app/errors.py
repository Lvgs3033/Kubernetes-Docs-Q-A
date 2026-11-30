"""Application errors, each mapped to an HTTP status + machine-readable code."""


class AppError(Exception):
    status_code = 500
    code = "internal_error"

    def __init__(self, message: str):
        super().__init__(message)
        self.message = message


class IndexNotReady(AppError):
    status_code = 503
    code = "index_not_ready"


class VectorStoreError(AppError):
    status_code = 503
    code = "vector_store_unavailable"


class EmbeddingError(AppError):
    status_code = 503
    code = "embedding_model_unavailable"


class LLMError(AppError):
    status_code = 502
    code = "llm_error"


class LLMNotConfigured(LLMError):
    status_code = 503
    code = "llm_not_configured"
