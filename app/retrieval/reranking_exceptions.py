
class RerankingError(RuntimeError):
    """Base exception for reranking failures."""
class RerankerInitializationError(RerankingError):
    """Raised when the reranking model cannot be initialized."""
class RerankerInferenceError(RerankingError):
    """Raised when cross-encoder inference fails."""
class InvalidRerankingScoresError(RerankingError):
    """Raised when the model returns invalid relevance scores."""
