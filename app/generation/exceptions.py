class GenerationError(RuntimeError):
    pass
class LLMInitializationError(GenerationError):
    pass
class LLMRequestError(GenerationError):
    pass
class InvalidLLMResponseError(GenerationError):
    pass
class IncompleteGenerationError(GenerationError):
    pass
class CitationValidationError(GenerationError):
    pass
