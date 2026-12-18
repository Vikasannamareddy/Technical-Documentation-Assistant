from dataclasses import dataclass
from typing import Literal
from app.context.pipeline_models import ContextPipelineDiagnostics
@dataclass(frozen=True)
class TokenUsage:
    prompt_tokens:int|None
    completion_tokens:int|None
    total_tokens:int|None
    @property
    def is_available(self)->bool:
        return all(
            value is not None
            for value in (
                self.prompt_tokens,
                self.completion_tokens,
                self.total_tokens
            )
        )
    @staticmethod
    def _sum_optional(
        first:int|None,
        second:int|None
    )->int|None:
        if first is None or second is None:
            return None
        return first+second
    def combine(self,other:"TokenUsage")->"TokenUsage":
        return TokenUsage(
            prompt_tokens=self._sum_optional(
                self.prompt_tokens,
                other.prompt_tokens
            ),
            completion_tokens=self._sum_optional(
                self.completion_tokens,
                other.completion_tokens
            ),
            total_tokens=self._sum_optional(
                self.total_tokens,
                other.total_tokens
            )
        )
@dataclass(frozen=True)
class LLMResponse:
    content:str
    model:str
    finish_reason:str
    usage:TokenUsage
    latency_ms:float
    request_id:str|None=None
@dataclass(frozen=True)
class Citation:
    citation_id:str
    chunk_id:str
    source:str
    title:str
    framework:str
    topic:str
    content:str
@dataclass(frozen=True)
class CitationValidationResult:
    cited_ids:tuple[str,...]
    valid_ids:tuple[str,...]
    invalid_ids:tuple[str,...]
    citations:tuple[Citation,...]
    @property
    def has_citations(self)->bool:
        return bool(self.cited_ids)
    @property
    def is_valid(self)->bool:
        return not self.invalid_ids
@dataclass(frozen=True)
class GenerationAttempt:
    attempt_number:int
    model:str
    finish_reason:str
    estimated_input_tokens:int
    usage:TokenUsage
    llm_latency_ms:float
    citation_validation_latency_ms:float
    status:Literal[
        "answered",
        "insufficient_evidence",
        "citation_failed"
    ]
    failure_reason:str|None=None
    request_id:str|None=None
    @property
    def prompt_token_difference(self)->int|None:
        if self.usage.prompt_tokens is None:
            return None
        return self.usage.prompt_tokens-self.estimated_input_tokens
@dataclass(frozen=True)
class GenerationDiagnostics:
    model:str|None
    api_called:bool
    finish_reason:str|None
    estimated_input_tokens:int
    reserved_output_tokens:int
    usage:TokenUsage
    llm_latency_ms:float
    citation_validation_latency_ms:float
    total_latency_ms:float
    generation_attempts:int=0
    repair_attempts:int=0
    repair_succeeded:bool=False
    attempt_details:tuple[GenerationAttempt,...]=()
    @property
    def prompt_token_difference(self)->int|None:
        if not self.api_called or self.usage.prompt_tokens is None:
            return None
        return self.usage.prompt_tokens-self.estimated_input_tokens
@dataclass(frozen=True)
class AnswerResult:
    answer:str
    status:Literal["answered","insufficient_evidence"]
    citations:tuple[Citation,...]
    diagnostics:GenerationDiagnostics
    @property
    def is_answered(self)->bool:
        return self.status=="answered"
@dataclass(frozen=True)
class RAGResponse:
    query:str
    answer_result:AnswerResult
    context_diagnostics:ContextPipelineDiagnostics
    total_latency_ms:float
    @property
    def answer(self)->str:
        return self.answer_result.answer
    @property
    def citations(self)->tuple[Citation,...]:
        return self.answer_result.citations
    @property
    def status(self)->str:
        return self.answer_result.status
