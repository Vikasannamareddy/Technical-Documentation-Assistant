import logging
from time import perf_counter
from typing import Protocol
from app.core.config import get_settings
from app.context.context_models import PromptResult
from app.context.token_counter import TokenCounter
from app.generation.groq_client import GroqLLMClient
from app.generation.citation_validator import CitationValidator
from app.generation.generation_models import (
    LLMResponse,
    TokenUsage,
    GenerationAttempt,
    GenerationDiagnostics,
    AnswerResult
)
from app.generation.exceptions import (
    CitationValidationError
)
logger=logging.getLogger(__name__)
class LLMClientLike(Protocol):
    def generate(
        self,
        messages:list[dict[str,str]],
        max_completion_tokens:int
    )->LLMResponse:
        ...
class AnswerGenerator:
    ABSTENTION_MARKER="INSUFFICIENT_EVIDENCE"
    ABSTENTION_MESSAGE=(
        "I cannot answer this question from the "
        "available documentation."
    )
    REPAIR_INSTRUCTIONS=(
        "\n\nMANDATORY CITATION REQUIREMENTS:\n"
        "Generate a fresh answer using only the supplied documentation.\n"
        "Every factual explanation must include supporting citations.\n"
        "Use only citation IDs available in the supplied context.\n"
        "Use individual citation markers such as [S1] and [S2].\n"
        "Do not invent or guess citation IDs.\n"
        "If the evidence cannot support an answer, respond with "
        "exactly INSUFFICIENT_EVIDENCE and nothing else."
    )
    def __init__(
        self,
        llm_client:LLMClientLike|None=None,
        citation_validator:CitationValidator|None=None,
        require_citations:bool|None=None,
        max_repair_attempts:int|None=None,
        token_counter:TokenCounter|None=None
    ):
        settings=get_settings()
        self.require_citations=(
            settings.GENERATION_REQUIRE_CITATIONS
            if require_citations is None
            else require_citations
        )
        self.max_repair_attempts=(
            settings.GENERATION_MAX_REPAIR_ATTEMPTS
            if max_repair_attempts is None
            else max_repair_attempts
        )
        if type(self.require_citations) is not bool:
            raise ValueError(
                "require_citations must be a boolean"
            )
        if (
            type(self.max_repair_attempts) is not int
            or not 0<=self.max_repair_attempts<=1
        ):
            raise ValueError(
                "max_repair_attempts must be 0 or 1"
            )
        self.llm_client=(
            GroqLLMClient()
            if llm_client is None
            else llm_client
        )
        self.citation_validator=(
            CitationValidator()
            if citation_validator is None
            else citation_validator
        )
        self.token_counter=token_counter
    def _build_repair_messages(
        self,
        prompt_result:PromptResult
    )->tuple[list[dict[str,str]],int]:
        messages=prompt_result.to_messages()
        messages[0]["content"]+=self.REPAIR_INSTRUCTIONS
        if self.token_counter is None:
            self.token_counter=TokenCounter()
        self.token_counter.validate_request_budget(
            messages=messages,
            reserved_output_tokens=prompt_result.reserved_output_tokens,
            safety_margin_tokens=prompt_result.token_safety_margin
        )
        estimated_input_tokens=self.token_counter.count_messages(
            messages
        )
        return messages,estimated_input_tokens
    def _empty_context_result(
        self,
        prompt_result:PromptResult,
        start:float
    )->AnswerResult:
        return AnswerResult(
            answer=self.ABSTENTION_MESSAGE,
            status="insufficient_evidence",
            citations=(),
            diagnostics=GenerationDiagnostics(
                model=None,
                api_called=False,
                finish_reason=None,
                estimated_input_tokens=prompt_result.estimated_input_tokens,
                reserved_output_tokens=prompt_result.reserved_output_tokens,
                usage=TokenUsage(0,0,0),
                llm_latency_ms=0.0,
                citation_validation_latency_ms=0.0,
                total_latency_ms=(perf_counter()-start)*1000,
                generation_attempts=0,
                repair_attempts=0,
                repair_succeeded=False,
                attempt_details=()
            )
        )
    def generate(
        self,
        prompt_result:PromptResult
    )->AnswerResult:
        start=perf_counter()
        if not isinstance(prompt_result,PromptResult):
            raise TypeError(
                "prompt_result must be a PromptResult"
            )
        if not prompt_result.context_result.has_context:
            return self._empty_context_result(
                prompt_result,
                start
            )
        messages=prompt_result.to_messages()
        estimated_input_tokens=prompt_result.estimated_input_tokens
        citation_map=prompt_result.context_result.get_citation_map()
        total_usage=TokenUsage(0,0,0)
        total_estimated_input_tokens=0
        total_llm_latency_ms=0.0
        total_validation_latency_ms=0.0
        attempts=[]
        max_attempts=1+self.max_repair_attempts
        for attempt_number in range(1,max_attempts+1):
            response=self.llm_client.generate(
                messages=messages,
                max_completion_tokens=prompt_result.reserved_output_tokens
            )
            total_usage=total_usage.combine(
                response.usage
            )
            total_estimated_input_tokens+=estimated_input_tokens
            total_llm_latency_ms+=response.latency_ms
            validation_start=perf_counter()
            failure_reason=None
            citations=()
            if response.content.strip()==self.ABSTENTION_MARKER:
                answer=self.ABSTENTION_MESSAGE
                status="insufficient_evidence"
            else:
                validation=self.citation_validator.validate(
                    answer=response.content,
                    citation_map=citation_map
                )
                if not validation.is_valid:
                    failure_reason=(
                        "Unknown citation IDs: "
                        +", ".join(validation.invalid_ids)
                    )
                elif (
                    self.require_citations
                    and not validation.has_citations
                ):
                    failure_reason=(
                        "Generated answer contains no citations"
                    )
                if failure_reason is None:
                    answer=response.content
                    status="answered"
                    citations=validation.citations
                else:
                    status="citation_failed"
            validation_latency_ms=(
                perf_counter()-validation_start
            )*1000
            total_validation_latency_ms+=validation_latency_ms
            attempts.append(
                GenerationAttempt(
                    attempt_number=attempt_number,
                    model=response.model,
                    finish_reason=response.finish_reason,
                    estimated_input_tokens=estimated_input_tokens,
                    usage=response.usage,
                    llm_latency_ms=response.latency_ms,
                    citation_validation_latency_ms=validation_latency_ms,
                    status=status,
                    failure_reason=failure_reason,
                    request_id=response.request_id
                )
            )
            if failure_reason is not None:
                logger.warning(
                    "Citation validation failed: "
                    "attempt=%d max_attempts=%d",
                    attempt_number,
                    max_attempts
                )
                if attempt_number>=max_attempts:
                    raise CitationValidationError(
                        f"{failure_reason}; "
                        f"generation attempts={attempt_number}"
                    )
                messages,estimated_input_tokens=(
                    self._build_repair_messages(
                        prompt_result
                    )
                )
                continue
            diagnostics=GenerationDiagnostics(
                model=response.model,
                api_called=True,
                finish_reason=response.finish_reason,
                estimated_input_tokens=total_estimated_input_tokens,
                reserved_output_tokens=prompt_result.reserved_output_tokens,
                usage=total_usage,
                llm_latency_ms=total_llm_latency_ms,
                citation_validation_latency_ms=total_validation_latency_ms,
                total_latency_ms=(perf_counter()-start)*1000,
                generation_attempts=len(attempts),
                repair_attempts=len(attempts)-1,
                repair_succeeded=len(attempts)>1,
                attempt_details=tuple(attempts)
            )
            logger.info(
                "Answer generation completed: "
                "status=%s attempts=%d repairs=%d "
                "citations=%d total_tokens=%s "
                "latency_ms=%.3f",
                status,
                diagnostics.generation_attempts,
                diagnostics.repair_attempts,
                len(citations),
                total_usage.total_tokens,
                diagnostics.total_latency_ms
            )
            return AnswerResult(
                answer=answer,
                status=status,
                citations=citations,
                diagnostics=diagnostics
            )
        raise CitationValidationError(
            "Generation attempts exhausted"
        )
