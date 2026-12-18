import logging
from time import perf_counter
from app.context.context_pipeline import ContextPipeline
from app.generation.answer_generator import AnswerGenerator
from app.generation.generation_models import RAGResponse
logger=logging.getLogger(__name__)
class RAGService:
    def __init__(
        self,
        context_pipeline:ContextPipeline,
        answer_generator:AnswerGenerator|None=None
    ):
        if not callable(
            getattr(context_pipeline,"run",None)
        ):
            raise TypeError(
                "context_pipeline must provide a run method"
            )
        self.context_pipeline=context_pipeline
        self.answer_generator=(
            AnswerGenerator()
            if answer_generator is None
            else answer_generator
        )
    def ask(
        self,
        query:str,
        top_k:int|None=None,
        source:str|None=None,
        max_context_tokens:int|None=None,
        reserved_output_tokens:int|None=None,
        safety_margin_tokens:int|None=None
    )->RAGResponse:
        start=perf_counter()
        context_result=self.context_pipeline.run(
            query=query,
            top_k=top_k,
            source=source,
            max_context_tokens=max_context_tokens,
            reserved_output_tokens=reserved_output_tokens,
            safety_margin_tokens=safety_margin_tokens
        )
        answer_result=self.answer_generator.generate(
            context_result.prompt_result
        )
        total_latency_ms=(
            perf_counter()-start
        )*1000
        result=RAGResponse(
            query=context_result.query,
            answer_result=answer_result,
            context_diagnostics=context_result.diagnostics,
            total_latency_ms=total_latency_ms
        )
        logger.info(
            "RAG request completed: "
            "status=%s retrieved=%d selected=%d "
            "citations=%d total_latency_ms=%.3f",
            result.status,
            result.context_diagnostics.retrieved_document_count,
            result.context_diagnostics.selected_document_count,
            len(result.citations),
            result.total_latency_ms
        )
        return result
