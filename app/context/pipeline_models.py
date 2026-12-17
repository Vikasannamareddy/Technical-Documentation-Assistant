from dataclasses import dataclass
from app.context.context_models import PromptResult
@dataclass(frozen=True)
class ContextPipelineDiagnostics:
    requested_top_k:int
    retrieved_document_count:int
    selected_document_count:int
    filtered_document_count:int
    unique_source_count:int
    context_token_count:int
    estimated_input_tokens:int
    reserved_output_tokens:int
    token_safety_margin:int
    estimated_total_tokens:int
    retrieval_latency_ms:float
    prompt_building_latency_ms:float
    total_latency_ms:float
    @property
    def document_retention_rate(self)->float:
        if self.retrieved_document_count==0:
            return 0.0
        return (
            self.selected_document_count
            /self.retrieved_document_count
        )
@dataclass(frozen=True)
class ContextPipelineResult:
    query:str
    prompt_result:PromptResult
    diagnostics:ContextPipelineDiagnostics
    @property
    def has_context(self)->bool:
        return self.prompt_result.context_result.has_context
    def to_messages(self)->list[dict[str,str]]:
        return self.prompt_result.to_messages()
    def get_citation_map(self):
        return (
            self.prompt_result
            .context_result
            .get_citation_map()
        )
