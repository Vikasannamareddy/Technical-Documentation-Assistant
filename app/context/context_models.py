
from dataclasses import dataclass
@dataclass(frozen=True)
class ContextDocument:
    citation_id:str
    chunk_id:str
    content:str
    source:str
    title:str
    framework:str
    topic:str
    retrieval_score:float
    retrieval_rank:int
    token_count:int
@dataclass(frozen=True)
class FilteredDocument:
    chunk_id:str
    retrieval_rank:int
    reason:str
    duplicate_of:str|None=None
@dataclass(frozen=True)
class ContextDiagnostics:
    input_document_count:int
    selected_document_count:int
    filtered_document_count:int
    invalid_document_count:int
    exact_duplicate_count:int
    near_duplicate_count:int
    short_document_count:int
    budget_excluded_count:int
    document_limit_excluded_count:int
    context_token_count:int
    max_context_tokens:int
    token_count_is_estimated:bool
    filtering_latency_ms:float
    context_building_latency_ms:float
    total_latency_ms:float
    @property
    def token_budget_remaining(self)->int:
        return max(
            0,
            self.max_context_tokens-self.context_token_count
        )
    @property
    def token_budget_utilization(self)->float:
        if self.max_context_tokens<=0:
            return 0.0
        return self.context_token_count/self.max_context_tokens
@dataclass(frozen=True)
class ContextResult:
    query:str
    context_text:str
    documents:tuple[ContextDocument,...]
    filtered_documents:tuple[FilteredDocument,...]
    diagnostics:ContextDiagnostics
    @property
    def has_context(self)->bool:
        return bool(
            self.documents and self.context_text.strip()
        )
    @property
    def source_count(self)->int:
        return len({
            document.source
            for document in self.documents
            if document.source
        })
    def get_citation_map(self)->dict[str,ContextDocument]:
        return {
            document.citation_id:document
            for document in self.documents
        }
@dataclass(frozen=True)
class PromptResult:
    system_prompt:str
    user_prompt:str
    context_result:ContextResult
    estimated_input_tokens:int
    reserved_output_tokens:int
    token_safety_margin:int
    @property
    def estimated_total_tokens(self)->int:
        return (
            self.estimated_input_tokens
            +self.reserved_output_tokens
            +self.token_safety_margin
        )
    def to_messages(self)->list[dict[str,str]]:
        return [
            {
                "role":"system",
                "content":self.system_prompt
            },
            {
                "role":"user",
                "content":self.user_prompt
            }
        ]
