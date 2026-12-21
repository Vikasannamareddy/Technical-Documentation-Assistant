from pydantic import BaseModel,ConfigDict
from app.api.response_metadata import ResponseMetadata
class ValidationIssue(BaseModel):
    model_config=ConfigDict(
        extra="forbid",
        frozen=True
    )
    loc:list[str|int]
    msg:str
    type:str
class ErrorResponse(BaseModel):
    model_config=ConfigDict(
        extra="forbid",
        frozen=True
    )
    error_code:str
    detail:str|list[ValidationIssue]
    metadata:ResponseMetadata