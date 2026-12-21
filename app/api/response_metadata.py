from datetime import datetime,timezone
from pydantic import BaseModel,ConfigDict,Field,UUID4,AwareDatetime
class ResponseMetadata(BaseModel):
    model_config=ConfigDict(
        frozen=True,
        extra="forbid"
    )
    request_id:UUID4
    api_version:str=Field(
        min_length=1
    )
    generated_at:AwareDatetime
    @classmethod
    def create(
        cls,
        request_id:str,
        api_version:str
    )->"ResponseMetadata":
        return cls(
            request_id=request_id,
            api_version=api_version,
            generated_at=datetime.now(timezone.utc)
        )