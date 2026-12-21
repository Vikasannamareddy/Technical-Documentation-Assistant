from fastapi import HTTPException
class APIError(HTTPException):
    error_code="INTERNAL_SERVER_ERROR"
    http_status=500
    public_message="Internal Server Error"
    def __init__(self):
        super().__init__(
            status_code=self.http_status,
            detail=self.public_message
        )
class InvalidRequestError(APIError):
    error_code="VALIDATION_ERROR"
    http_status=422
    public_message="Request validation failed"
class AnswerGenerationAPIError(APIError):
    error_code="ANSWER_GENERATION_FAILED"
    http_status=502
    public_message="Answer generation failed"
class ServiceUnavailableAPIError(APIError):
    error_code="SERVICE_UNAVAILABLE"
    http_status=503
    public_message="RAG service is not ready"
class RateLimitAPIError(APIError):
    error_code="RATE_LIMIT_EXCEEDED"
    http_status=429
    public_message="Too many requests"
class UpstreamTimeoutAPIError(APIError):
    error_code="UPSTREAM_TIMEOUT"
    http_status=504
    public_message="External service timed out"

class OperationalLimitAPIError(APIError):
    error_code="VALIDATION_ERROR"
    http_status=422
    def __init__(self,field:str,limit:int):
        messages={
            "query":f"Query exceeds the maximum allowed length of {limit} characters",
            "top_k":f"top_k exceeds the maximum allowed value of {limit}",
            "source":f"Source exceeds the maximum allowed length of {limit} characters"
        }
        self.public_message=messages.get(
            field,
            "Request exceeds operational limits"
        )
        super().__init__()