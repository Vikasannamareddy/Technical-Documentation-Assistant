from dataclasses import dataclass
from typing import Any
import httpx
class FrontendAPIError(Exception):
    pass
@dataclass(frozen=True)
class QueryResult:
    query:str
    answer:str
    status:str
    citations:list[dict[str,Any]]
    diagnostics:dict[str,Any]
    metadata:dict[str,Any]
    cache_status:str
class RAGAPIClient:
    def __init__(
    self,
    base_url:str="http://127.0.0.1:8000",
    timeout:float=120.0,
    transport:httpx.BaseTransport|None=None,
    access_key:str|None=None
    ):
        self.base_url=base_url.rstrip("/")
        self.timeout=timeout
        self.transport=transport
        self._access_key=access_key
    def ask(
        self,
        query:str,
        top_k:int|None=None
    )->QueryResult:
        if not isinstance(query,str) or not query.strip():
            raise ValueError("Query cannot be empty")
        payload={"query":query.strip()}
        if top_k is not None:
            if type(top_k) is not int or not 1<=top_k<=50:
                raise ValueError("top_k must be between 1 and 50")
            payload["top_k"]=top_k
        headers={}
        if self._access_key:
            headers["Authorization"]=f"Bearer {self._access_key}"
        try:
            with httpx.Client(
                base_url=self.base_url,
                timeout=self.timeout,
                transport=self.transport,
                headers=headers,
                follow_redirects=False
            ) as client:
                response=client.post(
                    "/api/v1/query",
                    json=payload
                )
        except httpx.TimeoutException as exc:
            raise FrontendAPIError(
                "The request timed out. Please try again."
            ) from exc
        except httpx.RequestError as exc:
            raise FrontendAPIError(
                "Cannot connect to the backend. Make sure FastAPI is running."
            ) from exc
        if response.status_code!=200:
            self._handle_error(response.status_code)
        try:
            data=response.json()
        except ValueError as exc:
            raise FrontendAPIError(
                "The backend returned an invalid response."
            ) from exc
        if (
            not isinstance(data,dict)
            or data.get("status") not in (
                "answered",
                "insufficient_evidence"
            )
            or not isinstance(data.get("answer"),str)
            or not isinstance(data.get("citations"),list)
            or not all(
                isinstance(citation,dict)
                for citation in data["citations"]
            )
        ):
            raise FrontendAPIError(
                "Unexpected response format from the backend."
            )
        diagnostics=data.get("diagnostics")
        metadata=data.get("metadata")
        return QueryResult(
            query=payload["query"],
            answer=data["answer"],
            status=data["status"],
            citations=data["citations"],
            diagnostics=diagnostics if isinstance(diagnostics,dict) else {},
            metadata=metadata if isinstance(metadata,dict) else {},
            cache_status=response.headers.get(
                "X-Cache",
                "UNKNOWN"
            )
        )
    @staticmethod
    def _handle_error(status_code:int):
        messages={
            400:"The request is invalid.",
            401:"Authentication is required.",
            403:"Access is denied.",
            422:"The question failed request validation.",
            429:"Too many requests. Please try again later.",
            500:"An internal server error occurred.",
            502:"Answer generation is temporarily unavailable.",
            503:"The RAG service is not ready.",
            504:"The backend request timed out."
        }
        raise FrontendAPIError(
            messages.get(
                status_code,
                f"Backend request failed with status {status_code}."
            )
        )