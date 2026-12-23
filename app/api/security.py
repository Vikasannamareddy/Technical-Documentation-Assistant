import os
import hmac
import hashlib
import math
from collections import deque
from threading import Lock
from time import monotonic
from fastapi import Depends,HTTPException,Request
from fastapi.security import (
    HTTPBearer,
    HTTPAuthorizationCredentials
)
bearer_scheme=HTTPBearer(
    auto_error=False,
    scheme_name="RAGAccessKey"
)
class SlidingWindowRateLimiter:
    def __init__(
        self,
        max_requests:int,
        window_seconds:int=60,
        clock=monotonic
    ):
        if type(max_requests) is not int or not 0<=max_requests<=10000:
            raise ValueError("Invalid rate limit")
        if type(window_seconds) is not int or window_seconds<=0:
            raise ValueError("Invalid rate limit window")
        self.max_requests=max_requests
        self.window_seconds=window_seconds
        self._clock=clock
        self._timestamps=deque()
        self._lock=Lock()
    def acquire(self):
        if self.max_requests==0:
            return True,0
        with self._lock:
            now=self._clock()
            cutoff=now-self.window_seconds
            while (
                self._timestamps
                and self._timestamps[0]<=cutoff
            ):
                self._timestamps.popleft()
            if len(self._timestamps)>=self.max_requests:
                retry_after=math.ceil(
                    self._timestamps[0]
                    +self.window_seconds
                    -now
                )
                return False,max(1,retry_after)
            self._timestamps.append(now)
            return True,0
class QuerySecurity:
    def __init__(
        self,
        access_key:str|None=None,
        max_requests:int=0,
        window_seconds:int=60
    ):
        if access_key is not None:
            if (
                not isinstance(access_key,str)
                or len(access_key)<32
                or any(char.isspace() for char in access_key)
            ):
                raise ValueError(
                    "RAG access key must contain at least "
                    "32 characters without whitespace"
                )
        self._key_digest=(
            hashlib.sha256(
                access_key.encode("utf-8")
            ).digest()
            if access_key is not None
            else None
        )
        self.rate_limiter=SlidingWindowRateLimiter(
            max_requests=max_requests,
            window_seconds=window_seconds
        )
    @property
    def authentication_enabled(self):
        return self._key_digest is not None
    @classmethod
    def from_environment(cls):
        required=os.getenv(
            "RAG_API_AUTH_REQUIRED",
            "false"
        ).lower()
        if required not in ("true","false"):
            raise ValueError(
                "RAG_API_AUTH_REQUIRED must be true or false"
            )
        access_key=os.getenv("RAG_API_ACCESS_KEY")
        if required=="true" and not access_key:
            raise RuntimeError(
                "Authentication is required but the RAG access key is missing"
            )
        return cls(
            access_key=access_key,
            max_requests=int(
                os.getenv("RAG_API_RATE_LIMIT","0")
            ),
            window_seconds=int(
                os.getenv("RAG_API_RATE_WINDOW_SECONDS","60")
            )
        )
    def authenticate(self,access_key:str|None):
        if not self.authentication_enabled:
            return
        authenticated=False
        if isinstance(access_key,str):
            supplied_digest=hashlib.sha256(
                access_key.encode("utf-8")
            ).digest()
            authenticated=hmac.compare_digest(
                self._key_digest,
                supplied_digest
            )
        if not authenticated:
            raise HTTPException(
                status_code=401,
                detail="Invalid or missing API access key",
                headers={"WWW-Authenticate":"Bearer"}
            )
    def authorize(self,access_key:str|None):
        self.authenticate(access_key)
        allowed,retry_after=self.rate_limiter.acquire()
        if not allowed:
            raise HTTPException(
                status_code=429,
                detail="Rate limit exceeded",
                headers={"Retry-After":str(retry_after)}
            )
async def enforce_query_security(
    request:Request,
    credentials:HTTPAuthorizationCredentials|None=Depends(
        bearer_scheme
    )
):
    security=request.app.state.query_security
    access_key=(
        credentials.credentials
        if credentials is not None
        else None
    )
    security.authorize(access_key)