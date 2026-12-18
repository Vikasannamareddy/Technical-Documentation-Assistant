import logging
import math
from time import perf_counter
from groq import Groq,APIError
from app.core.config import get_settings
from app.generation.generation_models import (
    LLMResponse,
    TokenUsage
)
from app.generation.exceptions import (
    LLMInitializationError,
    LLMRequestError,
    InvalidLLMResponseError,
    IncompleteGenerationError
)
logger=logging.getLogger(__name__)
class GroqLLMClient:
    def __init__(
        self,
        client=None,
        model_name:str|None=None,
        temperature:float|None=None
    ):
        settings=get_settings()
        self.model_name=(
            settings.GROQ_CHAT_MODEL
            if model_name is None
            else model_name
        )
        self.temperature=(
            settings.GROQ_TEMPERATURE
            if temperature is None
            else temperature
        )
        self.timeout=settings.GROQ_TIMEOUT
        self.max_retries=settings.GROQ_MAX_RETRIES
        self._validate_configuration()
        if client is not None:
            self.client=client
        else:
            try:
                self.client=Groq(
                    api_key=settings.GROQ_API_KEY.get_secret_value(),
                    timeout=self.timeout,
                    max_retries=self.max_retries
                )
            except Exception as error:
                raise LLMInitializationError(
                    "Failed to initialize Groq client"
                ) from error
    def _validate_configuration(self):
        if (
            not isinstance(self.model_name,str)
            or not self.model_name.strip()
        ):
            raise ValueError(
                "model_name must be a non-empty string"
            )
        if (
            isinstance(self.temperature,bool)
            or not isinstance(self.temperature,(int,float))
            or not math.isfinite(self.temperature)
            or not 0<=self.temperature<=2
        ):
            raise ValueError(
                "temperature must be between 0 and 2"
            )
        if (
            isinstance(self.timeout,bool)
            or not isinstance(self.timeout,(int,float))
            or not math.isfinite(self.timeout)
            or self.timeout<=0
        ):
            raise ValueError(
                "timeout must be positive"
            )
        if (
            type(self.max_retries) is not int
            or self.max_retries<0
        ):
            raise ValueError(
                "max_retries must be a non-negative integer"
            )
    @staticmethod
    def _validate_messages(
        messages:list[dict[str,str]]
    ):
        if not isinstance(messages,list) or not messages:
            raise ValueError(
                "messages must be a non-empty list"
            )
        for message in messages:
            if (
                not isinstance(message,dict)
                or set(message)!={"role","content"}
            ):
                raise ValueError(
                    "Each message must contain role and content"
                )
            if message["role"] not in (
                "system","user","assistant"
            ):
                raise ValueError(
                    "Unsupported message role"
                )
            if (
                not isinstance(message["content"],str)
                or not message["content"].strip()
            ):
                raise ValueError(
                    "Message content must be non-empty"
                )
    @staticmethod
    def _extract_usage(response)->TokenUsage:
        usage=getattr(response,"usage",None)
        if usage is None:
            return TokenUsage(None,None,None)
        values=[
            getattr(usage,"prompt_tokens",None),
            getattr(usage,"completion_tokens",None),
            getattr(usage,"total_tokens",None)
        ]
        for value in values:
            if value is not None and (
                type(value) is not int or value<0
            ):
                raise InvalidLLMResponseError(
                    "Provider returned invalid token usage"
                )
        return TokenUsage(
            prompt_tokens=values[0],
            completion_tokens=values[1],
            total_tokens=values[2]
        )
    def generate(
        self,
        messages:list[dict[str,str]],
        max_completion_tokens:int
    )->LLMResponse:
        self._validate_messages(messages)
        if (
            type(max_completion_tokens) is not int
            or max_completion_tokens<=0
        ):
            raise ValueError(
                "max_completion_tokens must be positive"
            )
        start=perf_counter()
        try:
            response=self.client.chat.completions.create(
                model=self.model_name,
                messages=messages,
                temperature=self.temperature,
                max_completion_tokens=max_completion_tokens,
                stream=False
            )
        except APIError as error:
            logger.warning(
                "Groq request failed: error_type=%s",
                type(error).__name__
            )
            raise LLMRequestError(
                "Groq completion request failed"
            ) from error
        latency_ms=(perf_counter()-start)*1000
        choices=getattr(response,"choices",None)
        if not choices:
            raise InvalidLLMResponseError(
                "Provider returned no completion choices"
            )
        choice=choices[0]
        finish_reason=getattr(
            choice,"finish_reason",None
        )
        if finish_reason=="length":
            raise IncompleteGenerationError(
                "Completion token limit reached"
            )
        if finish_reason!="stop":
            raise InvalidLLMResponseError(
                "Unexpected completion finish reason"
            )
        message=getattr(choice,"message",None)
        content=getattr(message,"content",None)
        if (
            not isinstance(content,str)
            or not content.strip()
        ):
            raise InvalidLLMResponseError(
                "Provider returned empty answer content"
            )
        usage=self._extract_usage(response)
        model=getattr(
            response,"model",self.model_name
        ) or self.model_name
        logger.info(
            "Groq generation completed: model=%s "
            "prompt_tokens=%s completion_tokens=%s "
            "latency_ms=%.3f",
            model,
            usage.prompt_tokens,
            usage.completion_tokens,
            latency_ms
        )
        return LLMResponse(
            content=content.strip(),
            model=model,
            finish_reason=finish_reason,
            usage=usage,
            latency_ms=latency_ms,
            request_id=getattr(response,"id",None)
        )
    def close(self):
        self.client.close()
