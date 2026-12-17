from dataclasses import dataclass
from typing import Protocol
import tiktoken
from app.core.config import get_settings
class TokenEncoder(Protocol):
    def encode_ordinary(self,text:str)->list[int]:
        ...
class TokenCounterError(RuntimeError):
    pass
class TokenizerInitializationError(TokenCounterError):
    pass
class TokenCountingError(TokenCounterError):
    pass
class TokenBudgetExceededError(TokenCounterError):
    pass
@dataclass(frozen=True)
class TokenBudget:
    context_window:int
    fixed_input_tokens:int
    reserved_output_tokens:int
    safety_margin_tokens:int
    max_context_tokens:int
    available_context_tokens:int
    effective_context_tokens:int
    @property
    def reserved_tokens(self)->int:
        return (
            self.fixed_input_tokens
            +self.reserved_output_tokens
            +self.safety_margin_tokens
        )
    @property
    def has_context_budget(self)->bool:
        return self.effective_context_tokens>0
    @property
    def is_overcommitted(self)->bool:
        return self.reserved_tokens>self.context_window
    @property
    def unused_window_tokens(self)->int:
        return max(
            0,
            self.context_window
            -self.reserved_tokens
            -self.effective_context_tokens
        )
class TokenCounter:
    ALLOWED_ROLES={
        "system",
        "developer",
        "user",
        "assistant"
    }
    def __init__(
        self,
        encoder:TokenEncoder|None=None,
        encoding_name:str|None=None,
        context_window:int|None=None,
        max_context_tokens:int|None=None,
        reserved_output_tokens:int|None=None,
        safety_margin_tokens:int|None=None,
        message_overhead_tokens:int|None=None,
        reply_overhead_tokens:int|None=None
    ):
        settings=get_settings()
        self.encoding_name=(
            settings.LLM_TOKEN_ENCODING
            if encoding_name is None
            else encoding_name
        )
        self.context_window=(
            settings.LLM_CONTEXT_WINDOW
            if context_window is None
            else context_window
        )
        self.max_context_tokens=(
            settings.CONTEXT_MAX_TOKENS
            if max_context_tokens is None
            else max_context_tokens
        )
        self.reserved_output_tokens=(
            settings.LLM_MAX_OUTPUT_TOKENS
            if reserved_output_tokens is None
            else reserved_output_tokens
        )
        self.safety_margin_tokens=(
            settings.LLM_TOKEN_SAFETY_MARGIN
            if safety_margin_tokens is None
            else safety_margin_tokens
        )
        self.message_overhead_tokens=(
            settings.LLM_MESSAGE_OVERHEAD_TOKENS
            if message_overhead_tokens is None
            else message_overhead_tokens
        )
        self.reply_overhead_tokens=(
            settings.LLM_REPLY_OVERHEAD_TOKENS
            if reply_overhead_tokens is None
            else reply_overhead_tokens
        )
        self._validate_configuration()
        if encoder is not None:
            if not callable(
                getattr(encoder,"encode_ordinary",None)
            ):
                raise ValueError(
                    "encoder must provide encode_ordinary"
                )
            self.encoder=encoder
        else:
            try:
                self.encoder=tiktoken.get_encoding(
                    self.encoding_name
                )
            except Exception as error:
                raise TokenizerInitializationError(
                    f"Failed to initialize tokenizer: "
                    f"{self.encoding_name}"
                ) from error
    @staticmethod
    def _validate_integer(
        value,
        name:str,
        minimum:int=0
    ):
        if type(value) is not int or value<minimum:
            raise ValueError(
                f"{name} must be an integer >= {minimum}"
            )
    def _validate_configuration(self):
        if (
            not isinstance(self.encoding_name,str)
            or not self.encoding_name.strip()
        ):
            raise ValueError(
                "encoding_name must be a non-empty string"
            )
        self._validate_integer(
            self.context_window,
            "context_window",
            1
        )
        self._validate_integer(
            self.max_context_tokens,
            "max_context_tokens"
        )
        self._validate_integer(
            self.reserved_output_tokens,
            "reserved_output_tokens",
            1
        )
        self._validate_integer(
            self.safety_margin_tokens,
            "safety_margin_tokens"
        )
        self._validate_integer(
            self.message_overhead_tokens,
            "message_overhead_tokens"
        )
        self._validate_integer(
            self.reply_overhead_tokens,
            "reply_overhead_tokens"
        )
        if (
            self.reserved_output_tokens
            +self.safety_margin_tokens
            >=self.context_window
        ):
            raise ValueError(
                "Output reservation and safety margin "
                "must leave room for input tokens"
            )
    @property
    def message_count_is_estimated(self)->bool:
        return True
    def count_tokens(self,text:str)->int:
        if not isinstance(text,str):
            raise TypeError(
                "text must be a string"
            )
        if text=="":
            return 0
        try:
            token_ids=self.encoder.encode_ordinary(text)
            if not isinstance(token_ids,list):
                raise TypeError(
                    "Encoder must return a list of token IDs"
                )
            if any(
                type(token_id) is not int or token_id<0
                for token_id in token_ids
            ):
                raise ValueError(
                    "Encoder returned invalid token IDs"
                )
            return len(token_ids)
        except Exception as error:
            raise TokenCountingError(
                "Failed to count text tokens"
            ) from error
    def count_texts(
        self,
        texts:list[str]
    )->list[int]:
        if not isinstance(texts,list):
            raise TypeError(
                "texts must be a list"
            )
        return [
            self.count_tokens(text)
            for text in texts
        ]
    def count_messages(
        self,
        messages:list[dict[str,str]]
    )->int:
        if not isinstance(messages,list):
            raise TypeError(
                "messages must be a list"
            )
        if not messages:
            return 0
        total=self.reply_overhead_tokens
        for message in messages:
            if not isinstance(message,dict):
                raise TypeError(
                    "Each message must be a dictionary"
                )
            if set(message)!={"role","content"}:
                raise ValueError(
                    "Messages must contain only role and content"
                )
            role=message["role"]
            content=message["content"]
            if (
                not isinstance(role,str)
                or role not in self.ALLOWED_ROLES
            ):
                raise ValueError(
                    "Unsupported message role"
                )
            if not isinstance(content,str):
                raise TypeError(
                    "Message content must be a string"
                )
            total+=self.message_overhead_tokens
            total+=self.count_tokens(role)
            total+=self.count_tokens(content)
        return total
    def calculate_budget(
        self,
        fixed_input_tokens:int,
        max_context_tokens:int|None=None,
        reserved_output_tokens:int|None=None,
        safety_margin_tokens:int|None=None
    )->TokenBudget:
        self._validate_integer(
            fixed_input_tokens,
            "fixed_input_tokens"
        )
        context_limit=(
            self.max_context_tokens
            if max_context_tokens is None
            else max_context_tokens
        )
        output_reservation=(
            self.reserved_output_tokens
            if reserved_output_tokens is None
            else reserved_output_tokens
        )
        safety_margin=(
            self.safety_margin_tokens
            if safety_margin_tokens is None
            else safety_margin_tokens
        )
        self._validate_integer(
            context_limit,
            "max_context_tokens"
        )
        self._validate_integer(
            output_reservation,
            "reserved_output_tokens",
            1
        )
        self._validate_integer(
            safety_margin,
            "safety_margin_tokens"
        )
        available=max(
            0,
            self.context_window
            -fixed_input_tokens
            -output_reservation
            -safety_margin
        )
        effective=min(
            available,
            context_limit
        )
        return TokenBudget(
            context_window=self.context_window,
            fixed_input_tokens=fixed_input_tokens,
            reserved_output_tokens=output_reservation,
            safety_margin_tokens=safety_margin,
            max_context_tokens=context_limit,
            available_context_tokens=available,
            effective_context_tokens=effective
        )
    def fits_budget(
        self,
        text:str,
        available_tokens:int
    )->bool:
        self._validate_integer(
            available_tokens,
            "available_tokens"
        )
        return (
            self.count_tokens(text)
            <=available_tokens
        )
    def validate_request_budget(
        self,
        messages:list[dict[str,str]],
        reserved_output_tokens:int|None=None,
        safety_margin_tokens:int|None=None
    )->int:
        if not messages:
            raise ValueError(
                "At least one message is required"
            )
        input_tokens=self.count_messages(messages)
        budget=self.calculate_budget(
            fixed_input_tokens=input_tokens,
            reserved_output_tokens=reserved_output_tokens,
            safety_margin_tokens=safety_margin_tokens
        )
        total=budget.reserved_tokens
        if budget.is_overcommitted:
            raise TokenBudgetExceededError(
                f"Estimated request requires {total} tokens, "
                f"but configured context window is "
                f"{self.context_window}"
            )
        return total
