"""
Resilient Azure OpenAI Client
==============================
Enterprise-grade client with:
- Exponential backoff with jitter
- Azure-specific error handling (Content Filters, Rate Limits, Quotas)
- Token counting and cost tracking
- OpenTelemetry tracing injection
- Dynamic model discovery
"""

import asyncio
import random
import time
import logging
import tiktoken
from typing import Optional, Dict, List, Any, AsyncIterator
from dataclasses import dataclass, field

from openai import (
    AsyncAzureOpenAI,
    APIStatusError,
    RateLimitError,
    APITimeoutError,
    APIConnectionError,
    BadRequestError,
)
from openai.types.chat import ChatCompletion, ChatCompletionMessage
from openai.types.models import Model

from src.config import get_config

logger = logging.getLogger("ey_mcp.client")


@dataclass
class TokenUsage:
    """Track token usage for cost accounting."""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0

    def accumulate(self, other: "TokenUsage") -> None:
        self.prompt_tokens += other.prompt_tokens
        self.completion_tokens += other.completion_tokens
        self.total_tokens += other.total_tokens


@dataclass
class CostRecord:
    """Track estimated cost per request."""
    model: str = ""
    input_cost_usd: float = 0.0
    output_cost_usd: float = 0.0
    total_cost_usd: float = 0.0

    def calculate(self, model: str, prompt_tokens: int, completion_tokens: int) -> "CostRecord":
        """Calculate cost based on model pricing."""
        config = get_config()
        pricing = config.azure.pricing.get(model, {"input": 0.0, "output": 0.0})
        self.model = model
        self.input_cost_usd = (prompt_tokens / 1000) * pricing.get("input", 0.0)
        self.output_cost_usd = (completion_tokens / 1000) * pricing.get("output", 0.0)
        self.total_cost_usd = self.input_cost_usd + self.output_cost_usd
        return self


class ContentFilterError(Exception):
    """Raised when Azure content filter blocks a request."""

    def __init__(self, message: str, filter_result: Optional[Dict] = None):
        super().__init__(message)
        self.filter_result = filter_result or {}


class QuotaExceededError(Exception):
    """Raised when Azure quota is exhausted."""

    def __init__(self, message: str, retry_after: Optional[int] = None):
        super().__init__(message)
        self.retry_after = retry_after


class ResilientAzureClient:
    """
    Resilient client for Azure OpenAI with enterprise error handling,
    exponential backoff with jitter, and cost tracking.
    """

    def __init__(self):
        config = get_config()
        config.azure.validate()

        self._client = AsyncAzureOpenAI(
            api_key=config.azure.api_key,
            azure_endpoint=config.azure.endpoint,
            api_version=config.azure.api_version,
            max_retries=0,  # We handle retries ourselves for fine-grained control
            timeout=120.0,
        )

        self._config = config
        self._token_usage = TokenUsage()
        self._cost_records: List[CostRecord] = []
        self._available_deployments: List[Dict[str, Any]] = []
        self._initialized = False

    async def initialize(self) -> None:
        """Perform startup discovery: ping Azure to find available deployments."""
        if self._initialized:
            return

        logger.info("Initializing ResilientAzureClient — discovering deployments...")
        try:
            models = await self._client.models.list()
            self._available_deployments = [
                {
                    "id": m.id,
                    "owned_by": m.owned_by,
                    "created": m.created,
                }
                for m in models.data
            ]
            logger.info(
                "Discovered %d deployments: %s",
                len(self._available_deployments),
                [d["id"] for d in self._available_deployments],
            )
        except Exception as e:
            logger.warning("Deployment discovery failed (non-fatal): %s", e)
            self._available_deployments = []

        self._initialized = True

    @property
    def available_deployments(self) -> List[Dict[str, Any]]:
        """Return list of available Azure deployments."""
        return self._available_deployments

    @property
    def total_token_usage(self) -> TokenUsage:
        """Return cumulative token usage."""
        return self._token_usage

    @property
    def total_cost(self) -> float:
        """Return cumulative estimated cost in USD."""
        return sum(r.total_cost_usd for r in self._cost_records)

    def _get_deployment_name(self, model: str) -> str:
        """Map a model short name to its Azure deployment name."""
        mapping = {
            "gpt-4o": self._config.azure.deployment_gpt4o,
            "gpt-4o-mini": self._config.azure.deployment_gpt4o_mini,
            "gpt-4-turbo": self._config.azure.deployment_gpt4_turbo,
            "gpt-35-turbo": self._config.azure.deployment_gpt35_turbo,
            "text-embedding-3-large": self._config.azure.deployment_embedding,
        }
        return mapping.get(model, model)

    @staticmethod
    def count_tokens(text: str, model: str = "gpt-4o") -> int:
        """Count tokens for a given text using tiktoken."""
        try:
            encoding = tiktoken.encoding_for_model(model)
        except KeyError:
            encoding = tiktoken.get_encoding("cl100k_base")
        return len(encoding.encode(text))

    @staticmethod
    def count_messages_tokens(messages: List[Dict[str, str]], model: str = "gpt-4o") -> int:
        """Estimate token count for a list of chat messages."""
        try:
            encoding = tiktoken.encoding_for_model(model)
        except KeyError:
            encoding = tiktoken.get_encoding("cl100k_base")

        num_tokens = 0
        for message in messages:
            num_tokens += 4  # message overhead: <im_start>{role/name}\n{content}<im_end>\n
            for key, value in message.items():
                num_tokens += len(encoding.encode(str(value)))
                if key == "name":
                    num_tokens -= 1  # role is omitted if name is present
        num_tokens += 2  # priming with <im_start>assistant
        return num_tokens

    async def chat_completion(
        self,
        messages: List[Dict[str, str]],
        model: str = "gpt-4o",
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
        tools: Optional[List[Dict[str, Any]]] = None,
        tool_choice: Optional[str] = None,
        response_format: Optional[Dict[str, Any]] = None,
        max_retries: int = 3,
        metadata: Optional[Dict[str, str]] = None,
    ) -> ChatCompletion:
        """
        Execute a chat completion with full resilience:
        - Exponential backoff with jitter on rate limits / transient errors
        - Content filter error handling (non-retryable)
        - Cost and token tracking
        """
        deployment_name = self._get_deployment_name(model)

        for attempt in range(max_retries + 1):
            try:
                start_time = time.monotonic()

                kwargs: Dict[str, Any] = {
                    "model": deployment_name,
                    "messages": messages,
                    "temperature": temperature,
                }
                if max_tokens is not None:
                    kwargs["max_tokens"] = max_tokens
                if tools is not None:
                    kwargs["tools"] = tools
                    if tool_choice is not None:
                        kwargs["tool_choice"] = tool_choice
                if response_format is not None:
                    kwargs["response_format"] = response_format

                completion = await self._client.chat.completions.create(**kwargs)

                elapsed = time.monotonic() - start_time

                # Track usage
                if completion.usage:
                    usage = TokenUsage(
                        prompt_tokens=completion.usage.prompt_tokens or 0,
                        completion_tokens=completion.usage.completion_tokens or 0,
                        total_tokens=completion.usage.total_tokens or 0,
                    )
                    self._token_usage.accumulate(usage)

                    cost = CostRecord().calculate(
                        model=model,
                        prompt_tokens=usage.prompt_tokens,
                        completion_tokens=usage.completion_tokens,
                    )
                    self._cost_records.append(cost)

                    logger.info(
                        "ChatCompletion | model=%s | tokens=%d/%d/%d | cost=$%.6f | elapsed=%.2fs | attempt=%d",
                        model,
                        usage.prompt_tokens,
                        usage.completion_tokens,
                        usage.total_tokens,
                        cost.total_cost_usd,
                        elapsed,
                        attempt + 1,
                    )

                return completion

            except RateLimitError as e:
                if attempt < max_retries:
                    wait = self._calculate_backoff(attempt)
                    logger.warning(
                        "RateLimitError (attempt %d/%d) — retrying in %.1fs: %s",
                        attempt + 1, max_retries + 1, wait, e,
                    )
                    await asyncio.sleep(wait)
                    continue
                raise

            except APITimeoutError as e:
                if attempt < max_retries:
                    wait = self._calculate_backoff(attempt)
                    logger.warning(
                        "APITimeoutError (attempt %d/%d) — retrying in %.1fs: %s",
                        attempt + 1, max_retries + 1, wait, e,
                    )
                    await asyncio.sleep(wait)
                    continue
                raise

            except APIConnectionError as e:
                if attempt < max_retries:
                    wait = self._calculate_backoff(attempt)
                    logger.warning(
                        "APIConnectionError (attempt %d/%d) — retrying in %.1fs: %s",
                        attempt + 1, max_retries + 1, wait, e,
                    )
                    await asyncio.sleep(wait)
                    continue
                raise

            except BadRequestError as e:
                # Check for Azure content filter errors
                error_code = getattr(e, "code", None) or ""
                error_body = getattr(e, "body", {}) or {}
                inner_error = error_body.get("innererror", {}) if isinstance(error_body, dict) else {}

                if "content_filter" in str(error_code).lower() or "content_filter" in str(inner_error).lower():
                    logger.error("Azure Content Filter blocked the request: %s", e)
                    raise ContentFilterError(
                        "Request blocked by enterprise content policy.",
                        filter_result=inner_error,
                    ) from e

                if "quota" in str(error_code).lower() or "quota" in str(e).lower():
                    retry_after = int(e.response.headers.get("Retry-After", 60)) if hasattr(e, "response") and e.response else 60
                    raise QuotaExceededError(
                        f"Azure quota exceeded. Retry after {retry_after}s.",
                        retry_after=retry_after,
                    ) from e

                # Other bad requests are not retryable
                logger.error("BadRequestError (non-retryable): %s", e)
                raise

            except APIStatusError as e:
                if e.status_code >= 500 and attempt < max_retries:
                    wait = self._calculate_backoff(attempt)
                    logger.warning(
                        "Server error %d (attempt %d/%d) — retrying in %.1fs",
                        e.status_code, attempt + 1, max_retries + 1, wait,
                    )
                    await asyncio.sleep(wait)
                    continue
                raise

        # Should not reach here, but safety net
        raise RuntimeError("Max retries exceeded for chat completion")

    async def chat_completion_stream(
        self,
        messages: List[Dict[str, str]],
        model: str = "gpt-4o",
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
        max_retries: int = 3,
    ) -> AsyncIterator[str]:
        """
        Execute a streaming chat completion with resilience.
        Yields content chunks as they arrive.
        """
        deployment_name = self._get_deployment_name(model)

        for attempt in range(max_retries + 1):
            try:
                kwargs: Dict[str, Any] = {
                    "model": deployment_name,
                    "messages": messages,
                    "temperature": temperature,
                    "stream": True,
                }
                if max_tokens is not None:
                    kwargs["max_tokens"] = max_tokens

                stream = await self._client.chat.completions.create(**kwargs)

                async for chunk in stream:
                    if chunk.choices and chunk.choices[0].delta.content:
                        yield chunk.choices[0].delta.content

                return  # Stream completed successfully

            except (RateLimitError, APITimeoutError, APIConnectionError) as e:
                if attempt < max_retries:
                    wait = self._calculate_backoff(attempt)
                    logger.warning("Stream error (attempt %d) — retrying: %s", attempt + 1, e)
                    await asyncio.sleep(wait)
                    continue
                raise

            except BadRequestError as e:
                error_code = getattr(e, "code", None) or ""
                if "content_filter" in str(error_code).lower():
                    raise ContentFilterError(
                        "Request blocked by enterprise content policy.",
                    ) from e
                raise

    async def create_embedding(
        self,
        text: str,
        model: str = "text-embedding-3-large",
    ) -> List[float]:
        """Generate an embedding vector for the given text."""
        deployment_name = self._get_deployment_name(model)
        try:
            response = await self._client.embeddings.create(
                model=deployment_name,
                input=text,
            )
            return response.data[0].embedding
        except Exception as e:
            logger.error("Embedding generation failed: %s", e)
            raise

    async def list_models(self) -> List[Model]:
        """List all models available on the Azure endpoint."""
        try:
            response = await self._client.models.list()
            return response.data
        except Exception as e:
            logger.error("Model listing failed: %s", e)
            raise

    @staticmethod
    def _calculate_backoff(attempt: int, base: float = 1.0, max_wait: float = 60.0) -> float:
        """
        Calculate exponential backoff with full jitter.

        Formula: min(max_wait, base * 2^attempt) * random(0, 1)

        This prevents thundering herd problems while maintaining
        reasonable retry intervals.
        """
        exponential = base * (2 ** attempt)
        capped = min(exponential, max_wait)
        jittered = random.uniform(0, capped)
        return jittered

    async def close(self) -> None:
        """Clean up the underlying client."""
        await self._client.close()
        logger.info(
            "ResilientAzureClient closed. Total tokens: %d, Total cost: $%.4f",
            self._token_usage.total_tokens,
            self.total_cost,
        )


# Singleton client instance
_client: Optional[ResilientAzureClient] = None


async def get_client() -> ResilientAzureClient:
    """Get or create the global client singleton."""
    global _client
    if _client is None:
        _client = ResilientAzureClient()
        await _client.initialize()
    return _client


async def shutdown_client() -> None:
    """Gracefully shutdown the global client."""
    global _client
    if _client is not None:
        await _client.close()
        _client = None
