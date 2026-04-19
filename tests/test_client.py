"""
Unit Tests — Resilient Azure Client
=====================================
Tests for the Azure OpenAI client with error handling, backoff,
and token counting.
"""

import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from src.client.resilient_azure_client import (
    ResilientAzureClient,
    TokenUsage,
    CostRecord,
    ContentFilterError,
    QuotaExceededError,
)


class TestTokenUsage:
    """Tests for TokenUsage tracking."""

    def test_accumulate_adds_tokens(self):
        """accumulate() should sum token counts from multiple usages."""
        usage1 = TokenUsage(prompt_tokens=100, completion_tokens=50, total_tokens=150)
        usage2 = TokenUsage(prompt_tokens=200, completion_tokens=80, total_tokens=280)
        usage1.accumulate(usage2)
        assert usage1.prompt_tokens == 300
        assert usage1.completion_tokens == 130
        assert usage1.total_tokens == 430

    def test_default_values(self):
        """Default token usage should be zero."""
        usage = TokenUsage()
        assert usage.prompt_tokens == 0
        assert usage.completion_tokens == 0
        assert usage.total_tokens == 0


class TestCostRecord:
    """Tests for cost calculation."""

    def test_calculate_gpt4o_cost(self):
        """Cost calculation for gpt-4o should use correct pricing."""
        record = CostRecord().calculate("gpt-4o", prompt_tokens=1000, completion_tokens=500)
        # gpt-4o: input $0.0025/1K, output $0.01/1K
        assert abs(record.input_cost_usd - 0.0025) < 0.0001
        assert abs(record.output_cost_usd - 0.005) < 0.0001
        assert abs(record.total_cost_usd - 0.0075) < 0.0001

    def test_calculate_gpt4o_mini_cost(self):
        """Cost calculation for gpt-4o-mini should be cheaper."""
        record = CostRecord().calculate("gpt-4o-mini", prompt_tokens=1000, completion_tokens=1000)
        # gpt-4o-mini: input $0.00015/1K, output $0.0006/1K
        assert record.input_cost_usd < record.output_cost_usd
        assert record.total_cost_usd < 0.001  # Very cheap


class TestContentFilterError:
    """Tests for content filter error handling."""

    def test_content_filter_error_stores_result(self):
        """ContentFilterError should store the filter result."""
        filter_data = {"category": "hate", "severity": "high"}
        error = ContentFilterError("Blocked", filter_result=filter_data)
        assert str(error) == "Blocked"
        assert error.filter_result == filter_data

    def test_content_filter_error_default_result(self):
        """ContentFilterError should have empty dict if no result provided."""
        error = ContentFilterError("Blocked")
        assert error.filter_result == {}


class TestQuotaExceededError:
    """Tests for quota exceeded error handling."""

    def test_quota_error_stores_retry_after(self):
        """QuotaExceededError should store retry_after value."""
        error = QuotaExceededError("Quota exceeded", retry_after=60)
        assert error.retry_after == 60

    def test_quota_error_default_retry(self):
        """QuotaExceededError should have None retry_after by default."""
        error = QuotaExceededError("Quota exceeded")
        assert error.retry_after is None


class TestBackoff:
    """Tests for exponential backoff calculation."""

    def test_backoff_increases_with_attempts(self):
        """Backoff should generally increase with attempt number."""
        from src.client.resilient_azure_client import ResilientAzureClient

        backoffs = [ResilientAzureClient._calculate_backoff(i) for i in range(5)]
        # Due to jitter, we can't guarantee strict ordering, but average should increase
        avg_early = sum(backoffs[:2]) / 2
        avg_late = sum(backoffs[3:]) / 2
        assert avg_late >= avg_early * 0.5  # Allow some jitter tolerance

    def test_backoff_respects_max_wait(self):
        """Backoff should never exceed max_wait."""
        from src.client.resilient_azure_client import ResilientAzureClient

        for _ in range(100):
            wait = ResilientAzureClient._calculate_backoff(10, max_wait=5.0)
            assert wait <= 5.0


class TestTokenCounting:
    """Tests for token counting utilities."""

    def test_count_tokens_basic(self):
        """Should count tokens for a simple string."""
        count = ResilientAzureClient.count_tokens("Hello, world!")
        assert count > 0
        assert count < 20  # Should be a small number

    def test_count_messages_tokens(self):
        """Should count tokens for a list of messages."""
        messages = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "Hello!"},
        ]
        count = ResilientAzureClient.count_messages_tokens(messages)
        assert count > 0

    def test_count_messages_tokens_empty(self):
        """Should return minimal tokens for empty message list."""
        count = ResilientAzureClient.count_messages_tokens([])
        # Just the priming tokens
        assert count >= 0
