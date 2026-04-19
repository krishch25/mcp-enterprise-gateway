"""
Unit Tests — Middleware Components
====================================
Tests for semantic cache, complexity router, context guardian, and PII scrubber.
"""

import pytest
from unittest.mock import AsyncMock, MagicMock, patch


class TestPIIScrubber:
    """Tests for the PII scrubber middleware."""

    def test_scrub_email(self):
        """Should detect and redact email addresses."""
        from src.middleware.pii_scrubber import PIIScrubber

        scrubber = PIIScrubber()
        scrubber._config = MagicMock(enabled=True)

        text = "Contact john.doe@ey.com for details"
        scrubbed, placeholder_map = scrubber._scrub_with_regex(text)
        assert "john.doe@ey.com" not in scrubbed
        assert len(placeholder_map) > 0

    def test_scrub_phone(self):
        """Should detect and redact phone numbers."""
        from src.middleware.pii_scrubber import PIIScrubber

        scrubber = PIIScrubber()
        scrubber._config = MagicMock(enabled=True)

        text = "Call me at 555-123-4567"
        scrubbed, placeholder_map = scrubber._scrub_with_regex(text)
        assert "555-123-4567" not in scrubbed
        assert len(placeholder_map) > 0

    def test_scrub_ssn(self):
        """Should detect and redact SSNs."""
        from src.middleware.pii_scrubber import PIIScrubber

        scrubber = PIIScrubber()
        scrubber._config = MagicMock(enabled=True)

        text = "SSN: 123-45-6789"
        scrubbed, placeholder_map = scrubber._scrub_with_regex(text)
        assert "123-45-6789" not in scrubbed

    def test_scrub_no_pii(self):
        """Should return text unchanged if no PII is present."""
        from src.middleware.pii_scrubber import PIIScrubber

        scrubber = PIIScrubber()
        scrubber._config = MagicMock(enabled=True)

        text = "The quarterly report shows revenue growth."
        scrubbed, placeholder_map = scrubber._scrub_with_regex(text)
        assert scrubbed == text
        assert len(placeholder_map) == 0

    def test_restore_pii(self):
        """Should restore original PII values from placeholders."""
        from src.middleware.pii_scrubber import PIIScrubber

        scrubber = PIIScrubber()
        text = "Email: test@ey.com here"
        scrubbed, placeholder_map = scrubber._scrub_with_regex(text)

        # Restore
        restored = scrubber.restore(scrubbed, placeholder_map)
        assert "test@ey.com" in restored

    def test_scrub_disabled(self):
        """Should pass through text when disabled."""
        from src.middleware.pii_scrubber import PIIScrubber

        scrubber = PIIScrubber()
        scrubber._config = MagicMock(enabled=False)

        text = "Contact john@ey.com"
        result, placeholder_map = scrubber.scrub(text)
        assert result == text
        assert placeholder_map == {}

    def test_scrub_messages(self):
        """Should scrub PII from a list of chat messages."""
        from src.middleware.pii_scrubber import PIIScrubber

        scrubber = PIIScrubber()
        scrubber._config = MagicMock(enabled=True)

        messages = [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "My email is user@ey.com"},
        ]
        scrubbed, placeholder_map = scrubber.scrub_messages(messages)

        # System messages should not be scrubbed
        assert scrubbed[0]["content"] == "You are helpful."
        # User messages should be scrubbed
        assert "user@ey.com" not in scrubbed[1]["content"]


class TestComplexityRouter:
    """Tests for the predictive complexity router."""

    def test_map_to_model_low_complexity(self):
        """Low complexity should route to gpt-4o-mini."""
        from src.middleware.complexity_router import ComplexityRouter, IntentType
        from src.config import ComplexityRouterConfig

        router = ComplexityRouter()
        router._config = ComplexityRouterConfig()

        model = router._map_to_model(2, IntentType.GENERAL)
        assert model == "gpt-4o-mini"

    def test_map_to_model_medium_complexity(self):
        """Medium complexity should route to gpt-4o."""
        from src.middleware.complexity_router import ComplexityRouter, IntentType
        from src.config import ComplexityRouterConfig

        router = ComplexityRouter()
        router._config = ComplexityRouterConfig()

        model = router._map_to_model(5, IntentType.GENERAL)
        assert model == "gpt-4o"

    def test_map_to_model_high_complexity_code(self):
        """High complexity + code intent should route to gpt-4-turbo."""
        from src.middleware.complexity_router import ComplexityRouter, IntentType
        from src.config import ComplexityRouterConfig

        router = ComplexityRouter()
        router._config = ComplexityRouterConfig()

        model = router._map_to_model(9, IntentType.CODE)
        assert model == "gpt-4-turbo"

    def test_map_to_model_high_complexity_compliance(self):
        """High complexity + compliance intent should route to gpt-4-turbo."""
        from src.middleware.complexity_router import ComplexityRouter, IntentType
        from src.config import ComplexityRouterConfig

        router = ComplexityRouter()
        router._config = ComplexityRouterConfig()

        model = router._map_to_model(9, IntentType.COMPLIANCE)
        assert model == "gpt-4-turbo"

    def test_map_to_model_high_complexity_general(self):
        """High complexity + general intent should route to gpt-4o."""
        from src.middleware.complexity_router import ComplexityRouter, IntentType
        from src.config import ComplexityRouterConfig

        router = ComplexityRouter()
        router._config = ComplexityRouterConfig()

        model = router._map_to_model(9, IntentType.GENERAL)
        assert model == "gpt-4o"

    def test_map_to_temperature(self):
        """Temperature mapping should match intent type."""
        from src.middleware.complexity_router import ComplexityRouter, IntentType

        assert ComplexityRouter._map_to_temperature(IntentType.CODE) == 0.2
        assert ComplexityRouter._map_to_temperature(IntentType.CREATIVE) == 0.9
        assert ComplexityRouter._map_to_temperature(IntentType.COMPLIANCE) == 0.1

    @pytest.mark.asyncio
    async def test_route_returns_default_when_disabled(self):
        """Router should return default when disabled."""
        from src.middleware.complexity_router import ComplexityRouter
        from src.config import ComplexityRouterConfig

        router = ComplexityRouter()
        router._config = ComplexityRouterConfig(enabled=False)

        result = await router.route("What is 2+2?")
        assert result.recommended_model == "gpt-4o"  # Default fallback


class TestContextGuardian:
    """Tests for the context window guardian."""

    def test_check_context_health_within_limits(self):
        """Should report healthy when within limits."""
        from src.middleware.context_guardian import ContextGuardian
        from src.config import ContextGuardianConfig

        guardian = ContextGuardian()
        guardian._config = ContextGuardianConfig(warning_threshold=0.80)

        # Small message list — should be well within limits
        messages = [
            {"role": "user", "content": "Hello"},
        ]
        health = guardian.check_context_health(messages, "gpt-4o")
        assert health["needs_compression"] is False
        assert health["usage_ratio"] < 0.80

    def test_check_context_health_urgent_compression(self):
        """Should report critical when usage is very high."""
        from src.middleware.context_guardian import ContextGuardian
        from src.config import ContextGuardianConfig

        guardian = ContextGuardian()
        guardian._config = ContextGuardianConfig(warning_threshold=0.80)

        # Create messages that exceed 95% of gpt-35-turbo's 16K context
        huge_content = "word " * 100_000  # Very large text
        messages = [{"role": "user", "content": huge_content}]
        health = guardian.check_context_health(messages, "gpt-35-turbo")
        assert health["needs_compression"] is True
        assert health["compression_urgency"] in ("recommended", "critical")


class TestSemanticCache:
    """Tests for the semantic caching layer."""

    def test_cosine_similarity_identical(self):
        """Identical vectors should have similarity of 1.0."""
        from src.middleware.semantic_cache import SemanticCache

        vec = [1.0, 0.0, 0.0, 0.0]
        score = SemanticCache._cosine_similarity(vec, vec)
        assert abs(score - 1.0) < 0.001

    def test_cosine_similarity_orthogonal(self):
        """Orthogonal vectors should have similarity of 0.0."""
        from src.middleware.semantic_cache import SemanticCache

        a = [1.0, 0.0]
        b = [0.0, 1.0]
        score = SemanticCache._cosine_similarity(a, b)
        assert abs(score) < 0.001

    def test_cosine_similarity_opposite(self):
        """Opposite vectors should have similarity of -1.0."""
        from src.middleware.semantic_cache import SemanticCache

        a = [1.0, 0.0]
        b = [-1.0, 0.0]
        score = SemanticCache._cosine_similarity(a, b)
        assert abs(score + 1.0) < 0.001

    def test_cosine_similarity_handles_different_dimensions(self):
        """Should handle vectors of different lengths by truncating."""
        from src.middleware.semantic_cache import SemanticCache

        a = [1.0, 0.0, 1.0, 0.0]
        b = [1.0, 0.0]
        score = SemanticCache._cosine_similarity(a, b)
        assert score == 1.0  # First two dimensions match perfectly

    @pytest.mark.asyncio
    async def test_get_returns_none_when_disabled(self):
        """Cache get should return None when disabled."""
        from src.middleware.semantic_cache import SemanticCache
        from src.config import RedisConfig

        cache = SemanticCache()
        cache._config = RedisConfig(enabled=False)
        result = await cache.get("test prompt")
        assert result is None

    @pytest.mark.asyncio
    async def test_set_does_nothing_when_disabled(self):
        """Cache set should be a no-op when disabled."""
        from src.middleware.semantic_cache import SemanticCache
        from src.config import RedisConfig

        cache = SemanticCache()
        cache._config = RedisConfig(enabled=False)
        # Should not raise
        await cache.set("test", {"response": "test"}, "gpt-4o")
