"""
Unit Tests — Observability
=============================
Tests for the OpenTelemetry telemetry manager.
"""

import pytest
from unittest.mock import patch, MagicMock


class TestTelemetryManager:
    """Tests for the telemetry manager."""

    def test_increment_counter(self):
        """Should increment named counters."""
        from src.observability.tracing import TelemetryManager

        tm = TelemetryManager()
        tm.increment_counter("requests_total", 1)
        assert tm._counters["requests_total"] == 1

        tm.increment_counter("requests_total", 1)
        assert tm._counters["requests_total"] == 2

    def test_record_metric(self):
        """Should record metric data points."""
        from src.observability.tracing import TelemetryManager

        tm = TelemetryManager()
        tm.record_metric("latency_ms", 150.0, {"model": "gpt-4o"})
        assert len(tm._metrics) == 1
        assert tm._metrics[0].name == "latency_ms"
        assert tm._metrics[0].value == 150.0

    def test_cache_hit_ratio_no_data(self):
        """Cache hit ratio should be 0 when no data."""
        from src.observability.tracing import TelemetryManager

        tm = TelemetryManager()
        assert tm.get_cache_hit_ratio() == 0.0

    def test_cache_hit_ratio_with_data(self):
        """Cache hit ratio should calculate correctly."""
        from src.observability.tracing import TelemetryManager

        tm = TelemetryManager()
        tm.increment_counter("cache_hits", 7)
        tm.increment_counter("cache_misses", 3)
        assert abs(tm.get_cache_hit_ratio() - 0.7) < 0.001

    def test_get_stats(self):
        """Should return comprehensive stats."""
        from src.observability.tracing import TelemetryManager

        tm = TelemetryManager()
        stats = tm.get_stats()
        assert "otel_enabled" in stats
        assert "counters" in stats
        assert "cache_hit_ratio" in stats

    def test_mask_pii_email(self):
        """Should mask email addresses in log output."""
        from src.observability.tracing import TelemetryManager

        text = "User email is john.doe@ey.com please check"
        masked = TelemetryManager.mask_pii(text)
        assert "john.doe@ey.com" not in masked
        assert "[EMAIL_REDACTED]" in masked

    def test_mask_pii_phone(self):
        """Should mask phone numbers in log output."""
        from src.observability.tracing import TelemetryManager

        text = "Call 555-123-4567 for details"
        masked = TelemetryManager.mask_pii(text)
        assert "555-123-4567" not in masked
        assert "[PHONE_REDACTED]" in masked

    def test_mask_pii_ssn(self):
        """Should mask SSNs in log output."""
        from src.observability.tracing import TelemetryManager

        text = "SSN on file: 123-45-6789"
        masked = TelemetryManager.mask_pii(text)
        assert "123-45-6789" not in masked

    def test_mask_pii_no_pii(self):
        """Should not modify text without PII."""
        from src.observability.tracing import TelemetryManager

        text = "The quarterly revenue report shows growth."
        masked = TelemetryManager.mask_pii(text)
        assert masked == text

    def test_span_context_manager(self):
        """Span context manager should track timing."""
        from src.observability.tracing import TelemetryManager
        import time

        tm = TelemetryManager()

        with tm.span("test_operation", {"key": "value"}) as span:
            time.sleep(0.01)  # 10ms

        assert span.duration_ms is not None
        assert span.duration_ms >= 10  # At least 10ms
        assert span.status == "ok"

    def test_span_context_manager_error(self):
        """Span should capture errors."""
        from src.observability.tracing import TelemetryManager

        tm = TelemetryManager()

        with pytest.raises(ValueError):
            with tm.span("failing_operation") as span:
                raise ValueError("test error")

        assert span.status == "error"
        assert "test error" in span.attributes.get("error", "")
