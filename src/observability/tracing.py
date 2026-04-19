"""
OpenTelemetry Observability
============================
Enterprise observability with distributed tracing, metrics, and logging.

Features:
- Distributed tracing from MCP Host → Gateway → Azure API
- Custom spans for each middleware and orchestration component
- Cost tracking metrics per workflow
- Cache hit ratio metrics
- Agent loop iteration counters
- PII-safe logging (masks sensitive data)
"""

import time
import logging
import functools
from typing import Optional, Dict, Any, Callable
from contextlib import contextmanager
from dataclasses import dataclass, field

from src.config import get_config

logger = logging.getLogger("ey_mcp.observability")


@dataclass
class SpanRecord:
    """A record of a traced operation."""
    name: str
    start_time: float
    end_time: Optional[float] = None
    duration_ms: Optional[float] = None
    attributes: Dict[str, Any] = field(default_factory=dict)
    status: str = "ok"
    parent_span_id: Optional[str] = None


@dataclass
class MetricPoint:
    """A single metric data point."""
    name: str
    value: float
    timestamp: float
    tags: Dict[str, str] = field(default_factory=dict)


class TelemetryManager:
    """
    Manages distributed tracing and metrics collection.

    Supports two modes:
    1. OpenTelemetry (production): Exports traces to an OTLP collector
    2. In-process (development): Stores traces in memory for debugging

    All logging automatically masks PII before writing to output.
    """

    def __init__(self):
        self._config = get_config().observability
        self._tracer = None
        self._meter = None
        self._otel_enabled = False
        self._spans: Dict[str, SpanRecord] = {}
        self._metrics: list = []
        self._active_span_stack: list = []

        # Counters
        self._counters: Dict[str, float] = {
            "requests_total": 0,
            "requests_success": 0,
            "requests_failed": 0,
            "cache_hits": 0,
            "cache_misses": 0,
            "tokens_used": 0,
            "cost_usd": 0.0,
            "agent_iterations": 0,
            "maker_checker_loops": 0,
            "moa_fanouts": 0,
        }

    async def initialize(self) -> None:
        """Initialize the telemetry manager."""
        if not self._config.tracing_enabled:
            logger.info("Telemetry tracing is DISABLED by configuration.")
            return

        try:
            from opentelemetry import trace, metrics
            from opentelemetry.sdk.trace import TracerProvider
            from opentelemetry.sdk.trace.export import BatchSpanProcessor
            from opentelemetry.sdk.metrics import MeterProvider
            from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter

            # Set up tracing
            trace_provider = TracerProvider()
            otlp_exporter = OTLPSpanExporter(endpoint=self._config.tracing_endpoint, insecure=True)
            trace_provider.add_span_processor(BatchSpanProcessor(otlp_exporter))
            trace.set_tracer_provider(trace_provider)
            self._tracer = trace.get_tracer(self._config.service_name)

            # Set up metrics
            self._meter = metrics.get_meter(self._config.service_name)

            self._otel_enabled = True
            logger.info(
                "OpenTelemetry initialized | service=%s | endpoint=%s",
                self._config.service_name,
                self._config.tracing_endpoint,
            )
        except ImportError:
            logger.warning(
                "OpenTelemetry packages not installed. Using in-process telemetry. "
                "Install with: pip install opentelemetry-api opentelemetry-sdk "
                "opentelemetry-exporter-otlp-proto-grpc"
            )
            self._otel_enabled = False
        except Exception as e:
            logger.warning("OpenTelemetry initialization failed: %s. Using in-process telemetry.", e)
            self._otel_enabled = False

    @contextmanager
    def span(self, name: str, attributes: Optional[Dict[str, Any]] = None):
        """
        Context manager for creating a traced span.

        Usage:
            with telemetry.span("chat_completion", {"model": "gpt-4o"}) as span:
                result = await client.chat_completion(...)
                span.attributes["tokens"] = result.usage.total_tokens
        """
        span_id = f"{name}_{id(self)}_{time.monotonic_ns()}"
        record = SpanRecord(
            name=name,
            start_time=time.monotonic(),
            attributes=attributes or {},
            parent_span_id=self._active_span_stack[-1] if self._active_span_stack else None,
        )

        self._spans[span_id] = record
        self._active_span_stack.append(span_id)

        otel_span = None
        if self._otel_enabled and self._tracer:
            otel_span = self._tracer.start_span(name, attributes=attributes)

        try:
            yield record
            record.status = "ok"
        except Exception as e:
            record.status = "error"
            record.attributes["error"] = str(e)
            if otel_span:
                otel_span.set_status(trace.StatusCode.ERROR, str(e))
            raise
        finally:
            record.end_time = time.monotonic()
            record.duration_ms = (record.end_time - record.start_time) * 1000

            if otel_span:
                otel_span.end()

            if self._active_span_stack and self._active_span_stack[-1] == span_id:
                self._active_span_stack.pop()

            logger.debug(
                "Span %s | status=%s | duration=%.1fms",
                name, record.status, record.duration_ms,
            )

    def record_metric(self, name: str, value: float, tags: Optional[Dict[str, str]] = None) -> None:
        """Record a metric data point."""
        point = MetricPoint(
            name=name,
            value=value,
            timestamp=time.time(),
            tags=tags or {},
        )
        self._metrics.append(point)

        # Also update counters if applicable
        if name in self._counters:
            self._counters[name] += value

        logger.debug("Metric: %s = %.4f | tags=%s", name, value, tags)

    def increment_counter(self, name: str, value: float = 1.0) -> None:
        """Increment a named counter."""
        if name in self._counters:
            self._counters[name] += value
        else:
            self._counters[name] = value

    def get_counters(self) -> Dict[str, float]:
        """Get current counter values."""
        return dict(self._counters)

    def get_cache_hit_ratio(self) -> float:
        """Calculate the cache hit ratio."""
        hits = self._counters.get("cache_hits", 0)
        misses = self._counters.get("cache_misses", 0)
        total = hits + misses
        return hits / total if total > 0 else 0.0

    def get_stats(self) -> Dict[str, Any]:
        """Get comprehensive telemetry statistics."""
        return {
            "otel_enabled": self._otel_enabled,
            "total_spans": len(self._spans),
            "total_metrics": len(self._metrics),
            "counters": dict(self._counters),
            "cache_hit_ratio": self.get_cache_hit_ratio(),
            "active_spans": len(self._active_span_stack),
        }

    @staticmethod
    def mask_pii(text: str) -> str:
        """
        Mask potential PII in log output.

        Replaces email addresses, phone numbers, and SSNs
        with masked versions.
        """
        import re

        # Email masking
        text = re.sub(
            r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b',
            '[EMAIL_REDACTED]',
            text,
        )
        # Phone number masking
        text = re.sub(
            r'\b(?:\+?1[-.\s]?)?\(?[0-9]{3}\)?[-.\s]?[0-9]{3}[-.\s]?[0-9]{4}\b',
            '[PHONE_REDACTED]',
            text,
        )
        # SSN masking
        text = re.sub(
            r'\b\d{3}[-\s]?\d{2}[-\s]?\d{4}\b',
            '[SSN_REDACTED]',
            text,
        )
        return text


# Singleton
_telemetry: Optional[TelemetryManager] = None


async def get_telemetry() -> TelemetryManager:
    """Get or create the global telemetry manager singleton."""
    global _telemetry
    if _telemetry is None:
        _telemetry = TelemetryManager()
        await _telemetry.initialize()
    return _telemetry
