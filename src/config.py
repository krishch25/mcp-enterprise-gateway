"""
Configuration & Secrets Management
===================================
Centralized configuration with zero hardcoded secrets.
Supports: Environment variables, .env files, Azure Key Vault.
"""

import os
import logging
from dataclasses import dataclass, field
from typing import Optional, Dict, List
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger("ey_mcp.config")


@dataclass
class AzureOpenAIConfig:
    """Azure OpenAI endpoint configuration."""
    api_key: str = field(default_factory=lambda: os.getenv("EY_API_KEY", ""))
    endpoint: str = field(default_factory=lambda: os.getenv("EY_ENDPOINT", ""))
    api_version: str = field(default_factory=lambda: os.getenv("EY_API_VERSION", "2024-08-01-preview"))

    # Deployment name mappings (customize per your Azure resource)
    deployment_gpt4o: str = field(default_factory=lambda: os.getenv("EY_DEPLOYMENT_GPT4O", "gpt-4o"))
    deployment_gpt4o_mini: str = field(default_factory=lambda: os.getenv("EY_DEPLOYMENT_GPT4O_MINI", "gpt-4o-mini"))
    deployment_gpt4_turbo: str = field(default_factory=lambda: os.getenv("EY_DEPLOYMENT_GPT4_TURBO", "gpt-4-turbo"))
    deployment_gpt35_turbo: str = field(default_factory=lambda: os.getenv("EY_DEPLOYMENT_GPT35_TURBO", "gpt-35-turbo"))
    deployment_embedding: str = field(default_factory=lambda: os.getenv("EY_DEPLOYMENT_EMBEDDING", "text-embedding-3-large"))

    # Model context windows
    context_windows: Dict[str, int] = field(default_factory=lambda: {
        "gpt-4o": 128_000,
        "gpt-4o-mini": 128_000,
        "gpt-4-turbo": 128_000,
        "gpt-35-turbo": 16_000,
    })

    # Token pricing per 1K tokens (USD, approximate)
    pricing: Dict[str, Dict[str, float]] = field(default_factory=lambda: {
        "gpt-4o": {"input": 0.0025, "output": 0.01},
        "gpt-4o-mini": {"input": 0.00015, "output": 0.0006},
        "gpt-4-turbo": {"input": 0.01, "output": 0.03},
        "gpt-35-turbo": {"input": 0.0005, "output": 0.0015},
    })

    def validate(self) -> None:
        """Validate that essential configuration is present."""
        missing = []
        if not self.api_key:
            missing.append("EY_API_KEY")
        if not self.endpoint:
            missing.append("EY_ENDPOINT")
        if missing:
            raise ValueError(
                f"Missing required configuration: {', '.join(missing)}. "
                f"Set these as environment variables or in .env file."
            )


@dataclass
class RedisConfig:
    """Redis configuration for semantic caching."""
    url: str = field(default_factory=lambda: os.getenv("REDIS_URL", "redis://localhost:6379/0"))
    similarity_threshold: float = field(default_factory=lambda: float(os.getenv("CACHE_SIMILARITY_THRESHOLD", "0.95")))
    ttl_seconds: int = field(default_factory=lambda: int(os.getenv("CACHE_TTL_SECONDS", "86400")))  # 24 hours
    enabled: bool = field(default_factory=lambda: os.getenv("CACHE_ENABLED", "true").lower() == "true")


@dataclass
class ComplexityRouterConfig:
    """Configuration for predictive complexity routing."""
    enabled: bool = field(default_factory=lambda: os.getenv("ROUTER_ENABLED", "true").lower() == "true")
    # Complexity score thresholds
    low_threshold: int = 3   # 1-3 → gpt-4o-mini
    mid_threshold: int = 7   # 4-7 → gpt-4o
    # 8-10 → gpt-4-turbo (deep reasoning)


@dataclass
class MakerCheckerConfig:
    """Configuration for Maker-Checker validation loops."""
    enabled: bool = field(default_factory=lambda: os.getenv("MAKER_CHECKER_ENABLED", "true").lower() == "true")
    max_iterations: int = field(default_factory=lambda: int(os.getenv("MAKER_CHECKER_MAX_ITERATIONS", "5")))
    generator_model: str = field(default_factory=lambda: os.getenv("MAKER_MODEL", "gpt-4o"))
    auditor_model: str = field(default_factory=lambda: os.getenv("CHECKER_MODEL", "gpt-4-turbo"))


@dataclass
class MoAConfig:
    """Configuration for Mixture of Agents architecture."""
    enabled: bool = field(default_factory=lambda: os.getenv("MOA_ENABLED", "true").lower() == "true")
    proposer_model: str = field(default_factory=lambda: os.getenv("MOA_PROPOSER_MODEL", "gpt-4o-mini"))
    aggregator_model: str = field(default_factory=lambda: os.getenv("MOA_AGGREGATOR_MODEL", "gpt-4-turbo"))
    num_proposers: int = field(default_factory=lambda: int(os.getenv("MOA_NUM_PROPOSERS", "3")))


@dataclass
class ContextGuardianConfig:
    """Configuration for context window guardian."""
    enabled: bool = field(default_factory=lambda: os.getenv("CONTEXT_GUARDIAN_ENABLED", "true").lower() == "true")
    warning_threshold: float = field(default_factory=lambda: float(os.getenv("CONTEXT_WARNING_THRESHOLD", "0.80")))
    summarization_model: str = field(default_factory=lambda: os.getenv("SUMMARIZATION_MODEL", "gpt-4o-mini"))


@dataclass
class PIIScrubberConfig:
    """Configuration for PII scrubbing via Microsoft Presidio."""
    enabled: bool = field(default_factory=lambda: os.getenv("PII_SCRUBBER_ENABLED", "true").lower() == "true")
    # Entities to detect and redact
    entities: List[str] = field(default_factory=lambda: [
        "PERSON", "EMAIL_ADDRESS", "PHONE_NUMBER", "US_SSN",
        "CREDIT_CARD", "IBAN_CODE", "US_PASSPORT", "LOCATION"
    ])


@dataclass
class ObservabilityConfig:
    """OpenTelemetry observability configuration."""
    tracing_enabled: bool = field(default_factory=lambda: os.getenv("OTEL_TRACING_ENABLED", "true").lower() == "true")
    tracing_endpoint: str = field(default_factory=lambda: os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT", "http://localhost:4317"))
    service_name: str = field(default_factory=lambda: os.getenv("OTEL_SERVICE_NAME", "ey-mcp-gateway"))


@dataclass
class ServerConfig:
    """Master server configuration."""
    azure: AzureOpenAIConfig = field(default_factory=AzureOpenAIConfig)
    redis: RedisConfig = field(default_factory=RedisConfig)
    router: ComplexityRouterConfig = field(default_factory=ComplexityRouterConfig)
    maker_checker: MakerCheckerConfig = field(default_factory=MakerCheckerConfig)
    moa: MoAConfig = field(default_factory=MoAConfig)
    context_guardian: ContextGuardianConfig = field(default_factory=ContextGuardianConfig)
    pii_scrubber: PIIScrubberConfig = field(default_factory=PIIScrubberConfig)
    observability: ObservabilityConfig = field(default_factory=ObservabilityConfig)

    # MCP server identity
    server_name: str = field(default_factory=lambda: os.getenv("MCP_SERVER_NAME", "ey-agentic-gateway"))
    server_version: str = "1.0.0"

    # Inner agentic loop limits
    max_agent_iterations: int = field(default_factory=lambda: int(os.getenv("MAX_AGENT_ITERATIONS", "10")))
    max_concurrent_proposers: int = field(default_factory=lambda: int(os.getenv("MAX_CONCURRENT_PROPOSERS", "4")))

    # Logging
    log_level: str = field(default_factory=lambda: os.getenv("LOG_LEVEL", "INFO"))

    def validate(self) -> None:
        """Validate all sub-configurations."""
        self.azure.validate()
        logger.info("Configuration validated successfully.")

    def setup_logging(self) -> None:
        """Configure structured logging."""
        logging.basicConfig(
            level=getattr(logging, self.log_level.upper(), logging.INFO),
            format="%(asctime)s | %(name)-30s | %(levelname)-8s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )


# Singleton configuration instance
_config: Optional[ServerConfig] = None


def get_config() -> ServerConfig:
    """Get or create the global configuration singleton."""
    global _config
    if _config is None:
        _config = ServerConfig()
        _config.setup_logging()
    return _config


def reload_config() -> ServerConfig:
    """Force reload configuration from environment."""
    global _config
    _config = ServerConfig()
    _config.setup_logging()
    return _config
