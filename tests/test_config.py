"""
Unit Tests — Configuration Module
===================================
Tests for the configuration and secrets management system.
"""

import os
import pytest
from unittest.mock import patch


class TestAzureOpenAIConfig:
    """Tests for Azure OpenAI configuration."""

    def test_default_config_loads_from_env(self):
        """Config should load values from environment variables."""
        from src.config import AzureOpenAIConfig

        with patch.dict(os.environ, {
            "EY_API_KEY": "test-key-123",
            "EY_ENDPOINT": "https://test.openai.azure.com/",
            "EY_API_VERSION": "2024-01-01",
        }):
            config = AzureOpenAIConfig()
            assert config.api_key == "test-key-123"
            assert config.endpoint == "https://test.openai.azure.com/"
            assert config.api_version == "2024-01-01"

    def test_validate_raises_on_missing_api_key(self):
        """Validation should raise if EY_API_KEY is missing."""
        from src.config import AzureOpenAIConfig

        with patch.dict(os.environ, {}, clear=True):
            config = AzureOpenAIConfig()
            config.api_key = ""
            config.endpoint = "https://test.openai.azure.com/"
            with pytest.raises(ValueError, match="EY_API_KEY"):
                config.validate()

    def test_validate_raises_on_missing_endpoint(self):
        """Validation should raise if EY_ENDPOINT is missing."""
        from src.config import AzureOpenAIConfig

        with patch.dict(os.environ, {}, clear=True):
            config = AzureOpenAIConfig()
            config.api_key = "test-key"
            config.endpoint = ""
            with pytest.raises(ValueError, match="EY_ENDPOINT"):
                config.validate()

    def test_context_windows_defaults(self):
        """Context windows should have default values for known models."""
        from src.config import AzureOpenAIConfig

        config = AzureOpenAIConfig()
        assert config.context_windows["gpt-4o"] == 128_000
        assert config.context_windows["gpt-35-turbo"] == 16_000

    def test_pricing_defaults(self):
        """Pricing should have default values for known models."""
        from src.config import AzureOpenAIConfig

        config = AzureOpenAIConfig()
        assert "input" in config.pricing["gpt-4o"]
        assert "output" in config.pricing["gpt-4o"]


class TestServerConfig:
    """Tests for the master server configuration."""

    def test_default_server_name(self):
        """Server name should default to 'ey-agentic-gateway'."""
        from src.config import ServerConfig

        with patch.dict(os.environ, {
            "EY_API_KEY": "test-key",
            "EY_ENDPOINT": "https://test.openai.azure.com/",
        }):
            config = ServerConfig()
            assert config.server_name == "ey-agentic-gateway"

    def test_feature_toggles(self):
        """Feature toggles should respect environment variables."""
        from src.config import ServerConfig

        with patch.dict(os.environ, {
            "EY_API_KEY": "test-key",
            "EY_ENDPOINT": "https://test.openai.azure.com/",
            "CACHE_ENABLED": "false",
            "ROUTER_ENABLED": "false",
        }):
            config = ServerConfig()
            assert config.redis.enabled is False
            assert config.router.enabled is False


class TestSingletonConfig:
    """Tests for the config singleton pattern."""

    def test_get_config_returns_instance(self):
        """get_config() should return a ServerConfig instance."""
        from src.config import get_config, ServerConfig

        with patch.dict(os.environ, {
            "EY_API_KEY": "test-key",
            "EY_ENDPOINT": "https://test.openai.azure.com/",
        }):
            config = get_config()
            assert isinstance(config, ServerConfig)

    def test_reload_config_creates_new_instance(self):
        """reload_config() should create a fresh configuration."""
        from src.config import reload_config

        with patch.dict(os.environ, {
            "EY_API_KEY": "test-key",
            "EY_ENDPOINT": "https://test.openai.azure.com/",
        }):
            config1 = reload_config()
            config2 = reload_config()
            # Should be different objects
            assert config1 is not config2
