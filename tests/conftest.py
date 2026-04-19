"""
Pytest Configuration
=====================
Shared fixtures and configuration for all test modules.
"""

import os
import pytest
from unittest.mock import patch


@pytest.fixture(autouse=True)
def set_test_env():
    """Set required environment variables for all tests."""
    with patch.dict(os.environ, {
        "EY_API_KEY": "test-api-key-for-unit-tests",
        "EY_ENDPOINT": "https://test.openai.azure.com/",
        "EY_API_VERSION": "2024-08-01-preview",
    }):
        yield
