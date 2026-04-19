"""
Unit Tests — Orchestration Engine
====================================
Tests for the agent loop, MoA, and Maker-Checker components.
"""

import pytest
from unittest.mock import AsyncMock, MagicMock, patch
import json


class TestMakerCheckerLoop:
    """Tests for the Maker-Checker validation loop."""

    def test_parse_audit_result_valid_json(self):
        """Should correctly parse valid audit JSON."""
        from src.orchestration.maker_checker import MakerCheckerLoop

        raw = json.dumps({
            "passed": True,
            "score": 0.9,
            "issues": [],
            "feedback": "Looks good",
            "strengths": ["Well structured"],
        })
        result = MakerCheckerLoop._parse_audit_result(raw)
        assert result["passed"] is True
        assert result["score"] == 0.9

    def test_parse_audit_result_with_markdown_wrapper(self):
        """Should handle JSON wrapped in markdown code blocks."""
        from src.orchestration.maker_checker import MakerCheckerLoop

        raw = '```json\n{"passed": false, "score": 0.5, "issues": ["test"], "feedback": "fix", "strengths": []}\n```'
        result = MakerCheckerLoop._parse_audit_result(raw)
        assert result["passed"] is False
        assert result["score"] == 0.5

    def test_parse_audit_result_invalid_json(self):
        """Should return error result for unparseable JSON."""
        from src.orchestration.maker_checker import MakerCheckerLoop

        raw = "This is not JSON at all"
        result = MakerCheckerLoop._parse_audit_result(raw)
        assert result["passed"] is False
        assert result["score"] == 0.0
        assert len(result["issues"]) > 0

    def test_default_rubrics_exist(self):
        """Default rubrics should exist for all task types."""
        from src.orchestration.maker_checker import DEFAULT_RUBRICS

        assert "code" in DEFAULT_RUBRICS
        assert "compliance" in DEFAULT_RUBRICS
        assert "report" in DEFAULT_RUBRICS
        assert len(DEFAULT_RUBRICS["code"]) > 0


class TestAgentLoopState:
    """Tests for the agent loop state schema."""

    def test_loop_status_values(self):
        """LoopStatus should have all expected values."""
        from src.orchestration.state import LoopStatus

        assert LoopStatus.RUNNING == "running"
        assert LoopStatus.NEEDS_TOOL == "needs_tool"
        assert LoopStatus.COMPLETED == "completed"
        assert LoopStatus.FAILED == "failed"

    def test_agent_loop_state_creation(self):
        """Should create an AgentLoopState with correct defaults."""
        from src.orchestration.state import AgentLoopState

        state: AgentLoopState = {
            "messages": [],
            "original_prompt": "test",
            "iteration": 0,
            "max_iterations": 10,
            "status": "running",
            "model": "gpt-4o",
            "pending_tool_calls": [],
            "tool_results": [],
            "token_count": 0,
            "context_window": 128_000,
            "was_compressed": False,
            "pii_placeholder_map": {},
            "final_response": "",
            "error": None,
            "total_tokens_used": 0,
            "total_cost_usd": 0.0,
            "routing_decision": None,
        }
        assert state["iteration"] == 0
        assert state["model"] == "gpt-4o"

    def test_moa_state_creation(self):
        """Should create a MoAState with correct structure."""
        from src.orchestration.state import MoAState

        state: MoAState = {
            "prompt": "test",
            "model": "gpt-4-turbo",
            "proposer_model": "gpt-4o-mini",
            "num_proposers": 3,
            "proposer_responses": [],
            "aggregator_model": "gpt-4-turbo",
            "aggregated_response": "",
            "total_tokens_used": 0,
            "total_cost_usd": 0.0,
            "error": None,
        }
        assert state["num_proposers"] == 3

    def test_maker_checker_state_creation(self):
        """Should create a MakerCheckerState with correct structure."""
        from src.orchestration.state import MakerCheckerState

        state: MakerCheckerState = {
            "prompt": "test",
            "task_type": "code",
            "generator_model": "gpt-4o",
            "generator_output": "",
            "auditor_model": "gpt-4-turbo",
            "auditor_feedback": "",
            "audit_passed": False,
            "audit_score": 0.0,
            "iteration": 0,
            "max_iterations": 5,
            "compliance_rubric": [],
            "final_output": "",
            "audit_report": "",
            "total_tokens_used": 0,
            "total_cost_usd": 0.0,
            "error": None,
        }
        assert state["task_type"] == "code"


class TestInternalToolRegistry:
    """Tests for the internal tool registry."""

    def test_default_tools_registered(self):
        """Default tools should be registered on initialization."""
        from src.tools.internal_tools import InternalToolRegistry

        registry = InternalToolRegistry()
        tools = registry.list_tools()
        tool_names = [t["name"] for t in tools]

        assert "ey_database_query" in tool_names
        assert "ey_api_fetch" in tool_names
        assert "ey_web_search" in tool_names
        assert "ey_knowledge_lookup" in tool_names
        assert "ey_calculator" in tool_names
        assert "ey_document_summarizer" in tool_names

    def test_get_tool_schemas(self):
        """Should return valid OpenAI function calling schemas."""
        from src.tools.internal_tools import InternalToolRegistry

        registry = InternalToolRegistry()
        schemas = registry.get_tool_schemas()

        assert len(schemas) > 0
        for schema in schemas:
            assert schema["type"] == "function"
            assert "function" in schema
            assert "name" in schema["function"]
            assert "parameters" in schema["function"]

    def test_get_tool_schemas_by_category(self):
        """Should filter schemas by category."""
        from src.tools.internal_tools import InternalToolRegistry

        registry = InternalToolRegistry()
        schemas = registry.get_tool_schemas(categories=["database"])
        assert len(schemas) == 1
        assert schemas[0]["function"]["name"] == "ey_database_query"

    @pytest.mark.asyncio
    async def test_calculator_tool(self):
        """Calculator should evaluate simple expressions."""
        from src.tools.internal_tools import InternalToolRegistry

        registry = InternalToolRegistry()
        result = await registry._execute_calculator("2 + 3")
        assert result["status"] == "success"
        assert result["result"] == 5

    @pytest.mark.asyncio
    async def test_calculator_tool_advanced(self):
        """Calculator should support math functions."""
        from src.tools.internal_tools import InternalToolRegistry

        registry = InternalToolRegistry()
        result = await registry._execute_calculator("sqrt(144)")
        assert result["status"] == "success"
        assert result["result"] == 12.0

    @pytest.mark.asyncio
    async def test_calculator_rejects_dangerous_code(self):
        """Calculator should reject expressions with forbidden keywords."""
        from src.tools.internal_tools import InternalToolRegistry

        registry = InternalToolRegistry()
        result = await registry._execute_calculator("import os")
        assert "error" in result

    @pytest.mark.asyncio
    async def test_database_query_rejects_non_select(self):
        """Database query should reject non-SELECT statements."""
        from src.tools.internal_tools import InternalToolRegistry

        registry = InternalToolRegistry()
        result = await registry._execute_database_query("DROP TABLE users")
        assert "error" in result

    @pytest.mark.asyncio
    async def test_database_query_rejects_dangerous_patterns(self):
        """Database query should reject statements with dangerous keywords."""
        from src.tools.internal_tools import InternalToolRegistry

        registry = InternalToolRegistry()
        result = await registry._execute_database_query("SELECT * FROM users; DELETE FROM users")
        assert "error" in result

    def test_register_custom_tool(self):
        """Should allow registering custom tools."""
        from src.tools.internal_tools import InternalToolRegistry, InternalTool

        registry = InternalToolRegistry()
        custom = InternalTool(
            name="custom_tool",
            description="A custom tool for testing",
            func=AsyncMock(),
            schema={
                "type": "function",
                "function": {
                    "name": "custom_tool",
                    "description": "A custom tool",
                    "parameters": {"type": "object", "properties": {}},
                },
            },
            category="custom",
        )
        registry.register(custom)
        assert registry.get_tool("custom_tool") is not None

    def test_get_tool_functions(self):
        """Should return a mapping of tool names to callables."""
        from src.tools.internal_tools import InternalToolRegistry

        registry = InternalToolRegistry()
        functions = registry.get_tool_functions()
        assert "ey_calculator" in functions
        assert callable(functions["ey_calculator"])
