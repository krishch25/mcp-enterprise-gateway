"""
Inner Agentic Loop — LangGraph State Machine
===============================================
Implements the core agentic loop that allows the MCP server to
autonomously iterate on AI tasks using tool calls, WITHOUT
exposing the internal complexity to the MCP Host (Claude).

The loop:
1. Send messages + tools to the model
2. If model requests a tool call → execute it internally → add result → loop
3. If model returns a text response → return to caller
4. Context Guardian checks token usage each iteration
5. Max iteration safety limit prevents infinite loops

This solves the "Tool Paradox": In standard MCP, if Claude calls your
server to use GPT-4, GPT-4 cannot see or use Claude's tools. With the
inner agentic loop, GPT-4 can call internal tools iteratively.
"""

import json
import logging
from typing import Dict, Any, List, Optional

from src.config import get_config
from src.client.resilient_azure_client import ResilientAzureClient, get_client
from src.orchestration.state import AgentLoopState, LoopStatus
from src.middleware.context_guardian import ContextGuardian, get_guardian

logger = logging.getLogger("ey_mcp.agent_loop")


class AgentLoop:
    """
    Inner agentic loop that runs inside the MCP server.

    This is the core engine that enables GPT-4 (or any model) to
    iteratively call internal tools, validate results, and build
    complex responses — all hidden from the MCP Host.
    """

    def __init__(self):
        self._client: Optional[ResilientAzureClient] = None
        self._guardian: Optional[ContextGuardian] = None
        self._internal_tools: Dict[str, Any] = {}

    async def initialize(
        self,
        client: ResilientAzureClient,
        guardian: ContextGuardian,
        internal_tools: Optional[Dict[str, Any]] = None,
    ) -> None:
        """
        Initialize the agent loop with dependencies.

        Args:
            client: ResilientAzureClient for API calls.
            guardian: ContextGuardian for token management.
            internal_tools: Dict mapping tool names to callables.
        """
        self._client = client
        self._guardian = guardian
        self._internal_tools = internal_tools or {}
        logger.info(
            "Agent loop initialized with %d internal tools: %s",
            len(self._internal_tools),
            list(self._internal_tools.keys()),
        )

    def register_tool(self, name: str, func: callable, schema: Dict[str, Any]) -> None:
        """
        Register an internal tool that the agent can call.

        Args:
            name: Tool name (must match OpenAI function calling schema).
            func: Async callable that executes the tool.
            schema: OpenAI function calling schema.
        """
        self._internal_tools[name] = {"func": func, "schema": schema}
        logger.debug("Registered internal tool: %s", name)

    def get_tool_schemas(self) -> List[Dict[str, Any]]:
        """Get OpenAI function calling schemas for all registered tools."""
        return [
            tool_info["schema"]
            for tool_info in self._internal_tools.values()
        ]

    async def run(
        self,
        prompt: str,
        model: str = "gpt-4o",
        system_prompt: Optional[str] = None,
        max_iterations: Optional[int] = None,
        temperature: float = 0.7,
        tools: Optional[List[str]] = None,
    ) -> AgentLoopState:
        """
        Execute the inner agentic loop.

        Args:
            prompt: The user's prompt.
            model: Model to use for the agent.
            system_prompt: Optional system prompt for the agent.
            max_iterations: Override max iterations.
            temperature: Model temperature.
            tools: Optional list of tool names to enable (None = all).

        Returns:
            Final AgentLoopState with the result.
        """
        config = get_config()

        # Initialize state
        messages: List[Dict[str, Any]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        state: AgentLoopState = {
            "messages": messages,
            "original_prompt": prompt,
            "iteration": 0,
            "max_iterations": max_iterations or config.max_agent_iterations,
            "status": LoopStatus.RUNNING,
            "model": model,
            "pending_tool_calls": [],
            "tool_results": [],
            "token_count": 0,
            "context_window": config.azure.context_windows.get(model, 128_000),
            "was_compressed": False,
            "pii_placeholder_map": {},
            "final_response": "",
            "error": None,
            "total_tokens_used": 0,
            "total_cost_usd": 0.0,
            "routing_decision": None,
        }

        # Get tool schemas for the selected tools
        tool_schemas = self._get_enabled_tool_schemas(tools)

        logger.info(
            "Agent loop started | model=%s | max_iter=%d | tools=%s",
            model,
            state["max_iterations"],
            [s["function"]["name"] for s in tool_schemas] if tool_schemas else "none",
        )

        while state["iteration"] < state["max_iterations"]:
            state["iteration"] += 1

            # Context Guardian: check and compress if needed
            try:
                state["messages"] = await self._guardian.guard_and_compress(
                    state["messages"], model
                )
                if self._guardian.check_context_health(state["messages"], model)["needs_compression"]:
                    state["was_compressed"] = True
            except Exception as e:
                logger.warning("Context guardian check failed: %s", e)

            try:
                # Call the model
                kwargs: Dict[str, Any] = {
                    "messages": state["messages"],
                    "model": model,
                    "temperature": temperature,
                }
                if tool_schemas:
                    kwargs["tools"] = tool_schemas
                    kwargs["tool_choice"] = "auto"

                completion = await self._client.chat_completion(**kwargs)

                # Track usage
                if completion.usage:
                    state["total_tokens_used"] += completion.usage.total_tokens or 0

                # Get the assistant's response
                assistant_message = completion.choices[0].message
                state["messages"].append(assistant_message.model_dump())

                # Check if the model wants to call tools
                tool_calls = assistant_message.tool_calls

                if tool_calls:
                    state["status"] = LoopStatus.NEEDS_TOOL
                    state["pending_tool_calls"] = [tc.model_dump() for tc in tool_calls]

                    logger.debug(
                        "Iteration %d: Model requested %d tool calls",
                        state["iteration"],
                        len(tool_calls),
                    )

                    # Execute each tool call
                    for tool_call in tool_calls:
                        result = await self._execute_tool_call(tool_call)
                        state["tool_results"].append(result)

                        # Add tool result to messages
                        state["messages"].append({
                            "role": "tool",
                            "tool_call_id": tool_call.id,
                            "content": json.dumps(result, default=str),
                        })

                    state["status"] = LoopStatus.TOOL_EXECUTED
                    # Continue the loop — the model will see the tool results

                else:
                    # Model returned a text response — we're done
                    state["status"] = LoopStatus.COMPLETED
                    state["final_response"] = assistant_message.content or ""
                    logger.info(
                        "Agent loop completed | iterations=%d | tokens=%d | response_len=%d",
                        state["iteration"],
                        state["total_tokens_used"],
                        len(state["final_response"]),
                    )
                    break

            except Exception as e:
                logger.error("Agent loop error at iteration %d: %s", state["iteration"], e)
                state["status"] = LoopStatus.FAILED
                state["error"] = str(e)
                break

        # Check if we hit max iterations
        if state["iteration"] >= state["max_iterations"] and state["status"] != LoopStatus.COMPLETED:
            logger.warning(
                "Agent loop hit max iterations (%d) without completing",
                state["max_iterations"],
            )
            # Extract whatever response we have
            if not state["final_response"]:
                last_assistant = None
                for msg in reversed(state["messages"]):
                    if msg.get("role") == "assistant" and msg.get("content"):
                        last_assistant = msg["content"]
                        break
                state["final_response"] = last_assistant or "Agent loop reached maximum iterations without a complete response."
                state["error"] = "Max iterations reached"

        return state

    async def _execute_tool_call(self, tool_call) -> Dict[str, Any]:
        """
        Execute an internal tool call from the model.

        Args:
            tool_call: OpenAI tool call object.

        Returns:
            Tool execution result as a dict.
        """
        tool_name = tool_call.function.name
        tool_args = {}

        try:
            tool_args = json.loads(tool_call.function.arguments)
        except json.JSONDecodeError:
            logger.warning("Failed to parse tool arguments for %s", tool_name)
            return {"error": f"Invalid JSON arguments for tool {tool_name}"}

        tool_info = self._internal_tools.get(tool_name)
        if tool_info is None:
            logger.warning("Unknown tool requested: %s", tool_name)
            return {"error": f"Unknown tool: {tool_name}"}

        try:
            logger.debug("Executing tool: %s | args: %s", tool_name, list(tool_args.keys()))
            result = await tool_info["func"](**tool_args)
            logger.debug("Tool %s completed successfully", tool_name)
            return result
        except Exception as e:
            logger.error("Tool %s execution failed: %s", tool_name, e)
            return {"error": f"Tool execution failed: {str(e)}"}

    def _get_enabled_tool_schemas(self, tools: Optional[List[str]] = None) -> List[Dict[str, Any]]:
        """Get schemas for enabled tools."""
        if not self._internal_tools:
            return []

        if tools is None:
            # Return all tool schemas
            return [
                info["schema"]
                for info in self._internal_tools.values()
            ]

        # Return only specified tool schemas
        return [
            self._internal_tools[name]["schema"]
            for name in tools
            if name in self._internal_tools
        ]


# Singleton
_loop: Optional[AgentLoop] = None


async def get_agent_loop() -> AgentLoop:
    """Get or create the global agent loop singleton."""
    global _loop
    if _loop is None:
        _loop = AgentLoop()
    return _loop
