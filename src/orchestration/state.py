"""
LangGraph State Schema
=======================
Defines the state structures used by all orchestration workflows:
- AgentLoopState: For the inner agentic loop
- MoAState: For Mixture of Agents fan-out/fan-in
- MakerCheckerState: For Maker-Checker validation loops
"""

from typing import TypedDict, List, Dict, Any, Optional, Annotated
from enum import Enum


class LoopStatus(str, Enum):
    """Status of an agentic loop iteration."""
    RUNNING = "running"
    NEEDS_TOOL = "needs_tool"
    TOOL_EXECUTED = "tool_executed"
    COMPLETED = "completed"
    FAILED = "failed"
    CONTEXT_COMPRESSED = "context_compressed"


class AgentLoopState(TypedDict, total=False):
    """
    State for the Inner Agentic Loop.

    This state flows through the LangGraph state machine,
    accumulating messages, tool calls, and loop metadata.
    """
    # Core conversation
    messages: List[Dict[str, Any]]
    original_prompt: str

    # Loop control
    iteration: int
    max_iterations: int
    status: str  # LoopStatus value
    model: str

    # Tool execution
    pending_tool_calls: List[Dict[str, Any]]
    tool_results: List[Dict[str, Any]]

    # Context management
    token_count: int
    context_window: int
    was_compressed: bool

    # PII tracking
    pii_placeholder_map: Dict[str, str]

    # Output
    final_response: str
    error: Optional[str]

    # Metadata
    total_tokens_used: int
    total_cost_usd: float
    routing_decision: Optional[Dict[str, Any]]


class MoAState(TypedDict, total=False):
    """
    State for the Mixture of Agents (MoA) pattern.

    Tracks the fan-out to multiple proposer models and
    the fan-in aggregation step.
    """
    # Input
    prompt: str
    model: str

    # Proposer outputs (fan-out)
    proposer_model: str
    num_proposers: int
    proposer_responses: List[Dict[str, Any]]

    # Aggregation (fan-in)
    aggregator_model: str
    aggregated_response: str

    # Metadata
    total_tokens_used: int
    total_cost_usd: float
    error: Optional[str]


class MakerCheckerState(TypedDict, total=False):
    """
    State for the Maker-Checker validation loop.

    Tracks the generator and auditor iterations, including
    structured feedback from the auditor.
    """
    # Input
    prompt: str
    task_type: str  # "code", "compliance", "report"

    # Maker (Generator)
    generator_model: str
    generator_output: str

    # Checker (Auditor)
    auditor_model: str
    auditor_feedback: str
    audit_passed: bool
    audit_score: float  # 0.0 - 1.0

    # Loop control
    iteration: int
    max_iterations: int

    # Rubric
    compliance_rubric: List[str]

    # Output
    final_output: str
    audit_report: str

    # Metadata
    total_tokens_used: int
    total_cost_usd: float
    error: Optional[str]


class ResearchState(TypedDict, total=False):
    """
    State for the deep research workflow.

    Combines agentic loops with multi-step research patterns.
    """
    # Input
    topic: str
    depth: str  # "quick", "standard", "deep"

    # Research steps
    research_queries: List[str]
    research_results: List[Dict[str, Any]]

    # Analysis
    analysis_steps: List[str]
    synthesis: str

    # Output
    final_report: str

    # Metadata
    models_used: List[str]
    total_tokens_used: int
    total_cost_usd: float
