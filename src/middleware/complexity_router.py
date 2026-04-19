"""
Predictive Complexity Router
=============================
Uses a fast call to gpt-35-turbo (< 100ms) to classify the incoming
prompt's complexity (1-10) and intent before routing to the optimal model.

Routing Logic:
  - Complexity 1-3  → gpt-4o-mini (fast, cheap)
  - Complexity 4-7  → gpt-4o (balanced)
  - Complexity 8-10 + Code intent → gpt-4-turbo (deep reasoning)
  - Complexity 8-10 + General     → gpt-4o (strong reasoning)

The classifier also identifies intents: general, code, research, creative, compliance
"""

import json
import logging
from typing import Optional, Dict, Any
from dataclasses import dataclass
from enum import Enum

from src.config import get_config

logger = logging.getLogger("ey_mcp.router")


class ComplexityLevel(Enum):
    """Complexity classification levels."""
    LOW = "low"        # 1-3
    MEDIUM = "medium"  # 4-7
    HIGH = "high"      # 8-10


class IntentType(Enum):
    """Intent classification types."""
    GENERAL = "general"
    CODE = "code"
    RESEARCH = "research"
    CREATIVE = "creative"
    COMPLIANCE = "compliance"
    CLASSIFICATION = "classification"
    SUMMARIZATION = "summarization"


@dataclass
class RoutingDecision:
    """Result of complexity routing analysis."""
    complexity_score: int          # 1-10
    complexity_level: ComplexityLevel
    intent: IntentType
    recommended_model: str
    recommended_temperature: float
    reasoning: str
    classification_latency_ms: float


# System prompt for the fast classifier
CLASSIFIER_SYSTEM_PROMPT = """You are a prompt complexity classifier. Analyze the user's prompt and respond with ONLY a JSON object (no markdown, no explanation):

{
  "complexity": <integer 1-10>,
  "intent": "<one of: general, code, research, creative, compliance, classification, summarization>",
  "reasoning": "<one sentence explaining why>"
}

Complexity scale:
1-3: Simple factual questions, greetings, basic classification, simple rephrasing
4-6: Moderate analysis, comparison, structured writing, multi-step instructions
7-8: Complex reasoning, code generation, detailed research, policy analysis
9-10: Highly complex multi-step reasoning, compliance auditing, architectural design, mathematical proofs

Intent types:
- general: General conversation, Q&A
- code: Code generation, debugging, code review
- research: Research, analysis, literature review
- creative: Creative writing, brainstorming, ideation
- compliance: Compliance checking, policy review, audit
- classification: Categorization, labeling, sorting
- summarization: Summarization, condensation, extraction
"""


class ComplexityRouter:
    """
    Predictive complexity router that uses gpt-35-turbo to quickly
    classify prompts before routing them to the optimal model.
    """

    def __init__(self):
        self._config = get_config().router
        self._client = None  # Lazy init

    async def initialize(self, client) -> None:
        """
        Initialize with the ResilientAzureClient.

        Args:
            client: ResilientAzureClient instance.
        """
        self._client = client
        logger.info("Complexity router initialized (enabled=%s)", self._config.enabled)

    async def route(self, prompt: str, hint_model: Optional[str] = None) -> RoutingDecision:
        """
        Classify prompt complexity and determine the optimal model.

        Args:
            prompt: The user's prompt text.
            hint_model: Optional model hint from the caller (overrides routing).

        Returns:
            RoutingDecision with recommended model and parameters.
        """
        import time

        # If routing is disabled or a model is explicitly specified, pass through
        if not self._config.enabled:
            return RoutingDecision(
                complexity_score=5,
                complexity_level=ComplexityLevel.MEDIUM,
                intent=IntentType.GENERAL,
                recommended_model=hint_model or "gpt-4o",
                recommended_temperature=0.7,
                reasoning="Routing disabled; defaulting to gpt-4o.",
                classification_latency_ms=0.0,
            )

        if hint_model:
            return RoutingDecision(
                complexity_score=5,
                complexity_level=ComplexityLevel.MEDIUM,
                intent=IntentType.GENERAL,
                recommended_model=hint_model,
                recommended_temperature=0.7,
                reasoning=f"Model explicitly specified by caller: {hint_model}",
                classification_latency_ms=0.0,
            )

        start = time.monotonic()

        try:
            # Fast classification call to gpt-35-turbo
            completion = await self._client.chat_completion(
                messages=[
                    {"role": "system", "content": CLASSIFIER_SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
                model="gpt-35-turbo",
                temperature=0.1,  # Low temperature for consistent classification
                max_tokens=200,
                max_retries=1,  # Fast fail
            )

            raw_response = completion.choices[0].message.content.strip()

            # Parse the JSON response
            # Handle potential markdown code block wrapping
            if raw_response.startswith("```"):
                raw_response = raw_response.split("```")[1]
                if raw_response.startswith("json"):
                    raw_response = raw_response[4:]

            classification = json.loads(raw_response)

            complexity = int(classification.get("complexity", 5))
            complexity = max(1, min(10, complexity))  # Clamp to 1-10

            intent_str = classification.get("intent", "general").lower()
            try:
                intent = IntentType(intent_str)
            except ValueError:
                intent = IntentType.GENERAL

            reasoning = classification.get("reasoning", "No reasoning provided.")

            # Map complexity + intent to model
            recommended_model = self._map_to_model(complexity, intent)
            recommended_temperature = self._map_to_temperature(intent)

            # Determine complexity level
            if complexity <= self._config.low_threshold:
                level = ComplexityLevel.LOW
            elif complexity <= self._config.mid_threshold:
                level = ComplexityLevel.MEDIUM
            else:
                level = ComplexityLevel.HIGH

            latency_ms = (time.monotonic() - start) * 1000

            logger.info(
                "Routing | complexity=%d (%s) | intent=%s | model=%s | latency=%.0fms",
                complexity, level.value, intent.value, recommended_model, latency_ms,
            )

            return RoutingDecision(
                complexity_score=complexity,
                complexity_level=level,
                intent=intent,
                recommended_model=recommended_model,
                recommended_temperature=recommended_temperature,
                reasoning=reasoning,
                classification_latency_ms=latency_ms,
            )

        except Exception as e:
            logger.warning("Complexity routing failed (defaulting to gpt-4o): %s", e)
            return RoutingDecision(
                complexity_score=5,
                complexity_level=ComplexityLevel.MEDIUM,
                intent=IntentType.GENERAL,
                recommended_model="gpt-4o",
                recommended_temperature=0.7,
                reasoning=f"Classification error: {str(e)}",
                classification_latency_ms=(time.monotonic() - start) * 1000,
            )

    def _map_to_model(self, complexity: int, intent: IntentType) -> str:
        """
        Map complexity score and intent to the optimal model.

        Business logic:
        - Low complexity (1-3): gpt-4o-mini for speed and cost savings
        - Medium complexity (4-7): gpt-4o for balanced performance
        - High complexity (8-10) + code: gpt-4-turbo for deep reasoning
        - High complexity (8-10) + other: gpt-4o for strong reasoning
        """
        if complexity <= self._config.low_threshold:
            return "gpt-4o-mini"
        elif complexity <= self._config.mid_threshold:
            return "gpt-4o"
        else:
            # High complexity
            if intent == IntentType.CODE or intent == IntentType.COMPLIANCE:
                return "gpt-4-turbo"
            return "gpt-4o"

    @staticmethod
    def _map_to_temperature(intent: IntentType) -> float:
        """
        Map intent to an appropriate temperature setting.

        Lower temperature for precision tasks, higher for creative tasks.
        """
        temperature_map = {
            IntentType.GENERAL: 0.7,
            IntentType.CODE: 0.2,         # Precise, deterministic
            IntentType.RESEARCH: 0.5,      # Balanced
            IntentType.CREATIVE: 0.9,      # More randomness
            IntentType.COMPLIANCE: 0.1,    # Very deterministic
            IntentType.CLASSIFICATION: 0.1,
            IntentType.SUMMARIZATION: 0.3,
        }
        return temperature_map.get(intent, 0.7)


# Singleton
_router: Optional[ComplexityRouter] = None


async def get_router() -> ComplexityRouter:
    """Get or create the global router singleton."""
    global _router
    if _router is None:
        _router = ComplexityRouter()
    return _router
