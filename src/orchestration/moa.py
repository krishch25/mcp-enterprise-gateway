"""
Mixture of Agents (MoA) Architecture
======================================
Implements the Proposer-Aggregator pattern where multiple instances
of a smaller model propose responses, and a superior model aggregates
the best answer.

Architecture:
1. Fan-out: Send the prompt to 3-4 instances of gpt-4o-mini simultaneously
2. Fan-in: Send all proposer responses to gpt-4-turbo for aggregation
3. Return: The synthesized best answer

Efficiency: Achieves near-GPT-4 quality at a fraction of the cost
and latency by leveraging the collective intelligence of cheaper models.
"""

import asyncio
import logging
from typing import Dict, Any, List, Optional

from src.config import get_config
from src.client.resilient_azure_client import ResilientAzureClient
from src.orchestration.state import MoAState

logger = logging.getLogger("ey_mcp.moa")


# Aggregator system prompt
AGGREGATOR_SYSTEM_PROMPT = """You are an expert response aggregator. You have received multiple AI-generated responses to the same prompt, each from a different instance with slightly different reasoning paths.

Your task is to synthesize the absolute best answer by:
1. Identifying the most accurate and complete information across all responses
2. Resolving any contradictions by favoring the majority view with strongest reasoning
3. Combining unique insights from each response
4. Eliminating any factual errors or hallucinations
5. Producing a single, coherent, comprehensive response

The synthesized response should be strictly better than any individual response.

PROPOSER RESPONSES:
{proposer_responses}

SYNTHESIZED RESPONSE:"""


class MixtureOfAgents:
    """
    Mixture of Agents implementation with async fan-out/fan-in.

    Uses gpt-4o-mini for fast, cheap proposals and gpt-4-turbo
    for high-quality aggregation.
    """

    def __init__(self):
        self._config = get_config().moa
        self._client: Optional[ResilientAzureClient] = None

    async def initialize(self, client: ResilientAzureClient) -> None:
        """Initialize with the ResilientAzureClient."""
        self._client = client
        logger.info(
            "MoA initialized | proposers=%d | proposer_model=%s | aggregator_model=%s",
            self._config.num_proposers,
            self._config.proposer_model,
            self._config.aggregator_model,
        )

    async def run(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        proposer_model: Optional[str] = None,
        aggregator_model: Optional[str] = None,
        num_proposers: Optional[int] = None,
        temperature: float = 0.7,
    ) -> MoAState:
        """
        Execute the Mixture of Agents pattern.

        Args:
            prompt: The user's prompt.
            system_prompt: Optional system prompt for proposers.
            proposer_model: Override proposer model.
            aggregator_model: Override aggregator model.
            num_proposers: Override number of proposers.
            temperature: Temperature for proposers (slight variation for diversity).

        Returns:
            MoAState with the aggregated response.
        """
        if not self._config.enabled:
            logger.info("MoA disabled, falling back to single model call")
            return await self._fallback_single(prompt, system_prompt, aggregator_model)

        p_model = proposer_model or self._config.proposer_model
        a_model = aggregator_model or self._config.aggregator_model
        n_proposers = num_proposers or self._config.num_proposers

        state: MoAState = {
            "prompt": prompt,
            "model": a_model,
            "proposer_model": p_model,
            "num_proposers": n_proposers,
            "proposer_responses": [],
            "aggregator_model": a_model,
            "aggregated_response": "",
            "total_tokens_used": 0,
            "total_cost_usd": 0.0,
            "error": None,
        }

        try:
            # PHASE 1: Fan-out — run proposers in parallel
            logger.info("MoA Phase 1: Fanning out to %d %s instances", n_proposers, p_model)
            proposer_tasks = []
            for i in range(n_proposers):
                # Slightly vary temperature for diversity
                proposer_temp = temperature + (i * 0.05)
                task = self._run_proposer(
                    prompt=prompt,
                    system_prompt=system_prompt,
                    model=p_model,
                    temperature=min(proposer_temp, 1.0),
                    proposer_id=i + 1,
                )
                proposer_tasks.append(task)

            proposer_results = await asyncio.gather(*proposer_tasks, return_exceptions=True)

            # Collect successful proposer responses
            for i, result in enumerate(proposer_results):
                if isinstance(result, Exception):
                    logger.warning("Proposer %d failed: %s", i + 1, result)
                    state["proposer_responses"].append({
                        "proposer_id": i + 1,
                        "response": f"[Proposer failed: {str(result)}]",
                        "tokens": 0,
                    })
                else:
                    state["proposer_responses"].append(result)
                    state["total_tokens_used"] += result.get("tokens", 0)

            logger.info(
                "MoA Phase 1 complete: %d/%d proposers succeeded",
                sum(1 for r in state["proposer_responses"] if not r["response"].startswith("[Proposer failed")),
                n_proposers,
            )

            # PHASE 2: Fan-in — aggregate all proposals
            logger.info("MoA Phase 2: Aggregating with %s", a_model)
            aggregated = await self._run_aggregator(
                prompt=prompt,
                proposer_responses=state["proposer_responses"],
                model=a_model,
            )

            state["aggregated_response"] = aggregated.get("response", "")
            state["total_tokens_used"] += aggregated.get("tokens", 0)

            logger.info(
                "MoA complete | tokens=%d | response_len=%d",
                state["total_tokens_used"],
                len(state["aggregated_response"]),
            )

        except Exception as e:
            logger.error("MoA failed: %s", e)
            state["error"] = str(e)

            # Attempt single-model fallback
            try:
                fallback = await self._fallback_single(prompt, system_prompt, a_model)
                state["aggregated_response"] = fallback.get("aggregated_response", "")
                state["error"] = f"MoA failed, fallback used: {str(e)}"
            except Exception as fallback_err:
                state["error"] = f"MoA and fallback both failed: {str(fallback_err)}"

        return state

    async def _run_proposer(
        self,
        prompt: str,
        system_prompt: Optional[str],
        model: str,
        temperature: float,
        proposer_id: int,
    ) -> Dict[str, Any]:
        """Run a single proposer instance."""
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        completion = await self._client.chat_completion(
            messages=messages,
            model=model,
            temperature=temperature,
            max_retries=2,
        )

        response_text = completion.choices[0].message.content or ""
        tokens = completion.usage.total_tokens if completion.usage else 0

        return {
            "proposer_id": proposer_id,
            "response": response_text,
            "tokens": tokens,
        }

    async def _run_aggregator(
        self,
        prompt: str,
        proposer_responses: List[Dict[str, Any]],
        model: str,
    ) -> Dict[str, Any]:
        """Run the aggregator to synthesize proposer responses."""
        # Format proposer responses for the aggregator
        formatted = ""
        for pr in proposer_responses:
            formatted += f"\n--- Proposer {pr['proposer_id']} ---\n{pr['response']}\n"

        aggregator_prompt = AGGREGATOR_SYSTEM_PROMPT.format(
            proposer_responses=formatted
        )

        completion = await self._client.chat_completion(
            messages=[
                {"role": "system", "content": "You are an expert response aggregator."},
                {"role": "user", "content": aggregator_prompt},
            ],
            model=model,
            temperature=0.3,  # Lower temperature for precise aggregation
            max_retries=2,
        )

        response_text = completion.choices[0].message.content or ""
        tokens = completion.usage.total_tokens if completion.usage else 0

        return {
            "response": response_text,
            "tokens": tokens,
        }

    async def _fallback_single(
        self,
        prompt: str,
        system_prompt: Optional[str],
        model: Optional[str] = None,
    ) -> MoAState:
        """Fallback to a single model call if MoA is disabled or fails."""
        a_model = model or self._config.aggregator_model

        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        completion = await self._client.chat_completion(
            messages=messages,
            model=a_model,
            temperature=0.7,
        )

        return {
            "prompt": prompt,
            "model": a_model,
            "proposer_model": "",
            "num_proposers": 0,
            "proposer_responses": [],
            "aggregator_model": a_model,
            "aggregated_response": completion.choices[0].message.content or "",
            "total_tokens_used": completion.usage.total_tokens if completion.usage else 0,
            "total_cost_usd": 0.0,
            "error": None,
        }


# Singleton
_moa: Optional[MixtureOfAgents] = None


async def get_moa() -> MixtureOfAgents:
    """Get or create the global MoA singleton."""
    global _moa
    if _moa is None:
        _moa = MixtureOfAgents()
    return _moa
