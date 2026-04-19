"""
Dynamic Context Window Guardian
================================
Monitors token usage during inner agentic loops and automatically
triggers summarization when the context window approaches capacity.

Key features:
- Real-time token counting via tiktoken
- Auto-summarization at 80% context threshold
- Preserves the most recent messages while compressing history
- Seamless loop continuation after compression
"""

import logging
from typing import List, Dict, Any, Optional, Tuple

from src.config import get_config
from src.client.resilient_azure_client import ResilientAzureClient

logger = logging.getLogger("ey_mcp.guardian")


class ContextGuardian:
    """
    Monitors and protects context windows during agentic loops.

    When an inner agent loop accumulates messages that approach the
    model's context window limit, the Guardian automatically compresses
    the conversation history using a background summarization call,
    allowing the loop to continue without crashing.
    """

    def __init__(self):
        self._config = get_config().context_guardian
        self._client: Optional[ResilientAzureClient] = None

    async def initialize(self, client: ResilientAzureClient) -> None:
        """Initialize with the ResilientAzureClient."""
        self._client = client
        logger.info(
            "Context guardian initialized (enabled=%s, threshold=%.0f%%)",
            self._config.enabled,
            self._config.warning_threshold * 100,
        )

    def count_messages_tokens(
        self,
        messages: List[Dict[str, str]],
        model: str = "gpt-4o",
    ) -> int:
        """
        Count the total tokens in a list of chat messages.

        Uses tiktoken with model-specific encodings, with a fallback
        to the cl100k_base encoding for unknown models.
        """
        return ResilientAzureClient.count_messages_tokens(messages, model)

    def check_context_health(
        self,
        messages: List[Dict[str, str]],
        model: str = "gpt-4o",
        reserved_for_response: int = 2000,
    ) -> Dict[str, Any]:
        """
        Check the health of the current context window.

        Args:
            messages: Current conversation messages.
            model: The model being used (for context window size).
            reserved_for_response: Tokens to reserve for the model's response.

        Returns:
            Health report dict with usage stats and recommendations.
        """
        config = get_config()
        context_window = config.azure.context_windows.get(model, 128_000)
        current_tokens = self.count_messages_tokens(messages, model)
        available = context_window - current_tokens - reserved_for_response
        usage_ratio = current_tokens / context_window

        health = {
            "model": model,
            "context_window": context_window,
            "current_tokens": current_tokens,
            "available_tokens": max(0, available),
            "usage_ratio": usage_ratio,
            "reserved_for_response": reserved_for_response,
            "needs_compression": usage_ratio >= self._config.warning_threshold,
            "compression_urgency": "none",
        }

        if usage_ratio >= 0.95:
            health["compression_urgency"] = "critical"
        elif usage_ratio >= self._config.warning_threshold:
            health["compression_urgency"] = "recommended"

        return health

    async def guard_and_compress(
        self,
        messages: List[Dict[str, str]],
        model: str = "gpt-4o",
        reserved_for_response: int = 2000,
    ) -> List[Dict[str, str]]:
        """
        Check context health and compress if needed.

        This is the main entry point for the Guardian during agentic loops.
        It checks whether the conversation is approaching the context limit
        and, if so, automatically compresses the message history.

        Args:
            messages: Current conversation messages.
            model: The model being used.
            reserved_for_response: Tokens to reserve for response.

        Returns:
            The (possibly compressed) message list.
        """
        if not self._config.enabled:
            return messages

        health = self.check_context_health(messages, model, reserved_for_response)

        if not health["needs_compression"]:
            logger.debug(
                "Context OK | model=%s | usage=%.1f%% | tokens=%d/%d",
                model,
                health["usage_ratio"] * 100,
                health["current_tokens"],
                health["context_window"],
            )
            return messages

        logger.warning(
            "Context GUARDIAN triggered | model=%s | usage=%.1f%% | urgency=%s",
            model,
            health["usage_ratio"] * 100,
            health["compression_urgency"],
        )

        compressed = await self._compress_messages(messages, model)

        # Verify compression was effective
        new_tokens = self.count_messages_tokens(compressed, model)
        new_ratio = new_tokens / health["context_window"]

        logger.info(
            "Compression complete | %d → %d tokens (%.1f%% → %.1f%%)",
            health["current_tokens"],
            new_tokens,
            health["usage_ratio"] * 100,
            new_ratio * 100,
        )

        return compressed

    async def _compress_messages(
        self,
        messages: List[Dict[str, str]],
        model: str = "gpt-4o",
    ) -> List[Dict[str, str]]:
        """
        Compress message history using AI summarization.

        Strategy:
        1. Keep the system message(s) intact (they're critical).
        2. Keep the most recent 4 messages intact (recent context).
        3. Summarize all middle messages into a single compressed message.
        4. Return the compressed message list.
        """
        if len(messages) <= 6:
            # Too few messages to meaningfully compress
            logger.debug("Too few messages to compress (%d), returning as-is", len(messages))
            return messages

        # Separate messages
        system_messages = [m for m in messages if m.get("role") == "system"]
        non_system = [m for m in messages if m.get("role") != "system"]

        # Keep the most recent 4 messages
        recent_count = min(4, len(non_system))
        recent_messages = non_system[-recent_count:]
        older_messages = non_system[:-recent_count]

        if not older_messages:
            return messages

        # Build a summary of older messages
        summary_text = self._format_messages_for_summary(older_messages)

        try:
            # Use the summarization model to compress
            summary = await self._generate_summary(summary_text)
        except Exception as e:
            logger.error("Summary generation failed: %s. Truncating instead.", e)
            # Fallback: simple truncation (keep system + recent only)
            return system_messages + recent_messages

        # Reconstruct the message list
        compressed = []
        compressed.extend(system_messages)
        compressed.append({
            "role": "assistant",
            "content": (
                f"[CONTEXT SUMMARY — Earlier conversation compressed for efficiency]\n\n{summary}"
            ),
        })
        compressed.extend(recent_messages)

        return compressed

    async def _generate_summary(self, conversation_text: str) -> str:
        """
        Generate a compressed summary of the conversation history.

        Uses the configured summarization model (typically gpt-4o-mini)
        for cost-efficient compression.
        """
        if self._client is None:
            raise RuntimeError("ContextGuardian not initialized with a client")

        summary_prompt = (
            "You are a conversation compression assistant. Your job is to create a "
            "dense, information-rich summary of the following conversation excerpt. "
            "Preserve ALL key facts, decisions, data points, code references, and "
            "conclusions. Remove pleasantries, repetitions, and filler. "
            "The summary must be detailed enough that a future AI can continue "
            "the conversation seamlessly.\n\n"
            "CONVERSATION TO SUMMARIZE:\n---\n"
            f"{conversation_text}\n---\n\n"
            "COMPRESSED SUMMARY:"
        )

        completion = await self._client.chat_completion(
            messages=[
                {"role": "system", "content": "You compress conversations while preserving all critical information."},
                {"role": "user", "content": summary_prompt},
            ],
            model=self._config.summarization_model,
            temperature=0.1,
            max_tokens=2000,
            max_retries=1,
        )

        return completion.choices[0].message.content.strip()

    @staticmethod
    def _format_messages_for_summary(messages: List[Dict[str, str]]) -> str:
        """Format a list of messages into a readable transcript for summarization."""
        lines = []
        for msg in messages:
            role = msg.get("role", "unknown")
            content = msg.get("content", "")
            # Truncate very long individual messages to avoid overwhelming the summarizer
            if len(content) > 2000:
                content = content[:2000] + "... [TRUNCATED]"
            lines.append(f"[{role.upper()}]: {content}")
        return "\n\n".join(lines)


# Singleton
_guardian: Optional[ContextGuardian] = None


async def get_guardian() -> ContextGuardian:
    """Get or create the global context guardian singleton."""
    global _guardian
    if _guardian is None:
        _guardian = ContextGuardian()
    return _guardian
