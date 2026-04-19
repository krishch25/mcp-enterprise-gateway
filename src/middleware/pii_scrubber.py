"""
PII Scrubber — Microsoft Presidio Integration
===============================================
Detects and redacts Personally Identifiable Information (PII)
from prompts before they reach the Azure OpenAI API.

Supported entities: PERSON, EMAIL_ADDRESS, PHONE_NUMBER,
US_SSN, CREDIT_CARD, IBAN_CODE, US_PASSPORT, LOCATION

The scrubber operates as a middleware layer, transforming prompts
before they are sent to the API and optionally restoring placeholders
in the final response.
"""

import re
import logging
from typing import Optional, Dict, List, Tuple

from src.config import get_config

logger = logging.getLogger("ey_mcp.pii")


class PIIScrubber:
    """
    PII detection and redaction middleware using Microsoft Presidio.

    Falls back to regex-based detection if Presidio is not installed,
    providing a safety net even without the full Presidio stack.
    """

    def __init__(self):
        self._config = get_config().pii_scrubber
        self._analyzer = None
        self._anonymizer = None
        self._presidio_available = False
        self._placeholder_map: Dict[str, str] = {}
        self._counter = 0

    async def initialize(self) -> None:
        """
        Initialize the PII scrubber.

        Attempts to load Microsoft Presidio. If not available,
        falls back to regex-based detection.
        """
        if not self._config.enabled:
            logger.info("PII scrubber is DISABLED by configuration.")
            return

        try:
            from presidio_analyzer import AnalyzerEngine
            from presidio_anonymizer import AnonymizerEngine

            self._analyzer = AnalyzerEngine()
            self._anonymizer = AnonymizerEngine()
            self._presidio_available = True
            logger.info(
                "PII scrubber initialized with Presidio (entities: %s)",
                self._config.entities,
            )
        except ImportError:
            logger.warning(
                "Microsoft Presidio not installed. Falling back to regex-based PII detection. "
                "Install with: pip install presidio-analyzer presidio-anonymizer"
            )
            self._presidio_available = False

    def scrub(self, text: str) -> Tuple[str, Dict[str, str]]:
        """
        Detect and redact PII from text.

        Args:
            text: The input text that may contain PII.

        Returns:
            Tuple of (scrubbed_text, placeholder_map) where placeholder_map
            can be used to restore original values if needed.
        """
        if not self._config.enabled:
            return text, {}

        self._placeholder_map = {}
        self._counter = 0

        if self._presidio_available:
            return self._scrub_with_presidio(text)
        else:
            return self._scrub_with_regex(text)

    def _scrub_with_presidio(self, text: str) -> Tuple[str, Dict[str, str]]:
        """Use Presidio for high-accuracy PII detection and redaction."""
        try:
            results = self._analyzer.analyze(
                text=text,
                entities=self._config.entities,
                language="en",
            )

            if not results:
                logger.debug("No PII detected (Presidio)")
                return text, {}

            # Build a map of detected PII with placeholders
            anonymized_result = self._anonymizer.anonymize(
                text=text,
                analyzer_results=results,
            )

            scrubbed_text = anonymized_result.text

            # Build placeholder map from detected entities
            for result in sorted(results, key=lambda r: r.start):
                original_value = text[result.start:result.end]
                entity_type = result.entity_type
                self._counter += 1
                placeholder = f"<{entity_type}_{self._counter}>"
                self._placeholder_map[placeholder] = original_value

            pii_types = set(r.entity_type for r in results)
            logger.info(
                "PII detected and redacted (Presidio) | types=%s | count=%d",
                pii_types,
                len(results),
            )

            return scrubbed_text, self._placeholder_map

        except Exception as e:
            logger.warning("Presidio scrubbing failed, falling back to regex: %s", e)
            return self._scrub_with_regex(text)

    def _scrub_with_regex(self, text: str) -> Tuple[str, Dict[str, str]]:
        """
        Fallback regex-based PII detection.

        Covers common PII patterns:
        - Email addresses
        - Phone numbers (US/International)
        - Social Security Numbers
        - Credit card numbers
        - IP addresses
        """
        patterns = {
            "EMAIL_ADDRESS": r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b',
            "PHONE_NUMBER": r'\b(?:\+?1[-.\s]?)?\(?[0-9]{3}\)?[-.\s]?[0-9]{3}[-.\s]?[0-9]{4}\b',
            "US_SSN": r'\b\d{3}[-\s]?\d{2}[-\s]?\d{4}\b',
            "CREDIT_CARD": r'\b(?:\d{4}[-\s]?){3}\d{4}\b',
            "IP_ADDRESS": r'\b(?:\d{1,3}\.){3}\d{1,3}\b',
        }

        scrubbed = text
        total_detected = 0

        for entity_type, pattern in patterns.items():
            matches = list(re.finditer(pattern, scrubbed, re.IGNORECASE))
            for match in reversed(matches):  # Reverse to preserve positions
                original = match.group()
                self._counter += 1
                placeholder = f"<{entity_type}_{self._counter}>"
                self._placeholder_map[placeholder] = original
                scrubbed = scrubbed[:match.start()] + placeholder + scrubbed[match.end():]
                total_detected += 1

        if total_detected > 0:
            logger.info("PII detected and redacted (Regex) | count=%d", total_detected)
        else:
            logger.debug("No PII detected (Regex)")

        return scrubbed, self._placeholder_map

    def restore(self, text: str, placeholder_map: Dict[str, str]) -> str:
        """
        Restore original PII values from placeholders.

        This is typically used on the AI response to replace
        placeholders with actual values before returning to the user.

        WARNING: Only use this if the response is going to an
        authorized user who should see the PII. Never restore
        PII in logged/audited outputs.
        """
        if not placeholder_map:
            return text

        restored = text
        for placeholder, original in placeholder_map.items():
            restored = restored.replace(placeholder, original)

        return restored

    def scrub_messages(
        self,
        messages: List[Dict[str, str]],
    ) -> Tuple[List[Dict[str, str]], Dict[str, str]]:
        """
        Scrub PII from a list of chat messages.

        Args:
            messages: List of message dicts with 'role' and 'content'.

        Returns:
            Tuple of (scrubbed_messages, combined_placeholder_map).
        """
        if not self._config.enabled:
            return messages, {}

        combined_map: Dict[str, str] = {}
        scrubbed_messages = []

        for msg in messages:
            content = msg.get("content", "")
            if content and msg.get("role") != "system":
                scrubbed_content, msg_map = self.scrub(content)
                combined_map.update(msg_map)
                scrubbed_messages.append({**msg, "content": scrubbed_content})
            else:
                scrubbed_messages.append(msg)

        return scrubbed_messages, combined_map


# Singleton
_scrubber: Optional[PIIScrubber] = None


async def get_scrubber() -> PIIScrubber:
    """Get or create the global PII scrubber singleton."""
    global _scrubber
    if _scrubber is None:
        _scrubber = PIIScrubber()
    return _scrubber
