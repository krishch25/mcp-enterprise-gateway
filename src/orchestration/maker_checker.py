"""
Maker-Checker (Adversarial Validation) Loop
=============================================
For high-stakes tasks (code generation, compliance checks, reports):
1. Generator (Maker): gpt-4o writes the code or analysis
2. Auditor (Checker): gpt-4-turbo reviews against strict rubrics
3. Loop: If the Auditor fails the output, it sends structured feedback
   to the Generator. This loops internally until the Auditor passes it.
4. Claude only receives the compliant, validated output.

This ensures enterprise-grade quality for critical deliverables.
"""

import json
import logging
from typing import Dict, Any, List, Optional

from src.config import get_config
from src.client.resilient_azure_client import ResilientAzureClient
from src.orchestration.state import MakerCheckerState

logger = logging.getLogger("ey_mcp.maker_checker")


# System prompts for Maker and Checker roles
MAKER_SYSTEM_PROMPT = """You are an expert {task_type} specialist working in an enterprise environment (EY - Ernst & Young).

Your task is to produce high-quality, compliant, and production-ready output based on the given prompt.

Requirements:
- Follow all enterprise standards and best practices
- Be thorough, precise, and well-structured
- Include appropriate documentation and explanations
- Consider edge cases and potential issues

{rubric_section}

{previous_feedback}"""

CHECKER_SYSTEM_PROMPT = """You are a strict quality auditor for enterprise {task_type} outputs at EY (Ernst & Young).

Your job is to rigorously review the following output against these quality criteria:

{rubric_section}

You must respond with ONLY a JSON object (no markdown, no extra text):
{{
  "passed": <true or false>,
  "score": <float 0.0 to 1.0>,
  "issues": ["<issue 1>", "<issue 2>", ...],
  "feedback": "<specific, actionable feedback for the generator to fix ALL issues>",
  "strengths": ["<strength 1>", ...]
}}

Scoring guidelines:
- 0.0-0.4: Major issues, clearly failed
- 0.5-0.6: Notable issues, needs improvement
- 0.7-0.8: Minor issues, borderline pass
- 0.9-1.0: Excellent, fully compliant

Be strict. Only pass outputs that are truly production-ready for an enterprise environment.

OUTPUT TO AUDIT:
---
{output_to_audit}
---"""

# Default rubrics by task type
DEFAULT_RUBRICS = {
    "code": [
        "Code is syntactically correct and will execute without errors",
        "Follows language-specific best practices and design patterns",
        "Includes proper error handling and edge case coverage",
        "Has adequate documentation and inline comments",
        "No hardcoded secrets, credentials, or sensitive data",
        "Variable and function names are clear and descriptive",
        "Follows DRY (Don't Repeat Yourself) principle",
        "Considers security vulnerabilities (injection, XSS, etc.)",
    ],
    "compliance": [
        "Accurately references applicable regulations and standards",
        "All claims are factually correct and verifiable",
        "Recommendations are specific and actionable",
        "Risk assessments are thorough and balanced",
        "No conflicting or contradictory statements",
        "Follows EY professional standards and methodology",
        "Considers both current and emerging regulatory requirements",
    ],
    "report": [
        "Structure is logical and follows enterprise report format",
        "Executive summary accurately reflects detailed findings",
        "Data and statistics are accurate and properly cited",
        "Conclusions are supported by presented evidence",
        "Recommendations are prioritized and actionable",
        "Professional tone and language throughout",
        "No grammatical errors or inconsistencies",
    ],
}


class MakerCheckerLoop:
    """
    Adversarial Maker-Checker validation loop.

    The Generator produces output, the Auditor reviews it against
    a strict rubric, and if the audit fails, structured feedback
    is fed back to the Generator for improvement. This continues
    until the audit passes or max iterations are reached.
    """

    def __init__(self):
        self._config = get_config().maker_checker
        self._client: Optional[ResilientAzureClient] = None

    async def initialize(self, client: ResilientAzureClient) -> None:
        """Initialize with the ResilientAzureClient."""
        self._client = client
        logger.info(
            "Maker-Checker initialized | generator=%s | auditor=%s | max_iter=%d",
            self._config.generator_model,
            self._config.auditor_model,
            self._config.max_iterations,
        )

    async def run(
        self,
        prompt: str,
        task_type: str = "code",
        generator_model: Optional[str] = None,
        auditor_model: Optional[str] = None,
        max_iterations: Optional[int] = None,
        rubric: Optional[List[str]] = None,
        pass_threshold: float = 0.7,
    ) -> MakerCheckerState:
        """
        Execute the Maker-Checker validation loop.

        Args:
            prompt: The task prompt for the generator.
            task_type: Type of task ("code", "compliance", "report").
            generator_model: Override generator model.
            auditor_model: Override auditor model.
            max_iterations: Override max iterations.
            rubric: Custom audit rubric criteria.
            pass_threshold: Minimum score to pass audit (0.0-1.0).

        Returns:
            MakerCheckerState with validated output.
        """
        if not self._config.enabled:
            logger.info("Maker-Checker disabled, generating without validation")
            return await self._generate_only(prompt, task_type, generator_model)

        gen_model = generator_model or self._config.generator_model
        aud_model = auditor_model or self._config.auditor_model
        max_iter = max_iterations or self._config.max_iterations

        # Build rubric
        audit_rubric = rubric or DEFAULT_RUBRICS.get(task_type, DEFAULT_RUBRICS["code"])

        state: MakerCheckerState = {
            "prompt": prompt,
            "task_type": task_type,
            "generator_model": gen_model,
            "generator_output": "",
            "auditor_model": aud_model,
            "auditor_feedback": "",
            "audit_passed": False,
            "audit_score": 0.0,
            "iteration": 0,
            "max_iterations": max_iter,
            "compliance_rubric": audit_rubric,
            "final_output": "",
            "audit_report": "",
            "total_tokens_used": 0,
            "total_cost_usd": 0.0,
            "error": None,
        }

        rubric_text = "\n".join(f"- {r}" for r in audit_rubric)

        for iteration in range(1, max_iter + 1):
            state["iteration"] = iteration
            logger.info(
                "Maker-Checker iteration %d/%d | task=%s",
                iteration, max_iter, task_type,
            )

            # PHASE 1: Generate (Maker)
            previous_feedback = ""
            if state["auditor_feedback"]:
                previous_feedback = (
                    f"PREVIOUS AUDIT FEEDBACK (you MUST address these issues):\n"
                    f"{state['auditor_feedback']}"
                )

            maker_prompt = MAKER_SYSTEM_PROMPT.format(
                task_type=task_type,
                rubric_section=f"QUALITY CRITERIA:\n{rubric_text}",
                previous_feedback=previous_feedback,
            )

            try:
                gen_completion = await self._client.chat_completion(
                    messages=[
                        {"role": "system", "content": maker_prompt},
                        {"role": "user", "content": prompt},
                    ],
                    model=gen_model,
                    temperature=0.3 if iteration > 1 else 0.5,  # More deterministic on retries
                    max_retries=2,
                )

                state["generator_output"] = gen_completion.choices[0].message.content or ""
                state["total_tokens_used"] += gen_completion.usage.total_tokens if gen_completion.usage else 0

            except Exception as e:
                logger.error("Generator failed at iteration %d: %s", iteration, e)
                state["error"] = f"Generator error: {str(e)}"
                break

            # PHASE 2: Audit (Checker)
            checker_prompt = CHECKER_SYSTEM_PROMPT.format(
                task_type=task_type,
                rubric_section=rubric_text,
                output_to_audit=state["generator_output"],
            )

            try:
                aud_completion = await self._client.chat_completion(
                    messages=[
                        {"role": "system", "content": "You are a strict quality auditor. Respond with ONLY valid JSON."},
                        {"role": "user", "content": checker_prompt},
                    ],
                    model=aud_model,
                    temperature=0.1,  # Very deterministic for auditing
                    max_retries=2,
                )

                audit_raw = aud_completion.choices[0].message.content or ""
                state["total_tokens_used"] += aud_completion.usage.total_tokens if aud_completion.usage else 0

                # Parse audit result
                audit_result = self._parse_audit_result(audit_raw)
                state["audit_score"] = audit_result.get("score", 0.0)
                state["audit_passed"] = audit_result.get("passed", False) and state["audit_score"] >= pass_threshold
                state["auditor_feedback"] = audit_result.get("feedback", "")

                # Build audit report
                issues = audit_result.get("issues", [])
                strengths = audit_result.get("strengths", [])
                state["audit_report"] = (
                    f"Audit Iteration {iteration} | Score: {state['audit_score']:.2f} | "
                    f"{'PASSED' if state['audit_passed'] else 'FAILED'}\n"
                    f"Issues: {len(issues)}\n"
                    f"Strengths: {len(strengths)}\n"
                    f"Feedback: {state['auditor_feedback']}"
                )

                logger.info(
                    "Audit result | iteration=%d | score=%.2f | passed=%s | issues=%d",
                    iteration,
                    state["audit_score"],
                    state["audit_passed"],
                    len(issues),
                )

                if state["audit_passed"]:
                    state["final_output"] = state["generator_output"]
                    logger.info("Maker-Checker PASSED at iteration %d", iteration)
                    break

                # If not passed, loop continues with feedback

            except Exception as e:
                logger.error("Auditor failed at iteration %d: %s", iteration, e)
                state["error"] = f"Auditor error: {str(e)}"
                # Still use the generator output as fallback
                state["final_output"] = state["generator_output"]
                break

        # If we exhausted iterations without passing
        if not state["audit_passed"] and not state["final_output"]:
            state["final_output"] = state["generator_output"]
            state["error"] = (
                f"Maker-Checker did not pass after {max_iter} iterations. "
                f"Last score: {state['audit_score']:.2f}"
            )
            logger.warning(
                "Maker-Checker exhausted iterations | last_score=%.2f",
                state["audit_score"],
            )

        return state

    async def _generate_only(
        self,
        prompt: str,
        task_type: str,
        model: Optional[str] = None,
    ) -> MakerCheckerState:
        """Fallback: generate without checker validation."""
        gen_model = model or self._config.generator_model
        rubric = DEFAULT_RUBRICS.get(task_type, DEFAULT_RUBRICS["code"])
        rubric_text = "\n".join(f"- {r}" for r in rubric)

        completion = await self._client.chat_completion(
            messages=[
                {
                    "role": "system",
                    "content": f"You are an expert {task_type} specialist. Follow these quality criteria:\n{rubric_text}",
                },
                {"role": "user", "content": prompt},
            ],
            model=gen_model,
            temperature=0.5,
        )

        return {
            "prompt": prompt,
            "task_type": task_type,
            "generator_model": gen_model,
            "generator_output": completion.choices[0].message.content or "",
            "auditor_model": "",
            "auditor_feedback": "",
            "audit_passed": True,  # No audit = auto-pass
            "audit_score": 1.0,
            "iteration": 1,
            "max_iterations": 1,
            "compliance_rubric": rubric,
            "final_output": completion.choices[0].message.content or "",
            "audit_report": "No audit performed (Maker-Checker disabled)",
            "total_tokens_used": completion.usage.total_tokens if completion.usage else 0,
            "total_cost_usd": 0.0,
            "error": None,
        }

    @staticmethod
    def _parse_audit_result(raw: str) -> Dict[str, Any]:
        """Parse the JSON audit result from the checker."""
        # Try to extract JSON from the response
        # Handle potential markdown code block wrapping
        cleaned = raw.strip()
        if cleaned.startswith("```"):
            lines = cleaned.split("\n")
            # Remove first and last lines (code block markers)
            cleaned = "\n".join(lines[1:-1] if lines[-1].strip() == "```" else lines[1:])

        try:
            return json.loads(cleaned)
        except json.JSONDecodeError:
            # Attempt to find JSON object in the response
            import re
            json_match = re.search(r'\{[^{}]*\}', cleaned, re.DOTALL)
            if json_match:
                try:
                    return json.loads(json_match.group())
                except json.JSONDecodeError:
                    pass

            logger.warning("Failed to parse audit result as JSON: %s", raw[:200])
            return {
                "passed": False,
                "score": 0.0,
                "issues": ["Failed to parse audit result"],
                "feedback": "The audit system could not parse the response. Please regenerate.",
                "strengths": [],
            }


# Singleton
_maker_checker: Optional[MakerCheckerLoop] = None


async def get_maker_checker() -> MakerCheckerLoop:
    """Get or create the global Maker-Checker singleton."""
    global _maker_checker
    if _maker_checker is None:
        _maker_checker = MakerCheckerLoop()
    return _maker_checker
