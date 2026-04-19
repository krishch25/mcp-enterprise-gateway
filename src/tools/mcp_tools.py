"""
High-Level MCP Tools (FastMCP Interface Layer)
=================================================
These are the tools exposed to MCP clients (Claude Desktop, VS Code, etc.).

Design principle: Hide ALL internal complexity. Users do NOT specify
model names, temperatures, or orchestration parameters. They simply
describe WHAT they want (e.g., "research", "code", "report") and
the server handles the HOW internally.

Available MCP Tools:
1. ey_chat — Simple chat with auto-routing
2. initiate_deep_research — Multi-step research with agent loop
3. draft_and_audit_report — Maker-Checker validated report generation
4. generate_code — Code generation with compliance audit
5. analyze_document — Document analysis with vision support
6. check_compliance — Compliance check against EY rubrics
7. get_server_status — Server health, stats, and available models

Available MCP Resources:
1. ey://models — List available Azure OpenAI deployments
2. ey://knowledge-base — EY knowledge base access
3. ey://server-status — Live server metrics
"""

import json
import logging
from typing import Optional, Dict, Any, List

from mcp.server.fastmcp import FastMCP

from src.config import get_config
from src.client.resilient_azure_client import get_client, ContentFilterError
from src.middleware.semantic_cache import get_cache
from src.middleware.complexity_router import get_router
from src.middleware.context_guardian import get_guardian
from src.middleware.pii_scrubber import get_scrubber
from src.orchestration.agent_loop import get_agent_loop
from src.orchestration.moa import get_moa
from src.orchestration.maker_checker import get_maker_checker
from src.tools.internal_tools import get_tool_registry
from src.observability.tracing import get_telemetry

logger = logging.getLogger("ey_mcp.tools")

# ─── FastMCP Server Instance ─────────────────────────────────────────

mcp = FastMCP(
    "ey-agentic-gateway",
    version="1.0.0",
    description=(
        "EY Incubator Advanced MCP Gateway — Enterprise-grade multi-model "
        "agentic server with intelligent routing, Mixture of Agents, "
        "Maker-Checker validation, semantic caching, and PII protection."
    ),
)


# ─── Lifecycle ────────────────────────────────────────────────────────

_initialized = False


async def initialize_server() -> None:
    """Initialize all server components. Called once at startup."""
    global _initialized
    if _initialized:
        return

    logger.info("Initializing EY MCP Gateway components...")

    config = get_config()
    config.validate()

    # Initialize client
    client = await get_client()

    # Initialize middleware
    cache = await get_cache()
    await cache.initialize(embedding_fn=client.create_embedding)

    router = await get_router()
    await router.initialize(client)

    guardian = await get_guardian()
    await guardian.initialize(client)

    scrubber = await get_scrubber()
    await scrubber.initialize()

    # Initialize orchestration
    tool_registry = get_tool_registry()
    agent_loop = await get_agent_loop()
    internal_tool_dicts = {
        name: {"func": tool.func, "schema": tool.schema}
        for name, tool in tool_registry.get_all_tools().items()
    }
    await agent_loop.initialize(client, guardian, internal_tool_dicts)

    moa = await get_moa()
    await moa.initialize(client)

    maker_checker = await get_maker_checker()
    await maker_checker.initialize(client)

    # Initialize observability
    telemetry = await get_telemetry()

    _initialized = True
    logger.info("EY MCP Gateway initialized successfully.")


# ─── MCP Tools ────────────────────────────────────────────────────────

@mcp.tool()
async def ey_chat(
    prompt: str,
    system_prompt: Optional[str] = None,
    use_moa: bool = False,
) -> str:
    """
    Chat with EY AI models. The server automatically selects the optimal model
    based on prompt complexity and intent. Optionally use Mixture of Agents
    for higher-quality responses.

    Args:
        prompt: Your message or question.
        system_prompt: Optional system instructions for the AI.
        use_moa: If true, use Mixture of Agents for enhanced quality (slower but better).
    """
    telemetry = await get_telemetry()

    with telemetry.span("ey_chat", {"prompt_length": len(prompt), "use_moa": use_moa}):
        client = await get_client()
        router = await get_router()
        cache = await get_cache()
        scrubber = await get_scrubber()

        # Step 1: PII scrubbing
        scrubbed_prompt, pii_map = scrubber.scrub(prompt)

        # Step 2: Check semantic cache
        model_hint = None
        if use_moa:
            model_hint = "gpt-4-turbo"

        routing = await router.route(scrubbed_prompt, hint_model=model_hint)
        target_model = routing.recommended_model

        cached = await cache.get(scrubbed_prompt, target_model)
        if cached is not None:
            telemetry.increment_counter("cache_hits")
            telemetry.record_metric("cache_hits", 1, {"model": target_model})
            return scrubber.restore(cached.get("content", ""), pii_map)

        telemetry.increment_counter("cache_misses")

        # Step 3: Execute (MoA or single model)
        if use_moa:
            moa = await get_moa()
            result = await moa.run(
                prompt=scrubbed_prompt,
                system_prompt=system_prompt,
            )
            response = result.get("aggregated_response", "")
        else:
            messages = []
            if system_prompt:
                messages.append({"role": "system", "content": system_prompt})
            messages.append({"role": "user", "content": scrubbed_prompt})

            completion = await client.chat_completion(
                messages=messages,
                model=target_model,
                temperature=routing.recommended_temperature,
            )
            response = completion.choices[0].message.content or ""

        # Step 4: Cache the result
        await cache.set(
            prompt=scrubbed_prompt,
            response={"content": response},
            model=target_model,
        )

        # Step 5: Restore PII and track metrics
        response = scrubber.restore(response, pii_map)
        telemetry.increment_counter("requests_total")
        telemetry.increment_counter("requests_success")

        return response


@mcp.tool()
async def initiate_deep_research(
    topic: str,
    depth: str = "standard",
    focus_areas: Optional[str] = None,
) -> str:
    """
    Conduct deep, multi-step research on a topic using the inner agentic loop.
    The AI will autonomously search, analyze, and synthesize information.

    Args:
        topic: The research topic or question.
        depth: Research depth — "quick" (1-2 steps), "standard" (3-5 steps), or "deep" (5-8 steps).
        focus_areas: Optional comma-separated areas to focus the research on.
    """
    telemetry = await get_telemetry()

    with telemetry.span("initiate_deep_research", {"topic_length": len(topic), "depth": depth}):
        client = await get_client()
        router = await get_router()
        scrubber = await get_scrubber()

        # Scrub PII
        scrubbed_topic, pii_map = scrubber.scrub(topic)

        # Route to a strong model for research
        routing = await router.route(scrubbed_topic)
        model = routing.recommended_model

        # For deep research, always use a strong model
        if depth in ("standard", "deep"):
            model = "gpt-4o"

        # Build the research system prompt
        max_iterations = {"quick": 3, "standard": 6, "deep": 10}.get(depth, 5)

        focus_text = ""
        if focus_areas:
            focus_text = f"\nFocus areas: {focus_areas}"

        system_prompt = (
            "You are an expert research analyst at EY. Conduct thorough research "
            "on the given topic. Use the available tools to search for information, "
            "query databases, and look up knowledge base articles.\n\n"
            "Research methodology:\n"
            "1. Break the topic into key research questions\n"
            "2. Search for relevant information using available tools\n"
            "3. Analyze and cross-reference findings\n"
            "4. Synthesize a comprehensive research report\n\n"
            f"Research depth: {depth} (max {max_iterations} research steps)"
            f"{focus_text}\n\n"
            "Format your final output as a structured research report with:\n"
            "- Executive Summary\n"
            "- Key Findings\n"
            "- Detailed Analysis\n"
            "- Conclusions & Recommendations\n"
            "- Sources & References"
        )

        # Execute via agent loop
        agent_loop = await get_agent_loop()
        result = await agent_loop.run(
            prompt=scrubbed_topic,
            model=model,
            system_prompt=system_prompt,
            max_iterations=max_iterations,
            temperature=0.5,
        )

        # Track metrics
        telemetry.increment_counter("requests_total")
        telemetry.increment_counter("requests_success")
        telemetry.increment_counter("agent_iterations", result.get("total_tokens_used", 0))

        response = result.get("final_response", "Research could not be completed.")
        return scrubber.restore(response, pii_map)


@mcp.tool()
async def draft_and_audit_report(
    prompt: str,
    report_type: str = "report",
    rubric: Optional[str] = None,
) -> str:
    """
    Draft a report and automatically audit it using the Maker-Checker loop.
    The system generates the report, then a separate AI auditor reviews it
    against quality rubrics. The report is only returned after passing audit.

    Args:
        prompt: Description of the report to generate.
        report_type: Type of report — "report", "compliance", or "code".
        rubric: Optional custom audit criteria as JSON array of strings.
    """
    telemetry = await get_telemetry()

    with telemetry.span("draft_and_audit_report", {"report_type": report_type}):
        scrubber = await get_scrubber()

        # Scrub PII
        scrubbed_prompt, pii_map = scrubber.scrub(prompt)

        # Parse custom rubric if provided
        custom_rubric = None
        if rubric:
            try:
                custom_rubric = json.loads(rubric)
                if not isinstance(custom_rubric, list):
                    custom_rubric = None
            except json.JSONDecodeError:
                pass

        # Execute Maker-Checker loop
        maker_checker = await get_maker_checker()
        result = await maker_checker.run(
            prompt=scrubbed_prompt,
            task_type=report_type,
            rubric=custom_rubric,
        )

        # Track metrics
        telemetry.increment_counter("requests_total")
        telemetry.increment_counter("requests_success")
        telemetry.increment_counter("maker_checker_loops", result.get("iteration", 1))

        # Build response with audit metadata
        final_output = result.get("final_output", "Report generation failed.")
        audit_info = (
            f"\n\n---\n*Audit Report: {result.get('audit_report', 'No audit performed')}*"
            f"\n*Audit Score: {result.get('audit_score', 0):.2f}/1.00*"
            f"\n*Iterations: {result.get('iteration', 0)}*"
        )

        response = final_output + audit_info
        return scrubber.restore(response, pii_map)


@mcp.tool()
async def generate_code(
    specification: str,
    language: str = "python",
    framework: Optional[str] = None,
    audit_compliance: bool = True,
) -> str:
    """
    Generate production-ready code with optional compliance auditing.
    Uses the Maker-Checker pattern to ensure code quality, security,
    and best practices before returning.

    Args:
        specification: Detailed description of the code to generate.
        language: Programming language (e.g., python, typescript, java).
        framework: Optional framework (e.g., fastapi, react, spring-boot).
        audit_compliance: If true, run compliance audit on generated code.
    """
    telemetry = await get_telemetry()

    with telemetry.span("generate_code", {"language": language, "audit": audit_compliance}):
        scrubber = await get_scrubber()
        scrubbed_spec, pii_map = scrubber.scrub(specification)

        # Build enhanced prompt
        framework_text = f" using {framework} framework" if framework else ""
        enhanced_prompt = (
            f"Generate {language} code{framework_text} for the following specification:\n\n"
            f"{scrubbed_spec}\n\n"
            f"Requirements:\n"
            f"- Language: {language}\n"
            f"- Follow {language} best practices and conventions\n"
            f"- Include proper error handling\n"
            f"- Add documentation and type hints where applicable\n"
            f"- No hardcoded secrets or credentials\n"
            f"- Consider security best practices"
        )

        if audit_compliance:
            # Use Maker-Checker for code generation
            maker_checker = await get_maker_checker()
            result = await maker_checker.run(
                prompt=enhanced_prompt,
                task_type="code",
            )
            response = result.get("final_output", "Code generation failed.")
            audit_score = result.get("audit_score", 0)
            response += f"\n\n---\n*Code Quality Score: {audit_score:.2f}/1.00*"
        else:
            # Simple generation without audit
            client = await get_client()
            completion = await client.chat_completion(
                messages=[
                    {
                        "role": "system",
                        "content": f"You are an expert {language} developer. Generate clean, production-ready code.",
                    },
                    {"role": "user", "content": enhanced_prompt},
                ],
                model="gpt-4o",
                temperature=0.2,
            )
            response = completion.choices[0].message.content or "Code generation failed."

        telemetry.increment_counter("requests_total")
        telemetry.increment_counter("requests_success")

        return scrubber.restore(response, pii_map)


@mcp.tool()
async def analyze_document(
    document_text: str,
    analysis_type: str = "summary",
    questions: Optional[str] = None,
) -> str:
    """
    Analyze a document with various analysis types. Supports summarization,
    key insight extraction, compliance checking, and Q&A.

    Args:
        document_text: The document content to analyze.
        analysis_type: Type of analysis — "summary", "insights", "compliance", or "qa".
        questions: For "qa" type, the questions to answer (semicolon-separated).
    """
    telemetry = await get_telemetry()

    with telemetry.span("analyze_document", {"analysis_type": analysis_type, "doc_length": len(document_text)}):
        client = await get_client()
        scrubber = await get_scrubber()

        scrubbed_text, pii_map = scrubber.scrub(document_text)

        # Build analysis prompt based on type
        analysis_prompts = {
            "summary": (
                "Provide a comprehensive summary of the following document. "
                "Include key points, conclusions, and any action items.\n\n"
                f"DOCUMENT:\n{scrubbed_text}"
            ),
            "insights": (
                "Extract the top 10 key insights and findings from the following document. "
                "For each insight, explain its significance and potential impact.\n\n"
                f"DOCUMENT:\n{scrubbed_text}"
            ),
            "compliance": (
                "Analyze the following document for compliance considerations. "
                "Identify any potential regulatory issues, risks, or gaps.\n\n"
                f"DOCUMENT:\n{scrubbed_text}"
            ),
            "qa": (
                f"Answer the following questions based on the document:\n{questions}\n\n"
                f"DOCUMENT:\n{scrubbed_text}"
            ),
        }

        prompt = analysis_prompts.get(analysis_type, analysis_prompts["summary"])

        # Route to appropriate model
        router = await get_router()
        routing = await router.route(prompt)
        model = routing.recommended_model

        # For compliance analysis, always use a strong model
        if analysis_type == "compliance":
            model = "gpt-4-turbo"

        completion = await client.chat_completion(
            messages=[
                {
                    "role": "system",
                    "content": f"You are an expert document analyst at EY. Perform a thorough {analysis_type} analysis.",
                },
                {"role": "user", "content": prompt},
            ],
            model=model,
            temperature=0.3,
        )

        response = completion.choices[0].message.content or "Analysis could not be completed."

        telemetry.increment_counter("requests_total")
        telemetry.increment_counter("requests_success")

        return scrubber.restore(response, pii_map)


@mcp.tool()
async def check_compliance(
    content: str,
    compliance_framework: str = "general",
    jurisdiction: Optional[str] = None,
) -> str:
    """
    Check content against compliance frameworks using the Maker-Checker loop.
    An AI auditor reviews the content and provides a detailed compliance report.

    Args:
        content: The content to check for compliance.
        compliance_framework: Framework to check against — "general", "gdpr", "sox", "hipaa", "basel".
        jurisdiction: Optional jurisdiction for region-specific regulations.
    """
    telemetry = await get_telemetry()

    with telemetry.span("check_compliance", {"framework": compliance_framework}):
        scrubber = await get_scrubber()
        scrubbed_content, pii_map = scrubber.scrub(content)

        jurisdiction_text = f" in {jurisdiction}" if jurisdiction else ""

        # Use Maker-Checker with compliance-specific rubric
        compliance_rubric = [
            f"Content is compliant with {compliance_framework.upper()} requirements{jurisdiction_text}",
            "No personally identifiable information is exposed improperly",
            "Data handling practices meet regulatory standards",
            "Risk disclosures are adequate and accurate",
            "All required regulatory references are correct and current",
            "Recommendations are legally sound and defensible",
            "No conflicts of interest are apparent",
            "Documentation meets audit trail requirements",
        ]

        maker_checker = await get_maker_checker()
        result = await maker_checker.run(
            prompt=f"Perform a compliance check on the following content against {compliance_framework.upper()}{jurisdiction_text}:\n\n{scrubbed_content}",
            task_type="compliance",
            rubric=compliance_rubric,
        )

        response = result.get("final_output", "Compliance check could not be completed.")
        response += f"\n\n---\n*Compliance Score: {result.get('audit_score', 0):.2f}/1.00*"

        telemetry.increment_counter("requests_total")
        telemetry.increment_counter("requests_success")

        return scrubber.restore(response, pii_map)


@mcp.tool()
async def get_server_status() -> str:
    """
    Get the current status of the EY MCP Gateway server, including
    available models, cache statistics, token usage, and cost tracking.
    """
    try:
        client = await get_client()
        cache = await get_cache()
        telemetry = await get_telemetry()
        config = get_config()

        # Gather status information
        status = {
            "server": {
                "name": config.server_name,
                "version": config.server_version,
                "status": "operational",
            },
            "models": {
                "available_deployments": client.available_deployments,
                "configured_models": {
                    "gpt-4o": config.azure.deployment_gpt4o,
                    "gpt-4o-mini": config.azure.deployment_gpt4o_mini,
                    "gpt-4-turbo": config.azure.deployment_gpt4_turbo,
                    "gpt-35-turbo": config.azure.deployment_gpt35_turbo,
                },
            },
            "usage": {
                "total_tokens": client.total_token_usage.total_tokens,
                "prompt_tokens": client.total_token_usage.prompt_tokens,
                "completion_tokens": client.total_token_usage.completion_tokens,
                "estimated_cost_usd": round(client.total_cost, 4),
            },
            "cache": await cache.stats(),
            "telemetry": telemetry.get_stats(),
            "features": {
                "semantic_cache": config.redis.enabled,
                "complexity_router": config.router.enabled,
                "maker_checker": config.maker_checker.enabled,
                "mixture_of_agents": config.moa.enabled,
                "context_guardian": config.context_guardian.enabled,
                "pii_scrubber": config.pii_scrubber.enabled,
            },
        }

        return json.dumps(status, indent=2, default=str)
    except Exception as e:
        return json.dumps({"status": "error", "error": str(e)}, indent=2)


# ─── MCP Resources ────────────────────────────────────────────────────

@mcp.resource("ey://models")
async def get_models_resource() -> str:
    """List available Azure OpenAI model deployments."""
    try:
        client = await get_client()
        models = client.available_deployments
        return json.dumps(models, indent=2, default=str)
    except Exception as e:
        return json.dumps({"error": str(e)}, indent=2)


@mcp.resource("ey://server-status")
async def get_status_resource() -> str:
    """Live server metrics and health status."""
    return await get_server_status()


@mcp.resource("ey://knowledge-base")
async def get_knowledge_base_resource() -> str:
    """EY knowledge base categories and available content."""
    knowledge_structure = {
        "categories": [
            {
                "name": "Tax",
                "subcategories": ["Corporate Tax", "Indirect Tax", "International Tax", "Transfer Pricing"],
                "document_count": "12,450+",
            },
            {
                "name": "Audit",
                "subcategories": ["Financial Audit", "IT Audit", "Internal Audit", "Forensic Audit"],
                "document_count": "8,200+",
            },
            {
                "name": "Consulting",
                "subcategories": ["Strategy", "Technology", "People & Organization", "Transactions"],
                "document_count": "15,800+",
            },
            {
                "name": "Risk",
                "subcategories": ["Enterprise Risk", "Financial Risk", "Cybersecurity", "Regulatory"],
                "document_count": "6,300+",
            },
        ],
        "access_note": "Connect to actual EY knowledge base for live document access.",
    }
    return json.dumps(knowledge_structure, indent=2)


# ─── MCP Prompts ──────────────────────────────────────────────────────

@mcp.prompt()
async def ey_research_prompt(topic: str) -> str:
    """Generate a structured research prompt for EY topics."""
    return (
        f"Please conduct a comprehensive research analysis on: {topic}\n\n"
        "Structure your research with:\n"
        "1. Executive Summary\n"
        "2. Current State Analysis\n"
        "3. Key Trends and Developments\n"
        "4. Risk Assessment\n"
        "5. Recommendations\n"
        "6. Supporting Data and References"
    )


@mcp.prompt()
async def ey_code_review_prompt(code: str) -> str:
    """Generate a code review prompt following EY standards."""
    return (
        "Review the following code against EY enterprise standards:\n\n"
        f"```\n{code}\n```\n\n"
        "Check for:\n"
        "1. Security vulnerabilities (OWASP Top 10)\n"
        "2. Code quality and best practices\n"
        "3. Error handling completeness\n"
        "4. Documentation adequacy\n"
        "5. Performance considerations\n"
        "6. Compliance with data protection requirements\n"
        "7. No hardcoded secrets or credentials"
    )
