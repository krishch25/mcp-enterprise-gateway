"""
Internal Tool Registry
======================
Registers internal tools that the agentic loop can call.
These tools are NOT exposed to the MCP Host — they run server-side.

Available tools:
- ey_database_query: Execute read-only SQL queries against EY databases
- ey_api_fetch: Fetch data from internal EY APIs
- ey_web_search: Search the web for information
- ey_knowledge_lookup: Query the EY knowledge base
- ey_calculator: Perform precise mathematical calculations
"""

import json
import logging
from typing import Dict, Any, List, Optional, Callable
from dataclasses import dataclass

logger = logging.getLogger("ey_mcp.tools")


@dataclass
class InternalTool:
    """Represents an internal tool that the agent can invoke."""
    name: str
    description: str
    func: Callable
    schema: Dict[str, Any]
    category: str  # "database", "api", "search", "utility"
    requires_auth: bool = False


class InternalToolRegistry:
    """
    Registry of internal tools available to the agentic loop.

    These tools run server-side and are not exposed to MCP clients.
    They allow the inner agent to fetch data, query databases,
    and perform computations autonomously.
    """

    def __init__(self):
        self._tools: Dict[str, InternalTool] = {}
        self._setup_default_tools()

    def _setup_default_tools(self) -> None:
        """Register the default set of internal tools."""

        # 1. Database Query Tool
        self.register(InternalTool(
            name="ey_database_query",
            description="Execute a read-only SQL query against the EY data warehouse. "
                        "Only SELECT statements are permitted. Results are limited to 1000 rows.",
            func=self._execute_database_query,
            schema={
                "type": "function",
                "function": {
                    "name": "ey_database_query",
                    "description": "Execute a read-only SQL query against the EY data warehouse.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "sql": {
                                "type": "string",
                                "description": "The SQL SELECT query to execute. Only SELECT statements are allowed.",
                            },
                            "database": {
                                "type": "string",
                                "description": "Target database name (default: 'ey_warehouse')",
                                "default": "ey_warehouse",
                            },
                        },
                        "required": ["sql"],
                    },
                },
            },
            category="database",
            requires_auth=True,
        ))

        # 2. Internal API Fetch Tool
        self.register(InternalTool(
            name="ey_api_fetch",
            description="Fetch data from an internal EY API endpoint. "
                        "Supports RESTful GET requests with authentication.",
            func=self._execute_api_fetch,
            schema={
                "type": "function",
                "function": {
                    "name": "ey_api_fetch",
                    "description": "Fetch data from an internal EY API endpoint.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "endpoint": {
                                "type": "string",
                                "description": "The API endpoint path (e.g., '/api/v1/clients/search')",
                            },
                            "method": {
                                "type": "string",
                                "description": "HTTP method (GET or POST)",
                                "enum": ["GET", "POST"],
                                "default": "GET",
                            },
                            "params": {
                                "type": "object",
                                "description": "Query parameters or POST body",
                                "default": {},
                            },
                        },
                        "required": ["endpoint"],
                    },
                },
            },
            category="api",
            requires_auth=True,
        ))

        # 3. Web Search Tool
        self.register(InternalTool(
            name="ey_web_search",
            description="Search the web for current information. "
                        "Returns a list of relevant results with snippets.",
            func=self._execute_web_search,
            schema={
                "type": "function",
                "function": {
                    "name": "ey_web_search",
                    "description": "Search the web for current information.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {
                                "type": "string",
                                "description": "The search query",
                            },
                            "num_results": {
                                "type": "integer",
                                "description": "Number of results to return (default: 5)",
                                "default": 5,
                            },
                        },
                        "required": ["query"],
                    },
                },
            },
            category="search",
        ))

        # 4. Knowledge Base Lookup
        self.register(InternalTool(
            name="ey_knowledge_lookup",
            description="Search the EY internal knowledge base for policies, procedures, "
                        "methodologies, and best practices.",
            func=self._execute_knowledge_lookup,
            schema={
                "type": "function",
                "function": {
                    "name": "ey_knowledge_lookup",
                    "description": "Search the EY internal knowledge base.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {
                                "type": "string",
                                "description": "The search query for knowledge base lookup",
                            },
                            "category": {
                                "type": "string",
                                "description": "Knowledge category filter (e.g., 'tax', 'audit', 'consulting')",
                                "default": "all",
                            },
                        },
                        "required": ["query"],
                    },
                },
            },
            category="search",
        ))

        # 5. Calculator Tool
        self.register(InternalTool(
            name="ey_calculator",
            description="Perform precise mathematical calculations. "
                        "Supports arithmetic, financial functions, and statistical operations.",
            func=self._execute_calculator,
            schema={
                "type": "function",
                "function": {
                    "name": "ey_calculator",
                    "description": "Perform precise mathematical calculations.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "expression": {
                                "type": "string",
                                "description": "The mathematical expression to evaluate (e.g., '2**10 + sqrt(144)')",
                            },
                        },
                        "required": ["expression"],
                    },
                },
            },
            category="utility",
        ))

        # 6. Document Summarizer Tool
        self.register(InternalTool(
            name="ey_document_summarizer",
            description="Summarize a long document or text. "
                        "Returns a concise summary preserving key facts and data points.",
            func=self._execute_document_summarizer,
            schema={
                "type": "function",
                "function": {
                    "name": "ey_document_summarizer",
                    "description": "Summarize a long document or text.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "text": {
                                "type": "string",
                                "description": "The text to summarize",
                            },
                            "max_length": {
                                "type": "integer",
                                "description": "Maximum summary length in words (default: 200)",
                                "default": 200,
                            },
                        },
                        "required": ["text"],
                    },
                },
            },
            category="utility",
        ))

    def register(self, tool: InternalTool) -> None:
        """Register a new internal tool."""
        self._tools[tool.name] = tool
        logger.debug("Registered internal tool: %s (%s)", tool.name, tool.category)

    def get_tool(self, name: str) -> Optional[InternalTool]:
        """Get a tool by name."""
        return self._tools.get(name)

    def get_all_tools(self) -> Dict[str, InternalTool]:
        """Get all registered tools."""
        return self._tools

    def get_tool_schemas(self, categories: Optional[List[str]] = None) -> List[Dict[str, Any]]:
        """
        Get OpenAI function calling schemas for tools.

        Args:
            categories: Optional filter by tool category.

        Returns:
            List of tool schemas in OpenAI function calling format.
        """
        schemas = []
        for tool in self._tools.values():
            if categories and tool.category not in categories:
                continue
            schemas.append(tool.schema)
        return schemas

    def get_tool_functions(self) -> Dict[str, Callable]:
        """Get a mapping of tool names to their callable functions."""
        return {name: tool.func for name, tool in self._tools.items()}

    def list_tools(self) -> List[Dict[str, Any]]:
        """List all available tools with their metadata."""
        return [
            {
                "name": tool.name,
                "description": tool.description,
                "category": tool.category,
                "requires_auth": tool.requires_auth,
            }
            for tool in self._tools.values()
        ]

    # ─── Tool Implementations ─────────────────────────────────────────

    async def _execute_database_query(self, sql: str, database: str = "ey_warehouse") -> Dict[str, Any]:
        """
        Execute a read-only SQL query.

        SECURITY: Only SELECT statements are permitted.
        Results are limited to 1000 rows.
        """
        # Validate that it's a SELECT query
        normalized = sql.strip().upper()
        if not normalized.startswith("SELECT"):
            return {
                "error": "Only SELECT queries are permitted for security reasons.",
                "sql": sql,
            }

        # Check for dangerous patterns
        dangerous_patterns = ["DROP", "DELETE", "INSERT", "UPDATE", "ALTER", "TRUNCATE", "EXEC", "EXECUTE"]
        for pattern in dangerous_patterns:
            if pattern in normalized:
                return {
                    "error": f"Query contains prohibited keyword: {pattern}",
                    "sql": sql,
                }

        # In production, this would connect to the actual database
        # For now, return a placeholder response
        logger.info("Database query executed | database=%s | sql_len=%d", database, len(sql))
        return {
            "status": "success",
            "database": database,
            "row_count": 0,
            "columns": [],
            "rows": [],
            "message": "Database query executed (placeholder - connect to actual DB in production)",
            "sql_preview": sql[:200],
        }

    async def _execute_api_fetch(
        self,
        endpoint: str,
        method: str = "GET",
        params: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Fetch data from an internal EY API endpoint.

        In production, this would make authenticated HTTP requests
        to internal EY APIs using service principal credentials.
        """
        logger.info("API fetch | method=%s | endpoint=%s", method, endpoint)

        # Validate endpoint
        if not endpoint.startswith("/"):
            endpoint = f"/{endpoint}"

        # In production, this would use aiohttp/httpx with auth
        return {
            "status": "success",
            "endpoint": endpoint,
            "method": method,
            "data": {},
            "message": "API fetch executed (placeholder - connect to actual EY APIs in production)",
        }

    async def _execute_web_search(self, query: str, num_results: int = 5) -> Dict[str, Any]:
        """
        Search the web for current information.

        In production, this could use Bing Search API, Google Custom Search,
        or any enterprise-approved search provider.
        """
        logger.info("Web search | query='%s' | num=%d", query[:100], num_results)

        # In production, this would call a real search API
        return {
            "status": "success",
            "query": query,
            "results": [],
            "total_found": 0,
            "message": "Web search executed (placeholder - connect to search API in production)",
        }

    async def _execute_knowledge_lookup(
        self,
        query: str,
        category: str = "all",
    ) -> Dict[str, Any]:
        """
        Search the EY internal knowledge base.

        In production, this would query a vector store (Azure AI Search,
        Pinecone, or Weaviate) containing EY policies and procedures.
        """
        logger.info("Knowledge lookup | query='%s' | category=%s", query[:100], category)

        # In production, this would perform RAG against the knowledge base
        return {
            "status": "success",
            "query": query,
            "category": category,
            "results": [],
            "total_found": 0,
            "message": "Knowledge lookup executed (placeholder - connect to EY knowledge base in production)",
        }

    async def _execute_calculator(self, expression: str) -> Dict[str, Any]:
        """
        Perform a precise mathematical calculation.

        Uses Python's eval() in a restricted namespace for safety.
        """
        logger.info("Calculator | expression='%s'", expression[:100])

        # Restricted namespace for safe evaluation
        import math
        safe_namespace = {
            "abs": abs, "round": round, "min": min, "max": max,
            "sum": sum, "len": len, "pow": pow,
            "sqrt": math.sqrt, "log": math.log, "log10": math.log10,
            "sin": math.sin, "cos": math.cos, "tan": math.tan,
            "pi": math.pi, "e": math.e,
            "ceil": math.ceil, "floor": math.floor,
            "factorial": math.factorial,
        }

        try:
            # Validate expression for safety
            forbidden = ["import", "exec", "eval", "open", "__", "class", "def", "lambda"]
            if any(fw in expression for fw in forbidden):
                return {"error": f"Expression contains forbidden keyword", "expression": expression}

            result = eval(expression, {"__builtins__": {}}, safe_namespace)
            return {
                "status": "success",
                "expression": expression,
                "result": result,
            }
        except Exception as e:
            return {
                "error": f"Calculation error: {str(e)}",
                "expression": expression,
            }

    async def _execute_document_summarizer(
        self,
        text: str,
        max_length: int = 200,
    ) -> Dict[str, Any]:
        """
        Summarize a document.

        In production, this would use an LLM call for intelligent
        summarization. For now, it uses simple truncation.
        """
        logger.info("Document summarizer | text_len=%d | max_length=%d", len(text), max_length)

        # Simple extractive summarization (first N words)
        words = text.split()
        if len(words) <= max_length:
            summary = text
        else:
            summary = " ".join(words[:max_length]) + "..."

        return {
            "status": "success",
            "original_length": len(text),
            "summary_length": len(summary),
            "summary": summary,
            "compression_ratio": len(summary) / len(text) if text else 0,
        }


# Singleton
_registry: Optional[InternalToolRegistry] = None


def get_tool_registry() -> InternalToolRegistry:
    """Get or create the global tool registry singleton."""
    global _registry
    if _registry is None:
        _registry = InternalToolRegistry()
    return _registry
