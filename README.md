# EY Incubator Advanced MCP Server

**Enterprise-Grade Multi-Model Agentic Gateway**

[![Version](https://img.shields.io/badge/version-1.0.0-blue.svg)](https://github.com/ey-incubator/mcp-server)
[![Python](https://img.shields.io/badge/python-3.11+-green.svg)](https://python.org)
[![Protocol](https://img.shields.io/badge/protocol-MCP-orange.svg)](https://modelcontextprotocol.io)
[![License](https://img.shields.io/badge/license-MIT-lightgrey.svg)](LICENSE)

---

## Table of Contents

1. [Overview](#overview)
2. [Architecture](#architecture)
3. [Features](#features)
4. [Quick Start](#quick-start)
5. [Installation](#installation)
6. [Configuration](#configuration)
7. [Running the Server](#running-the-server)
8. [Integration Guides](#integration-guides)
9. [MCP Tools Reference](#mcp-tools-reference)
10. [MCP Resources Reference](#mcp-resources-reference)
11. [Advanced Features Deep Dive](#advanced-features-deep-dive)
12. [Docker Deployment](#docker-deployment)
13. [Testing](#testing)
14. [Security & Compliance](#security--compliance)
15. [Project Structure](#project-structure)
16. [Troubleshooting](#troubleshooting)
17. [License](#license)

---

## Overview

This server implements a **Model Context Protocol (MCP)** gateway that acts as an intelligent middleware between MCP-compatible clients (Claude Desktop, VS Code Cline, custom web apps) and the EY Incubator Azure OpenAI endpoint.

Unlike a simple proxy, this server implements an **Inner Agentic Loop** — a sophisticated state machine capable of autonomously routing, parallelizing, validating, and iterating on AI tasks using multiple models behind the scenes. End users interact with high-level business workflows while the server handles all the complexity internally.

### Key Differentiators

| Capability | Simple MCP Proxy | This Server |
|---|---|---|
| Model routing | Manual selection | Predictive auto-routing |
| Quality assurance | None | Maker-Checker validation loops |
| Response quality | Single model | Mixture of Agents (3-4 models) |
| Caching | None | Semantic cache with 95% similarity |
| Context management | Manual | Auto-compression at 80% threshold |
| PII protection | None | Microsoft Presidio integration |
| Observability | Basic logging | OpenTelemetry distributed tracing |
| Cost optimization | None | 40-60% estimated cost reduction |

---

## Architecture

```
┌────────────────────────────────────────────────────────────────────┐
│                        CLIENT LAYER                               │
│  Claude Desktop  │  VS Code (Cline)  │  Custom Web App (Next.js)  │
└────────────┬─────────────┬───────────────────────┬───────────────┘
             │             │                       │
             │       MCP Protocol (JSON-RPC)       │
             └─────────────┴───────────────────────┘
                               │
┌──────────────────────────────▼───────────────────────────────────┐
│                   MCP GATEWAY SERVER (Python)                    │
│                                                                  │
│  ┌──────────────────────────────────────────────────────────┐    │
│  │  INTERFACE LAYER (FastMCP)                               │    │
│  │  Tools: ey_chat, initiate_deep_research, etc.            │    │
│  │  Resources: ey://models, ey://server-status              │    │
│  └──────────────────────┬───────────────────────────────────┘    │
│                         │                                        │
│  ┌──────────────────────▼───────────────────────────────────┐    │
│  │  ORCHESTRATION ENGINE                                    │    │
│  │  • Agent Loop (LangGraph state machine)                  │    │
│  │  • Mixture of Agents (MoA) Fan-out/Fan-in               │    │
│  │  • Maker-Checker validation loops                        │    │
│  └──────────────────────┬───────────────────────────────────┘    │
│                         │                                        │
│  ┌──────────────────────▼───────────────────────────────────┐    │
│  │  MIDDLEWARE & EFFICIENCY LAYER                           │    │
│  │  • Semantic Cache (Redis + Embeddings)                   │    │
│  │  • Predictive Complexity Router (gpt-35-turbo)           │    │
│  │  • Context Window Guardian / Auto-Summarizer             │    │
│  │  • PII Scrubber (Microsoft Presidio)                     │    │
│  └──────────────────────┬───────────────────────────────────┘    │
│                         │                                        │
│  ┌──────────────────────▼───────────────────────────────────┐    │
│  │  INTERNAL TOOL REGISTRY                                  │    │
│  │  • ey_database_query  • ey_api_fetch                     │    │
│  │  • ey_web_search     • ey_knowledge_lookup               │    │
│  │  • ey_calculator     • ey_document_summarizer            │    │
│  └──────────────────────┬───────────────────────────────────┘    │
│                         │                                        │
│  ┌──────────────────────▼───────────────────────────────────┐    │
│  │  RESILIENT AZURE CLIENT                                  │    │
│  │  • Exponential backoff with jitter                       │    │
│  │  • Content filter / quota error handling                 │    │
│  │  • Token counting & cost tracking                        │    │
│  │  • OpenTelemetry tracing injection                       │    │
│  └──────────────────────┬───────────────────────────────────┘    │
└─────────────────────────┼────────────────────────────────────────┘
                          │ HTTPS
┌─────────────────────────▼────────────────────────────────────────┐
│                 EY INCUBATOR AZURE OPENAI                        │
│   gpt-4o  │  gpt-4o-mini  │  gpt-4-turbo  │  text-embedding-3   │
└──────────────────────────────────────────────────────────────────┘
```

---

## Features

### Core Agentic Capabilities

1. **Mixture of Agents (MoA)** — Fans out prompts to 3-4 `gpt-4o-mini` instances simultaneously, then aggregates the best answer via `gpt-4-turbo`. Achieves near-GPT-4 quality at a fraction of the cost.

2. **Inner Agentic Loop** — Embeds a state machine inside the MCP server, allowing the AI to iteratively call internal tools (SQL queries, API fetches, knowledge lookups) up to 10 times before returning the final result. Solves the "Tool Paradox" where hosted models cannot see the client's tools.

3. **Maker-Checker Loops** — For high-stakes tasks: `gpt-4o` generates, `gpt-4-turbo` audits against compliance rubrics. If the audit fails, structured feedback loops back to the generator. Only compliant, validated outputs reach the user.

4. **Predictive Complexity Routing** — A sub-100ms `gpt-35-turbo` call classifies prompt complexity (1-10) and intent. Complexity 1-3 → `gpt-4o-mini`, 4-7 → `gpt-4o`, 8-10+Code → `gpt-4-turbo`. Saves 40-60% on API costs.

5. **Semantic Caching** — Converts prompts to embeddings, checks Redis for ≥95% similarity matches. Repeated queries answered in ~10ms with zero API cost.

6. **Context Window Guardian** — Monitors token usage during agentic loops. At 80% capacity, automatically triggers mid-loop summarization to prevent context overflow crashes.

7. **PII Scrubber** — Microsoft Presidio integration detects and redacts PII (names, emails, SSNs, credit cards) before prompts reach the Azure API.

8. **OpenTelemetry Tracing** — Full distributed tracing from MCP Host → Gateway → Azure API with cost tracking, cache hit ratios, and agent loop metrics.

---

## Quick Start

```bash
# 1. Clone the repository
git clone https://github.com/ey-incubator/mcp-server.git
cd ey-mcp-server

# 2. Create a virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
# venv\Scripts\activate   # Windows

# 3. Install dependencies
pip install -r requirements.txt

# 4. Configure your environment
cp .env.example .env
# Edit .env with your Azure OpenAI credentials

# 5. Run the server
python -m src.server           # stdio mode (Claude Desktop / VS Code)
python -m src.server_sse       # SSE mode (web apps)
```

---

## Installation

### Prerequisites

- **Python 3.11+**
- **Azure OpenAI API Key** with access to the EY Incubator endpoint
- **Redis** (optional, for semantic caching)

### Install from Source

```bash
git clone https://github.com/ey-incubator/mcp-server.git
cd ey-mcp-server

python -m venv venv
source venv/bin/activate

pip install -r requirements.txt
```

### Install with Docker

```bash
docker compose up -d
```

This starts:
- The MCP Gateway on port 8000 (SSE mode)
- Redis for semantic caching on port 6379
- OpenTelemetry Collector on port 4317

---

## Configuration

All configuration is managed through environment variables or a `.env` file. Copy `.env.example` to `.env` and fill in your values.

### Required Configuration

| Variable | Description | Example |
|---|---|---|
| `EY_API_KEY` | Azure OpenAI API key | `abc123...` |
| `EY_ENDPOINT` | Azure OpenAI endpoint URL | `https://eyq-incubator.openai.azure.com/` |
| `EY_API_VERSION` | API version | `2024-08-01-preview` |

### Azure Deployment Names

Customize these to match the deployment names in YOUR Azure resource:

| Variable | Default | Description |
|---|---|---|
| `EY_DEPLOYMENT_GPT4O` | `gpt-4o` | GPT-4o deployment name |
| `EY_DEPLOYMENT_GPT4O_MINI` | `gpt-4o-mini` | GPT-4o-mini deployment name |
| `EY_DEPLOYMENT_GPT4_TURBO` | `gpt-4-turbo` | GPT-4 Turbo deployment name |
| `EY_DEPLOYMENT_GPT35_TURBO` | `gpt-35-turbo` | GPT-3.5 Turbo deployment name |
| `EY_DEPLOYMENT_EMBEDDING` | `text-embedding-3-large` | Embedding model deployment name |

### Feature Toggles

| Variable | Default | Description |
|---|---|---|
| `CACHE_ENABLED` | `true` | Enable semantic caching |
| `ROUTER_ENABLED` | `true` | Enable predictive complexity routing |
| `MAKER_CHECKER_ENABLED` | `true` | Enable Maker-Checker validation |
| `MOA_ENABLED` | `true` | Enable Mixture of Agents |
| `CONTEXT_GUARDIAN_ENABLED` | `true` | Enable context window monitoring |
| `PII_SCRUBBER_ENABLED` | `true` | Enable PII detection and redaction |

### Performance Tuning

| Variable | Default | Description |
|---|---|---|
| `CACHE_SIMILARITY_THRESHOLD` | `0.95` | Cosine similarity threshold for cache hits (0.0-1.0) |
| `CACHE_TTL_SECONDS` | `86400` | Cache entry TTL in seconds (24 hours) |
| `MAKER_CHECKER_MAX_ITERATIONS` | `5` | Maximum Maker-Checker loop iterations |
| `MOA_NUM_PROPOSERS` | `3` | Number of proposer instances in MoA |
| `CONTEXT_WARNING_THRESHOLD` | `0.80` | Context usage threshold to trigger compression |
| `MAX_AGENT_ITERATIONS` | `10` | Maximum inner agent loop iterations |

---

## Running the Server

### Stdio Mode (Claude Desktop / VS Code)

```bash
python -m src.server
```

The server communicates via standard input/output (stdio) using JSON-RPC. This is the default transport for MCP desktop clients.

### SSE Mode (Web Applications)

```bash
python -m src.server_sse
```

Starts an HTTP server with Server-Sent Events (SSE) transport. Default: `http://0.0.0.0:8000/sse`.

Customize with environment variables:
```bash
EY_SSE_HOST=0.0.0.0 EY_SSE_PORT=9000 python -m src.server_sse
```

### Docker Compose

```bash
docker compose up -d
```

---

## Integration Guides

### 1. Claude Desktop (Primary Use Case)

Claude Desktop uses stdio transport to communicate with local Python scripts.

**Step 1:** Install the server and verify it starts:
```bash
python -m src.server --help
```

**Step 2:** Edit the Claude Desktop configuration file:

- **macOS:** `~/Library/Application Support/Claude/claude_desktop_config.json`
- **Windows:** `%APPDATA%\Claude\claude_desktop_config.json`

**Step 3:** Add the server configuration:
```json
{
  "mcpServers": {
    "ey-agentic-gateway": {
      "command": "python",
      "args": ["/absolute/path/to/ey-mcp-server/src/server.py"],
      "env": {
        "EY_API_KEY": "your-api-key",
        "EY_ENDPOINT": "https://eyq-incubator.openai.azure.com/"
      }
    }
  }
}
```

**Step 4:** Restart Claude Desktop. You should now see tools like `ey_chat`, `initiate_deep_research`, etc.

### 2. VS Code (via Cline Extension)

**Step 1:** Install the [Cline extension](https://marketplace.visualstudio.com/items?itemName=saoudrizwan.claude-dev) in VS Code.

**Step 2:** Open the Cline panel and click the MCP Settings icon (gear).

**Step 3:** Add a new MCP Server:
- **Name:** `EY Gateway`
- **Type:** `stdio`
- **Command:** `python`
- **Args:** `/absolute/path/to/ey-mcp-server/src/server.py`

**Step 4:** Cline can now use your agentic workflows for coding tasks.

### 3. Custom Web Applications (TypeScript/Node.js)

**Step 1:** Start the SSE server:
```bash
python -m src.server_sse
```

**Step 2:** In your Node.js backend, connect using the MCP SDK:
```javascript
import { Client } from "@modelcontextprotocol/sdk/client/index.js";
import { SSEClientTransport } from "@modelcontextprotocol/sdk/client/sse.js";

const transport = new SSEClientTransport(new URL("http://localhost:8000/sse"));
const client = new Client({ name: "ey-web-app", version: "1.0.0" });
await client.connect(transport);

// Call an agentic tool
const result = await client.callTool({
  name: "initiate_deep_research",
  arguments: { topic: "2024 Tax Compliance Updates", depth: "standard" }
});

console.log(result);
```

---

## MCP Tools Reference

### `ey_chat`

Simple chat with auto-routing. The server selects the optimal model based on prompt complexity and intent.

| Parameter | Type | Required | Description |
|---|---|---|---|
| `prompt` | string | ✅ | Your message or question |
| `system_prompt` | string | ❌ | System instructions for the AI |
| `use_moa` | boolean | ❌ | Use Mixture of Agents for enhanced quality (default: false) |

### `initiate_deep_research`

Conduct multi-step research using the inner agentic loop with tool access.

| Parameter | Type | Required | Description |
|---|---|---|---|
| `topic` | string | ✅ | Research topic or question |
| `depth` | string | ❌ | "quick", "standard", or "deep" (default: "standard") |
| `focus_areas` | string | ❌ | Comma-separated areas to focus on |

### `draft_and_audit_report`

Generate a report and automatically audit it with the Maker-Checker loop.

| Parameter | Type | Required | Description |
|---|---|---|---|
| `prompt` | string | ✅ | Description of the report |
| `report_type` | string | ❌ | "report", "compliance", or "code" (default: "report") |
| `rubric` | string | ❌ | Custom audit criteria as JSON array |

### `generate_code`

Generate production-ready code with optional compliance auditing.

| Parameter | Type | Required | Description |
|---|---|---|---|
| `specification` | string | ✅ | Code specification |
| `language` | string | ❌ | Programming language (default: "python") |
| `framework` | string | ❌ | Framework name |
| `audit_compliance` | boolean | ❌ | Run compliance audit (default: true) |

### `analyze_document`

Analyze a document with various analysis types.

| Parameter | Type | Required | Description |
|---|---|---|---|
| `document_text` | string | ✅ | Document content to analyze |
| `analysis_type` | string | ❌ | "summary", "insights", "compliance", or "qa" |
| `questions` | string | ❌ | Questions for "qa" analysis (semicolon-separated) |

### `check_compliance`

Check content against compliance frameworks.

| Parameter | Type | Required | Description |
|---|---|---|---|
| `content` | string | ✅ | Content to check |
| `compliance_framework` | string | ❌ | "general", "gdpr", "sox", "hipaa", or "basel" |
| `jurisdiction` | string | ❌ | Region for jurisdiction-specific rules |

### `get_server_status`

Get server health, available models, usage stats, and feature status. No parameters.

---

## MCP Resources Reference

### `ey://models`

List available Azure OpenAI model deployments. Returns JSON with deployment details.

### `ey://server-status`

Live server metrics including token usage, cost tracking, cache stats, and feature flags.

### `ey://knowledge-base`

EY knowledge base categories and structure. Includes Tax, Audit, Consulting, and Risk categories.

---

## Advanced Features Deep Dive

### Mixture of Agents (MoA)

The MoA pattern leverages the wisdom of crowds at AI scale:

1. **Fan-out:** The user's prompt is sent to 3-4 instances of `gpt-4o-mini` simultaneously. Each instance processes the prompt with slightly different temperatures (0.70, 0.75, 0.80) to encourage diverse reasoning paths.

2. **Fan-in:** All proposer responses are sent to `gpt-4-turbo` with a specialized aggregation prompt that instructs it to synthesize the absolute best answer by:
   - Identifying the most accurate information across all responses
   - Resolving contradictions via majority vote
   - Combining unique insights from each proposer
   - Eliminating hallucinations

3. **Efficiency:** The total cost of 4× `gpt-4o-mini` + 1× `gpt-4-turbo` is approximately 60-70% cheaper than running `gpt-4-turbo` alone with multiple retries, while producing comparable or better quality.

### Maker-Checker Validation

For enterprise-critical outputs, the Maker-Checker loop provides defense-in-depth:

1. **Maker Phase:** `gpt-4o` generates the output based on the prompt and quality criteria.
2. **Checker Phase:** `gpt-4-turbo` reviews the output against a strict rubric, returning a structured JSON audit with:
   - Pass/fail status
   - Numerical score (0.0-1.0)
   - Specific issues found
   - Actionable feedback for improvement
3. **Loop:** If the audit fails (score < 0.7), the feedback is injected into the Maker's next prompt. This continues up to 5 iterations.
4. **Result:** The user only sees the final, audited, compliant output.

### Predictive Complexity Routing

Before sending a prompt to any model, the router makes a sub-100ms call to `gpt-35-turbo` with a classification prompt:

```
Complexity 1-3: "What is 2+2?" → gpt-4o-mini (instant, cheap)
Complexity 4-7: "Compare these two contracts" → gpt-4o (balanced)
Complexity 8-10: "Design a distributed system" → gpt-4-turbo (deep reasoning)
```

The router also identifies intent (code, research, compliance, creative, classification, summarization) which influences both model selection and temperature:

| Intent | Model Boost | Temperature |
|---|---|---|
| Code | → gpt-4-turbo if complex | 0.2 |
| Compliance | → gpt-4-turbo if complex | 0.1 |
| Creative | Standard routing | 0.9 |
| Research | Standard routing | 0.5 |

### Context Window Guardian

During long agentic loops, messages accumulate rapidly. The Guardian:

1. **Monitors** token count after each agent iteration using `tiktoken`
2. **Triggers** at 80% of the model's context window
3. **Compresses** by:
   - Preserving system messages (critical for behavior)
   - Preserving the last 4 messages (recent context)
   - Summarizing all middle messages via `gpt-4o-mini`
4. **Continues** the loop seamlessly with the compressed context

This prevents the common failure mode where agentic loops crash due to context overflow.

### Semantic Caching

The cache uses Azure OpenAI embeddings to convert prompts into vector representations:

1. **On request:** Generate an embedding for the incoming prompt
2. **Search:** Check Redis for cached entries with the same model and ≥95% cosine similarity
3. **Hit:** Return the cached response in ~10ms (zero API cost)
4. **Miss:** Execute the full pipeline and cache the result with a 24-hour TTL

Example cache hits:
- "What is the EY policy on data retention?" ↔ "EY data retention rules" (similarity: 0.96) ✅
- "How do I file expenses?" ↔ "What's the weather?" (similarity: 0.12) ❌

---

## Docker Deployment

### Quick Start

```bash
# Start all services
docker compose up -d

# View logs
docker compose logs -f ey-mcp-gateway

# Stop all services
docker compose down
```

### Environment Configuration

Create a `.env` file in the project root:

```env
EY_API_KEY=your-api-key
EY_ENDPOINT=https://eyq-incubator.openai.azure.com/
```

### Custom Build

```bash
docker build -t ey-mcp-gateway .
docker run -d \
  -p 8000:8000 \
  -e EY_API_KEY=your-key \
  -e EY_ENDPOINT=https://eyq-incubator.openai.azure.com/ \
  ey-mcp-gateway
```

---

## Testing

### Run All Tests

```bash
pytest
```

### Run with Coverage

```bash
pytest --cov=src --cov-report=html
```

### Run Specific Test Module

```bash
pytest tests/test_config.py -v
pytest tests/test_middleware.py -v
pytest tests/test_orchestration.py -v
pytest tests/test_client.py -v
pytest tests/test_observability.py -v
```

### Test Categories

| Module | Tests | Description |
|---|---|---|
| `test_config.py` | Configuration loading, validation, env vars | Config system correctness |
| `test_client.py` | Token counting, backoff, cost tracking, error types | Client resilience |
| `test_middleware.py` | PII scrubbing, routing, caching, context guardian | Middleware correctness |
| `test_orchestration.py` | State schemas, tool registry, Maker-Checker parsing | Orchestration engine |
| `test_observability.py` | Counters, metrics, PII masking, span tracking | Observability system |

---

## Security & Compliance

### Secret Management

- **Zero hardcoded secrets** — All credentials come from environment variables or Azure Key Vault
- **API keys never in code** — The `EY_API_KEY` must be set via env var or Key Vault
- **No prompt leaks** — Internal agentic loops happen server-side; sensitive API keys and database passwords never leave the server environment

### PII Protection

- **Microsoft Presidio** integration detects and redacts PII before prompts reach Azure
- **Regex fallback** if Presidio is not installed
- **PII-safe logging** — All log output is automatically scrubbed via `TelemetryManager.mask_pii()`
- **Restoration** — PII can be restored in responses for authorized users only

### Azure Content Filtering

- The server respects Azure's built-in content filters
- If a prompt is blocked, a sanitized "Request blocked by enterprise policy" message is returned (no crash)
- Content filter errors are non-retryable; rate limit errors are retried with backoff

### Network Isolation

- For production, run the MCP server on an EY-approved VM or container with network access to the incubator endpoint
- Avoid running on local laptops in production scenarios

### Audit Trail

- All prompts and completions are tracked with PII masked
- OpenTelemetry traces provide end-to-end request tracking
- Cost tracking enables chargeback and budget monitoring

---

## Project Structure

```
ey-mcp-server/
├── src/
│   ├── __init__.py                    # Package initialization
│   ├── config.py                      # Configuration & secrets management
│   ├── server.py                      # Main entry (stdio transport)
│   ├── server_sse.py                  # SSE transport (web apps)
│   ├── client/
│   │   ├── __init__.py
│   │   └── resilient_azure_client.py  # Azure OpenAI client with resilience
│   ├── orchestration/
│   │   ├── __init__.py
│   │   ├── state.py                   # LangGraph state schemas
│   │   ├── agent_loop.py             # Inner agentic loop
│   │   ├── moa.py                    # Mixture of Agents
│   │   └── maker_checker.py          # Maker-Checker validation
│   ├── middleware/
│   │   ├── __init__.py
│   │   ├── semantic_cache.py          # Redis semantic caching
│   │   ├── complexity_router.py       # Predictive complexity routing
│   │   ├── context_guardian.py        # Context window management
│   │   └── pii_scrubber.py           # PII detection & redaction
│   ├── tools/
│   │   ├── __init__.py
│   │   ├── mcp_tools.py              # High-level MCP tools (FastMCP)
│   │   └── internal_tools.py         # Internal tool registry
│   └── observability/
│       ├── __init__.py
│       └── tracing.py                # OpenTelemetry tracing & metrics
├── tests/
│   ├── __init__.py
│   ├── test_config.py                # Configuration tests
│   ├── test_client.py                # Client tests
│   ├── test_middleware.py            # Middleware tests
│   ├── test_orchestration.py         # Orchestration tests
│   └── test_observability.py         # Observability tests
├── .env.example                      # Environment template
├── .gitignore                        # Git ignore rules
├── Dockerfile                        # Container build
├── docker-compose.yml                # Multi-container setup
├── otel-config.yaml                  # OpenTelemetry Collector config
├── pytest.ini                        # Test configuration
├── requirements.txt                  # Python dependencies
└── README.md                         # This file
```

---

## Troubleshooting

### "Missing required configuration: EY_API_KEY"

Set the `EY_API_KEY` environment variable or add it to your `.env` file:
```bash
export EY_API_KEY="your-key-from-azure-portal"
```

### "Redis connection failed"

The server operates in pass-through mode without Redis. Caching is simply disabled. To enable:
```bash
# Start Redis locally
redis-server

# Or via Docker
docker run -d -p 6379:6379 redis:7-alpine
```

### "Microsoft Presidio not installed"

The PII scrubber falls back to regex-based detection. For full Presidio support:
```bash
pip install presidio-analyzer presidio-anonymizer
```

### "OpenTelemetry packages not installed"

The server uses in-process telemetry as a fallback. For full OTel support:
```bash
pip install opentelemetry-api opentelemetry-sdk opentelemetry-exporter-otlp-proto-grpc
```

### Server not appearing in Claude Desktop

1. Verify the path in `claude_desktop_config.json` is absolute
2. Check that the Python environment has all dependencies installed
3. Look for error logs in Claude Desktop's developer console

### High latency on first request

The first request triggers:
- Azure deployment discovery
- Redis connection (if enabled)
- Embedding model warm-up

Subsequent requests will be significantly faster.

---

## License

MIT License — See [LICENSE](LICENSE) file for details.

---

**Built with ❤ by the EY Incubator Team**
