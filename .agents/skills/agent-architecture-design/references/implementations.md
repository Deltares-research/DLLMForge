# Implementation options (runtime choice in stages C/E; stage G)

**Last reviewed: December 2026.** Named products are examples, not a verified feature matrix. Before
naming a product in a decision, check its current documentation, your organisation's approval status,
and the model/hosting options it supports. Record the version and date you checked.

Choose the implementation **after** the task, constraints, delivery model and boundaries are clear.

| Kind | Fits | You still own | Examples to evaluate |
|---|---|---|---|
| Plain code + model API | Bounded calls, simple explicit workflows | Tool execution, state, retries, logging | Provider SDKs, thin internal wrappers |
| Workflow / graph framework | Explicit branching, task state, checkpoints, interrupts, recovery | Graph design, testing, hosting | LangGraph, Google ADK, internal runtimes |
| Agent harness / SDK | Open-ended tool work; packaged loop, context management, permissions, hooks | Domain tools, hooks, UI, deployment | GitHub Copilot SDK, Claude Agent SDK, OpenAI Agents SDK / Codex SDK, LangChain Deep Agents, Mistral Vibe |
| Existing agent product + extensions | Users already work there; fastest adoption | Skills, tools/MCP servers, instructions; little control over loop, model, logs | IDE/CLI coding agents with skills and MCP support |
| Custom application + shared domain services | Guided domain UX, multiple clients, hosted long-running work | Auth, task services, UI, deployment, operations | Web/desktop app over a harness or framework |

## Versioned capability check
For any candidate, record: product and version/date; model/provider options and where they run; local
vs remote tools; state and recovery; permissions and human review support; hooks/guards; deployment
and data boundaries; tracing/evaluation support; cost and latency. Approval status is an organisational
fact to verify, not an architectural property.

## Emerging options (evaluate separately)
- **Classification / scoring models for routing or triage:** compare with rules and structured LLM
  calls; calibrate thresholds on real data. A score does not establish correctness or grant authority.
- **Generated skills and memory:** can retain procedures from completed work; version, test and review
  before trusted reuse; define ownership, promotion and rollback.

## References
- Anthropic, *Building effective agents*: https://www.anthropic.com/research/building-effective-agents
- LangChain docs, multi-agent architectures: https://docs.langchain.com
- Model Context Protocol, architecture overview: https://modelcontextprotocol.io/docs/learn/architecture
- Agent Skills format: https://agentskills.io
