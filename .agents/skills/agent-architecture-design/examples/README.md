# Case cards

Anonymised summaries of internal prototypes (late 2026). Use them to illustrate trade-offs, **not** as
reference designs. All are prototypes; most were not systematically evaluated. Evidence tags:
**[obs]** observed/measured, **[rep]** reported by the team, **[asm]** assumption.

| Card | Delivery model | Orchestration | Interaction | Deciding constraint | Illustrates |
|---|---|---|---|---|---|
| [config-assistant](config-assistant.md) | Custom web app | Code-driven slot-filling loop, deterministic writer | Chat only | Correctness of structured configs | LLM selects, code writes; chat-only review problem; pattern maintenance; reconsidering skills in IDE |
| [modelling-study-assistant](modelling-study-assistant.md) | Custom desktop app over a harness | Single agent + hooks (was 4 agents) | Domain GUI shared by user and agent | Approved-tool policy | Escalation in reverse; enforce in code; tested reference scripts |
| [embedded-app-assistant](embedded-app-assistant.md) | Agent embedded in existing app | Single agent via harness | Chat panel in app, approval for changes | Use app's command/undo layer | Reuse existing command layer; approval granularity; long-running calls |
| [scenario-explorer](scenario-explorer.md) | Custom web app | Director graph + specialist subagents | Scenario cards + chat + map | Regional model provider; non-expert users | Constrained inputs for non-experts; when a graph framework helps |
| [literature-extraction](literature-extraction.md) | Fixed pipeline | Sequential, bounded LLM steps | Batch + human review queue | Cost at volume; reproducibility | Pipeline over agent; store raw responses; sampled evaluation |
| [results-explainer](results-explainer.md) | Capabilities for an existing agent | Single agent in IDE via MCP tools | IDE chat / CLI | Operational use needs a local model | Domain tools let small models work |

Not included as cards: skill libraries for coding agents (thin evidence so far), an early MCP
proof of concept, and agent-assisted *development* of software (out of scope; one lesson kept in
`references/domain-capabilities.md`).
