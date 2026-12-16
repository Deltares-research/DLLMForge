---
name: agent-architecture-review
description: >
  Reviews an existing or proposed LLM agent / agentic tool architecture (a repository, design document,
  diagram description or agent-architecture decision record) and reports concrete findings on
  constraints, delivery model, domain capabilities, interaction and review, orchestration, execution and
  governance, and evaluation. Use this when someone asks to review, audit, critique, sanity-check or
  prepare an architecture review session for an agent, AI assistant, copilot, MCP server, skill set or
  LLM workflow, or asks "is our agent design sensible", "what are the risks of this agent", or "why is
  our agent unreliable".
---

# Agent architecture review

Review an agentic application against the method in the companion skill
`agent-architecture-design`. Its reference files are the criteria; read the one matching each review
area from `../agent-architecture-design/references/`. If that folder is missing, tell the user to install
both skills together and continue with the checklist below.

You review; you don't redesign. Give findings the team can act on, ranked by impact, with evidence.

## 1. Gather the material
- Ask what to review: a repo, a design document, a decision record, or a verbal description. Read what
  exists before asking questions. For a repo, look at: agent/runtime setup, tool definitions, prompts
  and instructions, skills, permission/approval code, hooks, logging, tests/evals, deployment config.
- Ask the purpose: early design check, pre-pilot, pre-deployment, or diagnosing poor results. This sets
  the depth and which areas matter most.
- If key context is missing (users, authority level, hard constraints), ask briefly; if it can't be
  answered, list it under "Open questions for the team", not as a finding. A missing item becomes a
  finding only when its absence is itself a risk (e.g. no eval set for a system about to be deployed).

## 2. Review areas
For each area, note what exists, what is missing, and what is risky. Load the listed reference.

| Area | Key checks | Reference |
|---|---|---|
| Work and users | Concrete tasks and users stated? Users can check outputs? Who accepts? | `interaction.md` |
| Constraints and authority | Approved tools, model location, data rules, operational setting stated with source? Authority level per task? | `constraints.md` |
| Delivery model | Is an agent needed? Were simpler models (no LLM, fixed workflow, capabilities for an existing agent) considered? | `delivery-models.md` |
| Domain capabilities | Know/inspect/act/verify covered? Typed tools with explicit side effects? Deterministic generation where structure matters? Domain validation, not only software tests? Asset maintenance owned? | `domain-capabilities.md` |
| Interaction and review | Review contract (change, evidence, checks passed/failed/not run)? Approval only where data changes? Undo? Long-running work handled? | `interaction.md` |
| Orchestration | Each escalation (critic, subagents, router, agent harness) justified by a named failure or an open-ended step? Steps that could be code or a plain LLM call given to an agent? A hand-built loop that rebuilds what a harness provides? Exit conditions, budgets, contracts between components? | `orchestration.md` |
| Execution and governance | Permissions enforced in code? Disabled unnecessary host tools? Sandbox? Prompt-injection handling? Cost controls? Logging and provenance? Version pinning? Ownership split? | `execution-governance.md` |
| Evaluation | Acceptance criteria? Eval set with ambiguous, failure and domain-trap cases? Who judges domain correctness? Evidence tagged observed / reported / assumed? | `evaluation.md` |

Common red flags:
- Safety or correctness rules that exist only in prompts.
- A general shell or broad file access with session-wide approval.
- Multi-agent structure with no stated reason, or added after failures that were domain gaps.
- Chat-only interface for work that changes files or models.
- No eval set; only demos.
- No owner for skills, templates, reference scripts or tool wrappers.
- Organisational facts (approval, data agreements) assumed but not verified.

## 3. Report
Write the report to the location the user chooses (default `docs/architecture/agent-architecture-review.md`)
and summarise in chat.

```markdown
# Agent architecture review: <name>
Date, reviewer, material reviewed, review purpose.

## Summary
2–4 sentences: overall fit, the most important issue, the most important strength.

## Findings
| # | Severity (high/medium/low) | Area | Finding | Evidence (file/line, doc section, or "not stated") | Suggested action |

## Strengths worth keeping

## Open questions for the team

## Suggested next step
(e.g. run agent-architecture-design for stage X, add evals for Y, verify constraint Z with owner)
```

Severity: **high** = can cause wrong results, unsafe actions, data leaving the allowed boundary, or
breaks a hard constraint; **medium** = likely reliability, cost or maintenance problem; **low** = clarity
or documentation.

Don't pad the report: fewer well-evidenced findings beat a long generic checklist. For a sound design,
expect about 5 findings or fewer and say that it is sound. Say explicitly which areas you could not
assess and why.

You review, you don't redesign: don't suggest adding agents, subagents or a more autonomous
orchestration (not even as an optional fallback) unless the material shows a named failure that a
simpler fix (better tools, validators, review surface) can't solve.
