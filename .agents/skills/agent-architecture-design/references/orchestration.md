# Orchestration: who decides the next step? (stage E)

Separate three things that are often mixed up:
1. **Control flow** — what determines the execution path: your code, the model, or both.
2. **Agent organisation** — how many agents, and who delegates to whom.
3. **Mechanisms** — skills, state/memory, human review, permissions. These can be added to any pattern;
   they are not patterns themselves.

## 1. Control flow (code decides the order)

| Pattern | Use when | Trade-off |
|---|---|---|
| Single LLM call | One bounded transformation or decision | Cheapest, most predictable |
| Sequential pipeline | Steps known and repeatable (extract → clean → load) | Predictable, cheap; rigid |
| Parallel fan-out / fan-in | Independent subtasks | Lower latency; merge logic, more tokens |
| Generator–critic loop | Output must pass a quality bar | Better quality; needs exit condition; prefer a *code* validator as critic where possible |
| Routing / branching | Input types need different handling | Explicit and testable; you own the graph |

Explicit flow ≠ deterministic output: workflows still contain stochastic LLM steps. Enforcement comes
from the implemented control path, not from instructions.

## 2. Agent organisation (model decides the next step)

| Pattern | Use when | Trade-off |
|---|---|---|
| Single agent with tools (ReAct) | **Default** for open-ended tasks with a manageable toolset | Simplest; degrades with many tools/domains (wrong tool choice, context bloat) |
| Supervisor / director with subagents | Distinct sub-domains need isolated context or parallel work; central control | Context isolation, parallelism; extra calls and hand-off contracts |
| Router to specialists | Separate knowledge sources queried and synthesised | Parallel, consistent cost; stateless per turn |
| Handoffs (active agent changes) | Multi-turn conversations with stages that unlock tools | Natural UX; stateful, sequential |
| Peer collaboration / swarm | Open ideation | Rarely suitable for engineering tools; costly, hard to bound |

## 3. Mechanisms (add to any pattern)
- **Skills / progressive disclosure:** load procedures and references when needed. Same agent context;
  not multi-agent.
- **State, memory, context isolation:** task state, checkpoints, what persists, what is isolated.
- **Human review and permissions:** per action policy and impact; enforced outside prompts.
- **Hooks / guards:** code that runs before/after tool calls or turns (block paths, check outputs,
  enforce autonomy level, send the agent back to fix a failed check).

## Escalate only for a reason
Start with the simplest control flow and a single agent. Add structure only for a named failure:

| Observed problem | First fix | Only then |
|---|---|---|
| Missing or wrong evidence | Better sources, retrieval, inspection tools (domain) | — |
| Invalid outputs | Validators, typed tools, deterministic generation (domain) | Critic loop |
| Unsafe actions | Permissions, approval, sandbox (execution & governance) | — |
| Steps must happen in a mandatory order | Enforce control flow in code (workflow around the agent) | — |
| Context interference between sub-domains | Skills / progressive loading | Subagents with isolated context |
| Latency from independent work | Parallel tool calls | Parallel subagents |

A recurring lesson: teams that started with several cooperating agents in a fixed custom workflow
spent much effort fixing hand-offs; one agent on a mature loop, with checks moved into code, was more
reliable. *(reported)*

## Reference composition
Explicit structure around open-ended work:
`task + scope → prepare workspace and evidence → bounded agent (investigate, draft) → domain validation
and policy checks → review/acceptance per authority level`, with "repair within limits" from validation
back to the agent.

Contracts make composition testable: task + bounded context in → structured result + evidence + changed
artifacts out. Set budgets, exit conditions, cancellation, failure handling and state ownership at each
boundary.

## Framework vs harness
- **Framework / runtime** (graph or workflow engine): owns explicit state and control flow; useful for
  branching, persistence, interrupts. Plain code is fine for simple workflows.
- **Harness / agent SDK:** packages an agent loop with tools, context management, permissions,
  sometimes delegation. A harness can be one step inside a workflow.
- **Interface:** the user surface. Keep these three levels separate when describing a candidate.
