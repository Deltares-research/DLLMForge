# Orchestration: who decides the next step? (steps table and stage E)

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

## The agent stack
Describe each candidate layer by layer, so it is clear what you build and what you reuse:

| Layer | Examples of choices |
|---|---|
| Application | what users get (assistant, pipeline, embedded panel) |
| Pattern | fixed workflow, single agent, generator–critic, director with subagents, router, composed |
| Agent harness (optional) | a ready-made agent loop you configure with prompts, tools, skills, subagents |
| Framework / runtime | graph framework, plain code + model API |
| Tools & context | function tools, MCP servers, retrieval, sandbox / code execution, memory |
| Model | hosted, regional, local, open-weight |

## Tool, skill or subagent?
- **Tool:** a fixed action with typed inputs; your code runs it; the result returns to context.
- **Skill:** know-how (procedures, references, scripts) the same agent loads when relevant.
- **Subagent:** a separate agent with its own prompt, tools and context; only its summary returns.
Prefer tool → skill → subagent, in that order.

## How much freedom per step
Decide per step (the step table in SKILL.md), not for the whole system:

| Level | Fits a step that… | You get | You pay |
|---|---|---|---|
| Code | can be fully written in advance | exact, testable, cheap | rigid |
| Plain LLM call | is a bounded transformation (extract, classify, phrase) with checkable output | cheap, predictable cost | no adaptation |
| Agent with tools | needs several tool calls whose order depends on results; tools can cover all actions | adapts within your tools | variable calls and cost |
| Agent harness | is open-ended and hard: steps not known in advance, new code must be written and run, a file workspace and long context to manage, many skills/tools | most freedom; loop, context management, skills, permissions and hooks come packaged | least predictable time and cost; needs a sandbox when it writes code; vendor/model dependence |
| Human | needs judgement, accountability or approval | authority | latency, effort |

Rule of thumb: **framework (or plain code) for the structure, harness for the hard, open-ended steps,
plain LLM call for anything simple.** Don't put a harness everywhere: it loops and spends tokens.

**A harness is not a default.** Use one, as the whole system or as one step in a workflow, only when the
step table shows open-ended, hard steps that typed tools plus a plain agent loop can't cover. Name that
reason in the record.

### What a harness provides around the loop
Planning (todo list), context management (compaction), skills loaded on demand, subagents, permissions
and approval of risky tool calls, hooks, a file workspace, memory, tool protocol (MCP and built-in
tools such as file edit and shell). If your design rebuilds several of these by hand (code execution,
step limits, permission checks), compare it with a harness.

### What a harness doesn't give you by default
Hooks and permissions can enforce some rules, but by default a harness does not guarantee:
1. a fixed step order and audit trail of the whole process;
2. enforced stage gating (skills are advisory);
3. high volume at low, predictable cost;
4. a model or runtime it doesn't support;
5. testing each step in isolation.
If a step needs one of these, put that structure in code or a framework, with the harness as one node.

## Runtime: harness SDK, framework, own loop, or composed
Ask this when any step is "agent" or "harness".

| Option | Fits | Watch out for |
|---|---|---|
| Harness SDK (e.g. Claude Agent SDK, GitHub Copilot SDK, OpenAI Agents SDK / Codex, Deep Agents) | open-ended work; you want the loop, context management, skills and permissions ready-made | approval status; supported models and hosting; sandbox for code execution; lock-in; less transparent |
| Workflow / graph framework (e.g. LangGraph, ADK) | explicit structure, state, checkpoints, interrupts | you build the agent parts you need |
| Plain code + model API (own loop) | small toolset, bounded loop, full transparency | you rebuild what harnesses already solve (context, permissions, retries) |
| Composed | fixed structure around a few open-ended steps | contracts between nodes; more parts to test |

Compare on: approval status (to verify), supported models and where they run, sandboxing and hooks,
tracing and cost logging, portability of skills and tools to another runtime, maintenance. Product
names change; check `implementations.md` and current vendor docs.

### Example decision heuristic (one of several)
Course material describes two routes; use them as an example, not as the only ways:
- **Top-down (harness first):** start from a harness with skills; pull parts out into explicit
  structure where you need guarantees. Fast to a useful result; more of a black box.
- **Bottom-up (build up):** one LLM call → tools → skills → subagents. Transparent, cheap, easy to
  test; you may rebuild what harnesses already solve.
The step table usually settles which parts need which approach.
