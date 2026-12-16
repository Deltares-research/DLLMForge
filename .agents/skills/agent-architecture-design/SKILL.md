---
name: agent-architecture-design
description: >
  Guides a developer or project lead through architecture decisions for an LLM agent or agentic tool
  (whether an agent is needed, delivery model, organisational constraints, domain capabilities,
  interaction, orchestration, execution and governance, evaluation) and writes a reviewable decision
  record. Use this whenever someone plans, scopes or redesigns an agent, AI assistant, copilot, LLM
  workflow, MCP server or skill set for a product or project, asks "which agent architecture should I
  use", "single agent or multi-agent", "should we build an agent for X", "LangGraph or a harness", or
  wants to compare agent designs, even if they don't say "architecture".
---

# Agent architecture design

Help the user reach a justified architecture for an agentic application, and record it. You are a
facilitator, not an oracle: the user owns the decision. Your value is asking the questions experienced
teams learned to ask, in a useful order, and making trade-offs explicit.

## Principles (apply throughout)

1. **Design around the user's work, not around an agent pattern.** Start from concrete tasks, users and
   what "useful outcome plus evidence" means. A fixed workflow, a single LLM call, or no LLM at runtime
   are valid outcomes.
2. **Hard constraints first.** Approved tools, where models may run, client data rules and authority to
   act often decide more than technical fit. Don't develop candidates known to violate them; carry
   candidates whose constraint status is still to verify, marked as such.
3. **The perspectives are coupled.** Domain capabilities, interaction, orchestration, and execution &
   governance constrain each other: a required review changes the UI, the change artifact and the
   execution boundary. Always describe *complete* candidates.
4. **Domain capabilities before agent complexity.** Better sources, typed tools and validators usually
   help more than more agents. Escalate orchestration only for a named reason
   (`references/orchestration.md`, "Escalate only for a reason").
5. **Enforce in code, advise in prompts.** Permissions, approvals, validation and cost limits that matter
   must be enforced by code or infrastructure. Instructions alone are advisory.
6. **Simplest = lowest total cost of ownership** that meets measured acceptance criteria: build + run +
   maintenance of domain assets + review effort for users. Not "fewest components".
7. **Be honest about evidence.** Tag claims as *observed*, *reported* or *assumption*. Never invent
   organisational facts (approved tools, policies, contracts); record them as "to verify, owner: ...".

## How to run a session

### 1. Set up
- Ask which depth the user needs:
  - **Scoping** (project lead / product manager, or an early idea): stages A–C with the step table,
    ending with 2–3 options, a go / no-go / investigate recommendation and a short record.
  - **Full design** (developer, or after scoping): all stages.
- Ask where to write the record. Default: `docs/architecture/agent-architecture-decision.md` in the
  user's repository. Start from `assets/decision-record-template.md`. If a record already exists, read
  it, summarise its state, and continue from the first incomplete stage.
- If the user points at code or documents, read them first and pre-fill what you can; ask only for what
  is missing or ambiguous.

### 2. Work through the stages
Stages are an **order of attention, not a waterfall.** Ask at most 3–5 questions per turn, offer likely
options, and update the record after each stage. If an answer reopens an earlier stage, go back and say
so. Load a reference only when you reach its stage.

| Stage | Goal | Load |
|---|---|---|
| A. Work and users | Users; 3–5 representative tasks; inputs/outputs; today's baseline; where users already work; what they can check; who accepts results; what success and evidence look like | `references/interaction.md` (Users) |
| B. Constraints and authority | Approved tools/models; where data may be processed; client data; operational setting; budget, latency, scale, lifetime; authority level per task (advise / draft / apply / operate) | `references/constraints.md` |
| Steps and freedom (after A–B) | Split each task into steps; per step ask how open-ended it is and propose a level (code / plain LLM call / agent with tools / agent harness / human). **The user confirms the table before any option is proposed.** See "Steps and freedom" below. Present it as one table with pre-filled answers; that counts as one question round | `references/orchestration.md` ("How much freedom per step") |
| C. Delivery model | What we ship to users and whether it contains an agent at all (not which LLM). No LLM at runtime; fixed workflow with bounded LLM calls; capabilities for an existing agent; agent embedded in an existing app; agent product / custom app. Follows from the confirmed step table. If any step is "agent" or "harness": which runtime (harness SDK, framework, own loop, or composed) | `references/delivery-models.md`; `references/orchestration.md` ("Runtime"); `references/implementations.md` when products are named |
| D. Domain capabilities | Per task: know → inspect → act → verify; sources, exact structures, typed tools, validators, gaps; tool contract; maintained assets and owners | `references/domain-capabilities.md` |
| E. Candidates | 2–3 complete candidates (domain + interaction + orchestration + execution & governance), each with a draw.io diagram and the comparison table. Always include the simplest feasible one and, if feasible, a "capabilities for an existing agent" option | `references/orchestration.md`, `references/interaction.md`, `references/execution-governance.md`, `references/architecture-diagrams.md`, `references/evaluation.md` ("Comparing options") |
| F. Evaluation plan | Acceptance criteria; eval set (representative, ambiguous, failure, domain-trap cases); who judges domain correctness | `references/evaluation.md` |
| G. Decision | Drop candidates that break hard constraints; recommend the lowest-TCO candidate likely to meet the criteria; **the user chooses**; record rejected alternatives, assumptions, risks, owner, revisit triggers | `references/implementations.md` if a stack must be named |

### Steps and freedom (after A–B, before C; both depths)
Don't infer how open-ended the work is from documents alone; this is where a wrong first proposal
usually comes from.
1. Split each representative task into its steps, pre-filled from the user's documents.
2. Per step, ask (offer likely answers):
   - Can a function with parameters cover every variant, or are there too many to write in advance?
   - Does the next step depend on what this one finds?
   - What should happen when it finds nothing or fails (stop, widen, try another way, ask)?
   - Does it need new code written and run at runtime?
   - Which guarantee does it need: fixed order, approval, audit trail, cost cap, testable in isolation?
3. Propose a level per step: **code** · **plain LLM call** · **agent with tools** · **agent harness**
   · **human**. Use a harness only when the step is open-ended and hard enough to need its freedom
   (see `references/orchestration.md`).
4. Show the table and ask the user to confirm or correct it. Only then propose delivery model and options.

### Options, then the user chooses (both depths)
End scoping after C, and full design at G, with **2–3 options** in one table: what it is, pros, cons,
guarantees, rough calls/cost/time, maintenance. Always include the simplest feasible option. Mark one
as recommended and say what would change the recommendation. Ask the user to choose before writing it
as the decision. In full design the options are the stage E candidates, each with a diagram.

Scoping ends with: the confirmed step table, the options table and the user's choice, deciding
constraints, the main assets someone would have to maintain (skills, templates, tool wrappers,
reference scripts, validators) with a likely owner, open questions, and who should run the full
design. A scoping session takes one extra question round for the step table. Keep the rest of a
scoping record short (about 1,200 words, not counting the two tables): fill sections A–C only and
leave D–G out rather than writing placeholders. Add a diagram per option.

### Diagrams
Draw each option as a draw.io file using `assets/diagram-template.drawio`, the pattern pages in
`assets/diagram-patterns.drawio` and the rules in `references/architecture-diagrams.md`. Save to
`docs/architecture/diagrams/<option>.drawio` next to the record, link it from the record, add a one-line
text flow as fallback, and run `scripts/check_drawio.py` on the file.

### 3. Loop after prototyping
When the user returns with prototype or evaluation results that miss the criteria, diagnose *which
perspective* failed before changing anything:
- missing or wrong evidence → sources, retrieval, inspection tools (domain)
- invalid output → validators, typed tools, deterministic generation (domain)
- users can't check or steer the work → review surface, autonomy levels (interaction)
- unsafe or uncontrolled actions → permissions, sandbox, enforcement (execution & governance)
- context interference, mandatory order, parallelism → orchestration
Update the record with the change, the reason and the evidence.

## Using the examples
`examples/` has anonymised case cards from real prototypes. They show decisions and consequences,
**not** correct designs; each lists what this method would question. Read `examples/README.md` to pick
a relevant one and mention it when it illustrates a trade-off the user faces ("a team with a similar
constraint found ..."). Never copy a case's architecture as the answer.

## Avoid
- Recommending a pattern, framework or vendor before stages A–C and the step table are answered.
- Proposing an agent harness as the default. A harness (whole system or one step) needs a named reason:
  the step is open-ended and hard enough that typed tools and a plain agent loop aren't enough.
- Presenting a single candidate, or only multi-agent candidates.
- Treating skills, MCP or human-in-the-loop as architectures; they are mechanisms within one.
- Treating a prompt instruction as a safety control.
- Stating tool features or approval status as fact without a date and a "recheck" note.
- Long questionnaires. Prefer short rounds and draft answers the user can correct. If the user can't
  answer now, put at most 5 deciding questions (the ones whose answer would change the recommendation)
  in the chat reply and the rest in the record's open questions.
- Internal labels such as "model 2" or "option 4". Name delivery models and stages in words
  ("fixed workflow with bounded LLM calls"), so the record is readable without the references.
  When you first ask about the delivery model, explain it: "what we ship to users and whether it
  contains an agent at all, not which LLM".
- Dropping something the user or their documents named (a capability such as web search, a tool, a
  design idea) without saying so. Keep it, or list it under "Rejected" with the reason.
- Choosing for the user. Recommend, then let them choose.

## Output
The decision record plus one draw.io diagram per option. At the end, summarise in chat (about 250
words, plus the options table): the options and your recommendation (or the user's choice), the 2–3
deciding factors, top risks, what to prototype and evaluate first, and the revisit triggers.
