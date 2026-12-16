# Agent architecture decisions

A method, worked case cards and two agent skills for deciding the architecture of an LLM agent or
agentic tool: from "do we need an agent at all?" to a reviewable decision record.

```{note}
Status: draft v1 (December 2026). The method is based on internal prototypes, a team discussion and
public guidance. It is meant to be challenged: open an issue or pull request with evidence from your
project.
```

## Why

Teams building agents for scientific and engineering software keep facing the same decisions, and
often make them implicitly: which agent tool, how many agents, chat or GUI, where the model runs, what
the agent may change. Our prototypes show that the decisive factors are rarely the agent pattern.
They are usually:

- organisational constraints (approved tools, where data and models may run, operational use);
- the domain layer (tested examples, typed tools, validators);
- how users review and accept the work;
- what is enforced in code rather than asked for in a prompt.

## The method in one page

**Four coupled perspectives.** Decide them together, as complete candidates:

| Perspective | Question |
|---|---|
| Domain capabilities | What can the system know, inspect, do and verify? |
| Interaction | How do users start, steer, inspect and accept work? |
| Orchestration | Who decides the next step: code, model or both; one agent or several? |
| Execution & governance | Where does it run, what is enforced, who owns and pays, how is it monitored? |

**Order of attention**, not a waterfall; go back when an answer changes an earlier one:

| Stage | Focus |
|---|---|
| A. Work and users | Concrete tasks, users, where they work, what they can check, success + evidence |
| B. Constraints and authority | Approved tools and models, data location, operational setting, budget; authority per task (advise / draft / apply / operate) |
| Steps and freedom | Per step: can it be written in advance, does the next step depend on the result, does it need new code at runtime? Level: code · plain LLM call · agent with tools · agent harness · human. The user confirms |
| C. Delivery model | What we ship and whether it contains an agent at all: no LLM at runtime · fixed workflow with bounded LLM calls · capabilities for an existing agent · agent in an existing app · agent product. Runtime if needed: harness SDK, framework, own loop or composed |
| D. Domain capabilities | know → inspect → act → verify per task; tools; maintained assets |
| E. Candidates | 2–3 complete candidates, including the simplest feasible one, each with a diagram and an estimate of calls, tokens, time, cost, quality and guarantees; the user chooses |
| F. Evaluation plan | Acceptance criteria and an eval set with ambiguous, failure and domain-trap cases |
| G. Decision | Drop candidates that break hard constraints; choose the lowest total cost of ownership that meets the criteria; record why |

After prototyping, **diagnose which perspective failed** before changing anything. Missing evidence
calls for better sources. Invalid output calls for validators. Users who can't check the work need a
better review surface. Unsafe actions need enforcement. Add agents, or an agent harness, only for a
named reason.

**Principles:**

1. Design around users' work, not a pattern.
2. Hard constraints first.
3. Domain capabilities before agent complexity.
4. Enforce in code, advise in prompts.
5. "Simplest" means lowest total cost of ownership, including maintenance of skills, templates and
   reference scripts.
6. Tag evidence as observed, reported or assumed.

## Use it

- Read the reference pages below. They are the same files the skills load.
- Install the skills (see {doc}`skills`) and ask your coding agent, for example: *"Help me decide the
  architecture for an assistant that ..."* or *"Review our agent architecture."*
- The design skill writes `docs/architecture/agent-architecture-decision.md` in your repository, with a
  draw.io diagram per option in `docs/architecture/diagrams/`. Before proposing options it asks you to
  confirm, step by step, how much freedom each step needs (code, plain LLM call, agent, agent harness or
  human). Review the record with colleagues like any other design document.

```{toctree}
:maxdepth: 1
:caption: Reference

constraints
delivery_models
domain_capabilities
interaction
orchestration
orchestration_examples
architecture_diagrams
execution_governance
evaluation
implementations
decision_record_template
cases/index
skills
```
