# Case: scenario explorer for non-expert users

**Users:** water managers and policy staff who need what-if answers from hydrological and water-quality
models but are not modellers. **Status:** prototype for an external project.

## Problem
Data discovery, model configuration, runs and interpretation need modelling experts, which slows down
decision support.

## Decisions as built
- **Delivery:** custom web app (chat, scenario cards, map viewer) with a backend agent runtime.
- **Domain:** model updates only through **deterministic tools** (model-building CLI, predefined scenario
  definitions); agents collect inputs and choose workflows and tools.
- **Orchestration:** graph framework. Director graph: classify → clarify (human interrupt) → plan →
  dispatch to specialist subagents (hydrology, water quality, summary/visualisation) → validate
  dependencies → escalate or finalise. Each subagent: agent ↔ tools with error diagnosis, retry limit,
  escalation.
- **Interaction:** scenario cards constrain what users can ask for; natural language for details;
  results as maps, figures and summaries. Users decide; agents don't make policy decisions.
- **Execution:** client requires a provider in a specific region → choice of provider and model was
  limited **[rep]**; development tracing for workflow and tool calls; vulnerability scan requested by
  client.

## What happened
- Token cost low because agents only collect inputs and call tools **[rep]**.
- Tracing was essential once the graph grew **[rep]**.
- Chat functionality and prompt-injection risk not yet well defined **[rep]**.
- Validation pipeline comparing agent outputs with modellers' results in development **[rep]**.

## What the method would question
- **Orchestration:** with scenario cards and deterministic tools, is a director + 3 subagents needed, or
  would one agent or a fixed workflow per scenario type do? Name the failure that justified escalation.
- **Interaction:** if users are non-experts, who reviews model results before they inform a decision?
- **Ownership:** project-specific runtime vs reusable components (model connections, tracing).

## Transferable lessons
- For non-expert users, constrain inputs (scenario cards) and keep model changes deterministic.
- A graph framework gives control over flow, state, interrupts and escalation, at the cost of agent freedom.
- Plan observability from the start.
