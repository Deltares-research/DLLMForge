# Case: explaining optimisation results to operators

**Users:** operators of water systems where an optimisation model schedules pumps and weirs.
**Status:** proof of concept delivered to a client for investigation.

## Problem
Operators see inputs and the resulting schedule but not why the optimiser chose an action ("why is the
pump on at 15:00?"). That lowers trust and adoption.

## Decisions as built
- **Delivery:** capabilities for an existing agent: Python analysis tools exposed through an MCP server,
  used from an IDE assistant chat or a CLI chatbot.
- **Domain:** tools that read the optimisation results and compute explanatory metrics (which priority
  drove an action, projected levels without the action). The LLM does not read the mathematical model.
- **Orchestration:** single agent with tools.
- **Interaction:** question-and-answer, plus a default "explain these results" mode.

## What happened
- Even cheap and small models explained results well when given the right tools **[rep]**.
- Direct processing of the model formulation by the LLM was rejected: unreliable and token-heavy **[rep]**.
- Operational use requires a local model (security, availability); external providers can't be reached
  from a real-time system **[rep]**. A production-grade internal model service doesn't exist yet **[rep]**.

## What the method would question
- **Constraints:** the operational/local-model constraint should have been stage B; the prototype on
  hosted models doesn't yet prove the deployable setup.
- **Evaluation:** tested only by the developer; needs operator questions with expert-checked answers.

## Transferable lessons
- Domain-specific tools, not bigger models, give reliability and low cost.
- If tools do the heavy lifting, small local models become feasible, which keeps operational options open.
