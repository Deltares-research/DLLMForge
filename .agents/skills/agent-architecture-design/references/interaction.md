# Interaction: how users start, steer, inspect and accept work (stages A and E)

Interaction is not a UI decision made at the end. Who the users are and where they work constrains the
delivery model, the domain tools (what must be reviewable) and execution (where code runs).

## Users (ask in stage A)
- Who are the users? Developers, domain modellers, operators, policy makers, external clients?
- Where do they already work (IDE, CLI, domain GUI, browser, chat tool)? Asking them to move costs
  adoption.
- What can they check? A modeller can judge a model setup; a policy maker cannot. If users can't check
  the output, someone else must, or the output must be constrained (e.g. predefined scenarios).
- Technical level: can they install a container, a CLI, a Python environment? Setup friction pushes
  people to the easiest path, whatever the design says.
- Who accepts the result and carries responsibility for it?

## Surfaces

| Surface | Fits | Needs |
|---|---|---|
| IDE / coding-agent environment | Repository-oriented users; iterative edits and diffs | Project scope, tool access, visible checks |
| Assistant embedded in a domain application | Users who work in that application's GUI | Agent calls the app's commands; changes visible and undoable on canvas |
| Guided or custom UI | Users who think in domain tasks, not files; non-experts | Typed inputs (forms, maps, scenario cards), explanations, meaningful review |
| Chat / collaboration surface | Questions, clarification, summaries | Links to durable artifacts and detailed evidence |
| API / event / background job | Automated or long-running work | Identity, job state, progress, cancellation |

A chat box alone is rarely enough for work that changes files or models: users need to see the
artifact, the evidence and the difference from before.

## Review and control
- **Review contract:** show the proposed change, its scope and supporting evidence; show which checks
  passed, failed and were *not performed*; distinguish draft, apply and operate; record acceptance
  against the exact artifact version.
- **Approval granularity:** approve actions that change data; don't ask approval for read-only actions
  (users stop reading prompts). Avoid "approve for session" for broad tools such as a shell.
- **Autonomy levels:** let users choose (e.g. ask-every-change / ask-for-risky / autonomous within
  scope); default new users to the guided level.
- **Make agent changes visible and reversible:** mark agent changes in the UI, keep an undo timeline,
  tell the agent when the user changed something by hand.
- **Long-running work:** if a step can take minutes or hours (model runs, optimisation), don't block a
  chat turn. Use jobs with progress, cancellation and resumable state.
- **Transparency:** show tool calls and reasoning summaries, cost/credit usage and context use where
  the host allows it.

## Output
In stage A: users, where they work, what they can check, who accepts. In stage E: per candidate, the
surface, the review contract and the approval/autonomy model.
