# Case: modelling study assistant (desktop app over an agent harness)

**Users:** hydrodynamic modellers doing full studies (data → model build → runs → analysis → report).
**Status:** prototype, used by the developers.

## Problem
Routine study steps (data collection, pre-processing, input files, plots, batch runs) take days and are
repeated across projects. General coding agents help but lack domain context, search a lot, and their
steps are hard to follow.

## Decisions as built
- **Delivery:** Windows desktop app (local server + browser-based GUI with map, script editor, settings
  panels, output viewers) around an agent harness (an IDE vendor's agent SDK).
- **Domain:** instruction file + ~15 task skills with checklists; **tested reference scripts** the agent
  copies and adapts; ~30 custom tools that operate on the GUI/project the same way the user does;
  full-text search over a library of case studies and papers (no vector DB, answers cite sources); local
  data pack.
- **Orchestration:** single agent on the harness loop. **Hooks** before/after tool calls and at end of
  turn: block network drives and package installs, apply the user's autonomy level, report user edits,
  check scripts, check the model and send the agent back once if checks fail.
- **Interaction:** agent and GUI share one project file; agent changes are marked and undoable on a
  timeline; plan and decision tools put proposals to the user.
- **Execution:** runs locally on the user's licence; each run in its own folder; event log of prompts,
  tool calls, credits and runs; credit pause thresholds.

## What happened
- An earlier custom harness with 4 agents (root, planner, writer, reviewer) in a fixed workflow needed
  ~20 rounds of fixes; moving to one agent on a maintained harness with checks in code was more
  reliable **[rep]**.
- Choice of harness was decided by the organisation's approved-tool policy **[rep]**.
- Without a reference script the agent improvises: slower, more costly **[obs]**.
- The agent trusted its own numbers and misread a result (land in front of a defence counted as
  flooded) until it viewed the figures **[obs]**.
- The built-in shell is hard to restrict; the agent once installed a package unasked; every new risk
  needs a new hook **[obs]**.
- Each software/SDK update requires re-testing all reference scripts **[rep]**.
- ~220 automated tests, verified reference scripts, end-to-end studies; each live study found errors the
  tests missed **[obs]**. Not tested by other users or against measurements **[rep]**.

## What the method would question
- **Users:** tested only by developers; who can check results without expert knowledge? (risk: users
  relying on output they can't check).
- **Execution:** sharing with other users needs sandboxing and data agreements, not only hooks.
- **TCO:** reference-script maintenance per version is the main recurring cost; name an owner.

## Transferable lessons
- Build on a maintained harness and spend effort on the domain layer.
- Enforce rules in code (hooks), not only in instructions.
- Give the agent the user's functions and one shared project state.
- Tested reference scripts give the biggest gain in reliability and cost.
- Keep skills, instructions and scripts in open formats so they can move to another harness.
