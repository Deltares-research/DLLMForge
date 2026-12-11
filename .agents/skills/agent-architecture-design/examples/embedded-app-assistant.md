# Case: assistant embedded in an engineering desktop application

**Users:** geotechnical engineers drawing and editing cross-section schematisations and running
stability calculations. **Status:** prototype, demos.

## Problem
Building and editing schematisations by hand is slow. Simple edits ("add a 2 m berm", "remove redundant
points") are tedious for people and easy for an agent; later, design tasks ("reach safety factor X").

## Decisions as built
- **Delivery:** chat panel inside the existing desktop application.
- **Domain:** MCP server (separate process) → named pipe → bridge inside the application that turns each
  request into an **existing domain command**, run through the app's command manager: validated,
  undoable, canvas updated. Fine-grained tools (move/add/remove points) instead of delete-and-recreate.
  Domain background in the system prompt.
- **Orchestration:** single agent via a vendor agent SDK; model selectable (auto-routing, cheaper or
  stronger model, or bring-your-own model endpoint).
- **Interaction:** approval required for tools that change data; read-only tools run without asking;
  current selection and "user edited by hand since last step" notes sent to the agent; tool calls,
  reasoning and usage shown.
- **Execution:** built-in code/file tools of the host disabled; shell kept on for geometric
  calculations; log of tool calls and errors.

## What happened
- With code tools on, the agent searched the app's own source code; turning them off fixed it **[obs]**.
- Approval for every call (incl. read-only) made prompts noise; restricted to data-changing tools **[obs]**.
- Editing the project file directly instead of via the app made validation and viewing tedious **[obs]**.
- The model only "sees" geometry as JSON; spatial reasoning is error-prone, so it is pushed to compute
  with scripts **[obs]**.
- Long calculations block the chat turn; no progress updates **[obs]**.
- Adding a tool touches ~4 files (command, bridge, MCP tool, catalog) **[obs]**.
- Local small models worked but were much slower **[obs]**. No systematic evaluation yet **[rep]**.

## What the method would question
- **Execution:** "approve for session" on the shell gives open-ended code execution; disable or sandbox.
- **Interaction:** long-running calculations need jobs with progress and cancellation, not a blocking turn.
- **Evaluation:** benchmark schematisations with expected results; compare cost per task across models.

## Transferable lessons
- Reuse the application's command and undo layer as the tool back end: safety and reversibility for free.
- Domain context matters as much as tool signatures.
- Approval only for data-changing tools; tell the agent about manual user edits.
- Keep the chat component vendor-independent; the MCP tool layer works with any host.
