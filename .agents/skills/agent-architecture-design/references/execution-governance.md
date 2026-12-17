# Execution and governance (stage E, all candidates)

This perspective cuts across the others. For each candidate, decide what is **enforced** by code or
infrastructure, what is **advisory** (prompts, instructions), and what needs **human acceptance**.

## Decisions

### Where it runs
- Local (user machine), organisation-hosted, cloud, customer site, or hybrid (local tools + remote model).
- Model location: provider API, organisation tenant, self-hosted. Check against stage B.
- Can the domain layer (skills, tools, scripts) move to another harness or model? Prefer open formats.

### Identity and permissions
- Whose identity do tools run under? User, service account, per-project token?
- Which files, drives, networks and services can the agent reach? Deny by default; allow the project
  folder and known services.
- Which built-in tools of the host are on? Disable what is not needed (e.g. code search over the
  application's own source, package installation). A general shell is powerful and hard to restrict.
- Are permissions checked when the action executes, not only described in the prompt?

### Isolation
- Sandbox or container for code execution; separate processes for fragile tools (meshing, solvers) so
  a crash doesn't take down the app.
- Each run in its own folder with inputs, outputs and log.
- Treat external content (web pages, papers, user files) as data, never as instructions
  (prompt-injection risk).

### When the agent writes and runs code
Moving a step from typed tools to generated code (a harness, or a sandboxed code tool) moves the
guarantees too:
- **Enforcement moves from the tool to the sandbox.** A typed tool can inject a rule (e.g. a data
  cutoff date, read-only access). Generated code can't be trusted to follow it, so the sandbox must
  make violations impossible: only pre-sliced or allowed data in the workspace, no network, no
  credentials, a call/time budget via hooks or limits.
- **Checks prove less.** A citation check confirms that a number appears in the evidence, not that the
  generated code computed it correctly. Mark findings from generated code as *exploratory*, keep the
  scripts with the trace, show them next to the findings, and re-run them deterministically or have
  them reviewed before trusting them.
- **Keep the verified path separate.** Where possible, let verified code produce the core evidence and
  the generated code only extend it, so the output still has a trusted baseline.

### Autonomy and approvals
- Approval policy per side-effect level (see `constraints.md`): advise / draft / apply / operate.
- User-selectable autonomy levels; safe default for new users.
- Undo and audit trail for every applied change.

### Long-running work and recovery
- Jobs with IDs, progress, cancellation, timeouts; don't block an interactive turn on hour-long runs.
- What happens on failure: retry limits, escalate to user, resume from checkpoint?
- Cost effects of long waits (e.g. prompt caches expire).

### Cost control
- Budget per task/user; pause or cap thresholds; cheaper default model with opt-in stronger model.
- Store raw model responses so downstream processing can be re-run without new model calls.
- Measure cost per task from real usage data, not estimates.

### Observability and evidence
- Log prompts, tool calls with arguments, model choice, errors, cost, and results.
- Development tracing (graph/agent tracing tools) vs production audit logs: decide both.
- Provenance on outputs: source, software/model/prompt version.

### Versioning and maintenance
- Pin versions of the software the tools wrap; re-run reference scripts/tests after each update.
- Version skills, prompts, patterns and templates with the code; review changes like code.
- Generated skills or memory from past sessions: test and review before trusted reuse.

### Ownership and reuse
Split components by who should own them:
- **Generic / shared platform** (model connections, chat window components, observability, hosting,
  local model service).
- **Product-specific** (domain tools, skills, validators, product prompts) — product team.
- **Project-specific** (project workflow, client data, client examples).
Name an owner, funding and maintenance plan for each; a prototype without an owner should be scoped as
an experiment.

### Security checklist
- Prompt injection via chat or documents
- Uncontrolled code execution
- Generated code that bypasses rules typed tools enforced (data cutoff, allowed data, network)
- Numbers from generated code presented as verified
- Data leaving the allowed boundary (model provider, logs, telemetry)
- Unintended changes to files or models
- Credentials in prompts, logs or repositories
- Runaway cost
- Users trusting output they cannot check

## Output
Per candidate: execution location, permission model, isolation, approval/autonomy, long-running job
handling, cost controls, logging, versioning, ownership table, and top risks with mitigations.
