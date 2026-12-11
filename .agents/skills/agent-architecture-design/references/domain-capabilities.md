# Domain capabilities: know → inspect → act → verify (stage D)

What can the system know, inspect, do and verify in this domain? This perspective usually has the
largest effect on quality and cost. Work through it per representative task.

## Capability map

| Need | Mechanism | Questions |
|---|---|---|
| **Know** procedures and conventions | Versioned instructions, skills, checklists | Which procedures do experts follow? Where are they written down? Who keeps them current? |
| **Know** documentation and examples | Search/retrieval with citations and version filters; full-text search is often enough | Which versions apply? Can answers cite the source? |
| **Know** worked examples | Tested reference scripts, templates, example projects | Are examples tested against the current software version? Are any client IP? |
| **Inspect** exact project structure | File search, parsers, indexes, dependency queries | Are identifiers and cross-references exact? (semantic search is poor at exact IDs) |
| **Inspect** structured or live data | Typed API / database tools | What is the source of truth for current state? |
| **Act** on the domain | Narrow tools with typed inputs and explicit effects; or deterministic generators fed by collected parameters | Can the LLM choose parameters while code writes the artifact? |
| **Verify** correctness | Syntax, schema, reference, behavioural and domain checks; run the model; compare to reference cases | What can each check establish, and what can it not? Who judges domain plausibility? |
| **Remember** task and project context | Explicit task state; selective persistent memory | What must survive a session? What must not? |

Choose the mechanism for the information need. MCP is an interface protocol, not a retrieval strategy
or a validator.

## Design guidance
- **Let the LLM choose, let code produce.** For structured artifacts (configs, model input, schemas),
  having the LLM collect and select parameters while deterministic code writes the file is usually more
  reliable and cheaper than free-form generation.
- **Reuse the application's own command layer** where one exists. Calling the same validated, undoable
  commands as the user gives validation, undo and UI updates for free.
- **Give the agent the user's functions.** If agent and user change the same project state through the
  same functions, the UI and the agent never disagree.
- **Fine-grained, explicit tools.** Prefer small edit tools with explicit identifiers over
  delete-and-recreate or tools with many optional arguments; they are safer, easier to approve and can
  run in parallel.
- **Software-correct is not domain-correct.** Code that runs and passes tests can still encode wrong
  physics or a misread result. Plan domain checks and expert review, not only software tests.
- **Make results answer the domain question.** An agent that reports "area flooded" may include land in
  front of a defence; outputs should be split along the lines the domain cares about.
- **Make applications agent-operable.** A text interface (CLI, scripts) over one domain model makes an
  application testable and usable by any agent.
- **Count maintenance.** Patterns, templates, reference scripts and tool wrappers must be updated with
  every software version. Record who maintains each asset.

## Domain tool contract
For every tool that acts or reads exact data, specify:
- input/output schema; allowed resources; side effects (none / draft / apply / operate)
- validation errors returned to the agent in a form it can act on
- provenance and software/data version in the output
- timeout and retry behaviour; job IDs for long work
- permission check **at execution time**, not only in the prompt

## Output of this stage
Per task: the capability map (filled), missing capabilities, the tool list with side-effect level, and
the maintained assets with an owner.
