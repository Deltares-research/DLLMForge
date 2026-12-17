# Agent architecture decision: <project / application name>

| | |
|---|---|
| Status | draft / scoping complete / proposed / accepted / superseded |
| Depth | scoping / full design |
| Decision owner | |
| Reviewers | |
| Last updated | YYYY-MM-DD |
| Revisit when | e.g. new user group, higher authority level, new model/hosting policy, eval criteria missed |

Evidence tags: **[obs]** observed/measured, **[rep]** reported, **[asm]** assumption, **[verify: owner]**
organisational fact still to confirm.

## A. Work and users
- **Users and where they work:**
- **What users can check / who accepts results:**
- **Representative tasks** (3–5):

| # | Task | Input | Output | Baseline today | Success + evidence |
|---|---|---|---|---|---|
| 1 | | | | | |

## B. Constraints and authority

| Constraint | Value | Hard/soft | Source / owner | Date |
|---|---|---|---|---|
| Approved agent tools / SDKs | | | | |
| Model providers and processing location | | | | |
| Client / sensitive data | | | | |
| Operational setting | | | | |
| Budget / cost owner | | | | |
| Latency, scale, lifetime | | | | |

| Task # | Max authority without human decision (advise / draft / apply / operate) | Who approves above that |
|---|---|---|

## Steps and freedom (confirmed by the user before options)

Columns, in plain words:
- **Step:** task # + short step name; use the same IDs in the chat and the record.
- **All variants writable in advance?** Can a function with parameters cover every case, or must
  functions be adapted per case?
- **Next step depends on result?** Can you only decide what to do next after seeing this step's
  output? (No = fixed order.)
- **When it finds nothing / fails:** stop, widen, try another way, or ask.
- **New code at runtime?** Must new or adapted code be written and run while the task runs?
- **Guarantee needed:** fixed order, approval, audit trail, cost cap, testable in isolation.
- **Level:** follows from the answers. Not writable in advance + adapted code → a step that can write
  and run code, not a typed-tools agent.

| Task # | Step | All variants writable in advance? | Next step depends on result? | When it finds nothing / fails | New code at runtime? | Guarantee needed | Level (code / plain LLM / agent with tools / harness / human) | Confirmed |
|---|---|---|---|---|---|---|---|---|

## C. Delivery model
*What we ship to users and whether it contains an agent at all (not which LLM).*

**Options**

| Option | What it is | Pros | Cons | Guarantees | Rough calls / cost / time | Maintenance |
|---|---|---|---|---|---|---|
| 1 (simplest) | | | | | | |
| 2 | | | | | | |
| 3 (if justified: most autonomous) | | | | | | |

- **Recommended:** … — **would change if:** …
- **User's choice:**
- **Runtime** (if any step is agent/harness: harness SDK / framework / own loop / composed) and why:
- **Rejected and why** (including ideas the user named that were not kept):
- **Diagram(s):** `diagrams/<option>.drawio` — text flow: `… → … → …`
- **Scoping recommendation:** go / no-go / investigate — and next step

## D. Domain capabilities

| Task # | Know | Inspect | Act | Verify | Missing |
|---|---|---|---|---|---|

**Tools** (name, side-effect level, inputs/outputs, validation, permission check):

**Maintained assets** (skills, templates, reference scripts, patterns) **and owners:**

## E. Candidates

### Candidate 1: <name> (simplest feasible)
- Diagram: `diagrams/<name>.drawio`
- Stack (pattern · harness · framework/runtime · tools · model · surface):
- Domain:
- Interaction (surface, review contract, autonomy):
- Orchestration (control flow, agent organisation, mechanisms):
- Execution & governance (location, permissions, isolation, cost, logging, versioning):
- Ownership (shared / product / project):
- TCO notes (build, run, maintain, review effort):
- Risks:

### Candidate 2: <name>
...

| Criterion | Candidate 1 | Candidate 2 | Candidate 3 |
|---|---|---|---|
| Meets hard constraints | | | |
| Expected task success | | | |
| User review effort | | | |
| Build effort | | | |
| Run cost | | | |
| Maintenance of domain assets | | | |
| Main risk | | | |

**Estimated comparison** (measure the same columns in the prototype; see `references/evaluation.md`)

| Candidate | LLM calls | Tool calls / model runs | Tokens | Time (LLM / tools / other) | Cost per task | Quality (1–5) | Guarantees |
|---|---|---|---|---|---|---|---|

## F. Evaluation plan
- **Acceptance criteria:**
- **Eval set** (representative / ambiguous / failure / domain traps):
- **Who judges domain correctness:**
- **What is measured and how** (success, effort, invalid actions, cost, latency, recovery):

## G. Decision
- **Chosen candidate** (by the user):
- **Deciding factors:**
- **Assumptions to test first:**
- **Top risks and mitigations:**

| Risk | Likelihood | Impact | Mitigation | Enforced by code / advisory / human |
|---|---|---|---|---|

- **Implementation choice** (product, version, date checked):

## Change log
| Date | Change | Reason / evidence |
|---|---|---|
