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

## C. Delivery model
- **Chosen:** (no LLM at runtime / fixed workflow with bounded LLM calls / capabilities for an existing
  agent / agent embedded in an app / agent product or custom app)
- **Why:**
- **Rejected and why:**
- **Scoping recommendation:** go / no-go / investigate — and next step

## D. Domain capabilities

| Task # | Know | Inspect | Act | Verify | Missing |
|---|---|---|---|---|---|

**Tools** (name, side-effect level, inputs/outputs, validation, permission check):

**Maintained assets** (skills, templates, reference scripts, patterns) **and owners:**

## E. Candidates

### Candidate 1: <name> (simplest feasible)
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

## F. Evaluation plan
- **Acceptance criteria:**
- **Eval set** (representative / ambiguous / failure / domain traps):
- **Who judges domain correctness:**
- **What is measured and how** (success, effort, invalid actions, cost, latency, recovery):

## G. Decision
- **Chosen candidate:**
- **Deciding factors:**
- **Assumptions to test first:**
- **Top risks and mitigations:**

| Risk | Likelihood | Impact | Mitigation | Enforced by code / advisory / human |
|---|---|---|---|---|

- **Implementation choice** (product, version, date checked):

## Change log
| Date | Change | Reason / evidence |
|---|---|---|
