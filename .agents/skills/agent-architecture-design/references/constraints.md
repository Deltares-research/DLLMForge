# Hard constraints and authority (stage B)

Ask these before designing anything. In practice they decide more architectures than technical fit
does: in the case studies behind this method, the deciding factor was usually an approved-tool policy,
where a model may run, or what data may leave the organisation.

Record each answer as **fact (source, date)** or **to verify (owner)**. Never fill in organisational
facts from memory; policies change.

## Organisational and legal

| Question | Why it matters |
|---|---|
| Which agent tools, IDE assistants, SDKs and model providers are approved for this use? | An unapproved harness or provider is not a candidate, however good. |
| Where may prompts, project data and outputs be processed (organisation tenant, region, on-premise, customer site)? | Can rule out public APIs, force a regional provider or a self-hosted model. |
| Does client or third-party data enter the system? Under which agreement? | Client IP and personal data limit models, logging and reuse of examples. |
| Is the system used in an operational setting (control rooms, real-time decisions)? | Operational use often requires local models, no external dependency and high availability. |
| Copyright / licence of sources the agent reads or produces? | Bulk extraction or redistribution may need legal review. |
| Who pays for model usage (project, product, client, user licence)? | Shapes the delivery model (user-licence tools vs hosted service). |

## Authority level per task

For every representative task from stage A, agree the highest level the system may reach **without** a
human decision:

| Level | Meaning | Typical controls |
|---|---|---|
| Advise | Explains, answers, suggests | Citations, evidence, uncertainty |
| Draft | Produces a change artifact (patch, config, script, report) that is not yet applied | Diff/preview, validation report |
| Apply | Changes files, models or project state | Approval gate, undo, scoped write access |
| Operate | Triggers runs, external actions, operational decisions | Strong approval, audit, sandbox, often out of scope |

High-impact actions need review regardless of how confident the model is. Authority is a design input:
raising it later usually changes interaction (review UI), execution (permissions, sandbox) and
domain (validators), not just a setting.

## Technical constraints

- Latency per interaction and per task; acceptable waiting for long runs.
- Budget per task / per month; who watches it.
- Scale: number of users, tasks per day, documents, concurrency.
- Required lifetime and maintainers of the solution (prototype, project deliverable, product feature).
- Connectivity: offline, intranet only, internet allowed to which services.

## Product and business (when the assistant is a feature of a product)

- Who pays: included in the product, paid add-on, or customer brings their own model/licence.
- Success metrics the business will use (adoption, support tickets, time saved, cost per user) and the
  threshold for continuing.
- Buy, partner or build; and the cost of doing nothing.
- Customer control: can customers or their administrators switch it off or restrict data use?

## Output of this stage
A short table in the decision record: constraint, value, hard/soft, source or owner, date.
Drop candidates that are known to break a hard constraint as soon as that is clear. Keep candidates
whose constraint status is still *to verify*, mark them so, and settle them in stage G, recording the
reason for any candidate dropped.
