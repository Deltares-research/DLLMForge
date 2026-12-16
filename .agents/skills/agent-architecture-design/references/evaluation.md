# Evaluation plan (stage F)

Define how you will know the chosen candidate works **before** building most of it. A demo that looks
good is not evidence.

## Acceptance criteria
State per representative task:
- **Task success:** what counts as a correct, useful outcome (domain-correct, not only runs).
- **User effort:** time and corrections compared with the baseline without the tool.
- **Invalid actions:** rate of wrong or unsafe actions, and whether checks catch them.
- **Cost and latency:** per task, measured from usage data.
- **Recovery:** behaviour on failures, ambiguous requests and missing data.

## Build an eval set
Start with 10–30 cases; grow it with every real failure.
1. **Representative tasks** from stage A, with expected outcome or acceptance checks.
2. **Ambiguous requests** where the right behaviour is to ask.
3. **Failure cases:** missing data, conflicting inputs, out-of-scope requests, prompt-injection attempts
   in documents, tool errors, long-running steps.
4. **Domain traps:** cases where a plausible answer is wrong (unit mix-ups, misclassified areas, wrong
   version of a manual).

## Who judges
- Code checks for what can be checked (schema, references, model runs, comparison with reference cases
  within tolerance).
- Domain experts for plausibility; record their verdicts so they become regression cases.
- For data extraction at scale: check a statistically meaningful sample and report precision/recall.

## Kinds of evidence
- Automated tests of tools and hooks (software correctness).
- End-to-end runs on real studies; each one tends to reveal errors automated tests miss.
- Comparison with results produced by experts without the tool.
- Usage logs: cost, tool calls, failures.
- Pilot users other than the developers, on their own tasks.

Tag every claim in the decision record: *observed* (measured), *reported* (someone's experience),
*assumption* (not yet tested).

## Comparing options
Use one table for all options, with the simplest option as the baseline. Estimate orders of magnitude
in stage E; measure the same columns in the prototype on the same eval tasks.

| Option | LLM calls | Tool calls / model runs | Tokens (in / out / cache) | Time (LLM / tools / other) | Cost per task | Quality (domain judge, 1–5) | Guarantees |
|---|---|---|---|---|---|---|---|
| Baseline (simplest) | | | | | | | |
| Option 2 | | | | | | | |

- Run each task several times: variation between runs of the same task is part of the result,
  especially for agents and harnesses.
- Quality is judged by a domain expert, not by the token count. Tokens, time and cost come from logs.
- "Guarantees" lists what is enforced by structure (fixed order, approval, allow-list, audit trail),
  not by the model.

## When results miss the criteria
Diagnose which perspective failed (see SKILL.md, "Loop after prototyping") and change that, then
re-run the relevant part of the eval set. Don't add agents by default.
