# Runnable orchestration examples (hydrology training)

The public training repository
[LLMs-Agentic-Workflows-in-Hydrology-Training](https://github.com/Deltares-research/LLMs-Agentic-Workflows-in-Hydrology-Training/tree/main/exercises/03_agentic_workflows)
(MIT licence) runs the same hydrological model task through architectures of increasing complexity.
Use it to *see* the orchestration patterns from {doc}`orchestration` work and compare their cost and
behaviour. All exercises share one code base, a Streamlit app and a notebook. Diagrams of each
architecture are in its
[docs/figures](https://github.com/Deltares-research/LLMs-Agentic-Workflows-in-Hydrology-Training/tree/main/exercises/03_agentic_workflows/docs/figures)
folder; the skill's draw.io patterns ({doc}`architecture_diagrams`) use the same legend. The course
compares architectures on LLM calls, tokens, time, cost, quality and guarantees, the same columns as
the option comparison in {doc}`evaluation`.

```{important}
These exercises show **orchestration only**. They use a training setup: one domain model, a
course web app, and simple tool contracts. They do not show how to decide the interaction surface for real
users, hard organisational constraints, execution and governance (identity, approvals, monitoring,
ownership), or an evaluation set. Don't copy one as a complete design; use the method to decide which
pattern, if any, your case needs.
```

| Exercise | Pattern | Shows | Leaves out / watch for |
|---|---|---|---|
| A0 | Fixed workflow, one bounded LLM call | Code fixes the order; the LLM only maps a question to bounded parameter changes | The simplest candidate; often enough. Compare everything else against it |
| A1 | Single agent (ReAct) with tools | The model chooses tool calls for a what-if question | No review surface or acceptance step for real users |
| A2 | Generator–critic loop | Iterative calibration with a critic | Needs a measurable criterion; loop cost and stopping rules |
| A3 | Director with subagents, human-in-the-loop | Allow-listed scenarios, clarification, plan approval, specialist subagents | Justify each subagent by a named failure of A1; approval UX is a demo, not a review contract |
| A4 / A4m | Agent harness + skills, code execution (two vendors) | The agent writes and runs code in its own workspace; like-for-like harness comparison | Code execution runs only in an isolated course container; see {doc}`execution_governance` before using this pattern |
| A5 | Composed: router to plain LLM / agent / harness, human check if unsure | Mixing patterns inside your own framework | Most moving parts; highest maintenance |

**Dependencies** (in the training repo, not in DLLMForge): Julia with the hydrological model
server, LangGraph, an agent SDK and a second vendor's coding agent for A4/A4m, Streamlit, and a
container for code-writing agents. DLLMForge does not install these.
