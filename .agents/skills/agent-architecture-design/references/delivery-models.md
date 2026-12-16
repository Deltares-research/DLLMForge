# Delivery models: is an agent needed, and what do we ship? (stage C)

**Delivery model** = what we ship to users and whether it contains an agent at all. It is *not* the
choice of LLM. Explain it in these words when you first ask about it.

Decide this before choosing orchestration patterns, and only after the user has confirmed the step
table (SKILL.md, "Steps and freedom"): the levels chosen per step largely decide the delivery model.
The question is not "which agent?" but "what is the smallest thing we can ship that makes the users'
tasks better, within the constraints?"

## Options

| Model | What you ship | Fits when | Watch out for |
|---|---|---|---|
| **1. No LLM at runtime** | Better software: scripts, CLI, templates, validators, GUI | The task is well defined and deterministic code can do it; LLMs may still help *build* it | Teams adding an LLM because it is available, not because the task needs it |
| **2. Fixed workflow with bounded LLM calls** | A pipeline or app; code fixes the order, the LLM makes narrow decisions with schema-checked output | Repeatable tasks at volume (extraction, classification, slot-filling), cost and reproducibility matter. Also question answering over documents (retrieve, then answer with citations; often called RAG) | Rigid when inputs vary a lot; needs good handling of failed items. For document Q&A: retrieval quality and source versions, not the model, usually limit answers |
| **3. Capabilities for an existing agent** | Skills, MCP server/tools, instructions, reference scripts, used inside an agent users already have (IDE assistant, CLI agent, chat) | Users already work in a supported agent tool; tasks are open-ended but domain-specific | You don't control the agent loop, model, UI or logging; capabilities must be robust to different hosts |
| **4. Agent embedded in an existing application** | An assistant panel in your product that calls the application's own commands | The product already has a command/undo layer and users work in its GUI | Keeping tools in sync with the application; long-running operations in a chat turn |
| **5. Agent product / custom application** | Your own UI + agent runtime (harness or framework) + domain services | Users are not developers, need a guided domain UX, or work must run hosted/long-running/multi-user | You own UI, auth, hosting, security, operations and maintenance |

Models combine. Example: model 3 (domain skills and tools) as the base, later reused inside model 5.
Building capabilities first is often the cheapest way to learn whether a product is justified.

## Questions to ask
1. Could a non-LLM improvement (template, script, validator, better docs) solve most of the problem?
2. Is the path through the task fixed, or does it depend on what is found along the way?
3. Where do users already work, and can that tool be extended with skills or tools?
4. Do users need to inspect intermediate artifacts (files, maps, model state)? Does an existing tool
   already show them?
5. Who would own and operate a hosted product, and for how long?
6. Do the hard constraints (stage B) rule out any model, e.g. the approved agent tool cannot use the
   required model location?

## Observed patterns (from case studies; see `examples/`)
- A team that built a multi-agent custom harness later moved to one agent on a maintained harness and
  moved checks into code; reliability work dropped. *(reported)*
- Several teams delivered tools or skills into an approved IDE agent instead of building a product;
  fastest route to a usable prototype, but evaluation and logging depend on the host. *(reported)*
- A chat-only custom web app with no file view made users download outputs to check them; the team is
  reconsidering skills in an IDE. *(reported)*
- A batch extraction task used a fixed pipeline and rejected a free-running agent on cost. Failed items
  go to human review; an agent for them is only considered if that queue shows a need. *(reported)*

## Output of this stage
Chosen delivery model(s) with reasons, and the models rejected and why. For a scoping session, also a
go / no-go / investigate recommendation.
