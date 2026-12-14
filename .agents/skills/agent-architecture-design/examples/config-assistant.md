# Case: configuration assistant for a forecasting platform

**Users:** configurators of an operational forecasting platform (XML configuration across many
cross-referencing files). **Status:** prototype, tried by 2–3 users.

## Problem
Configuration is repetitive, template-driven and error-prone (cross-file references, naming). Juniors
face a steep learning curve; seniors spend time on low-level editing; documentation is incomplete, so
questions go to developers.

## Decisions as built
- **Delivery:** custom web application (chat only).
- **Domain:** "patterns" (required variables per configuration type, built from expert experience and
  past projects) and a project "blueprint" of collected values; templates; **deterministic Python
  writer**; validation before and after writing.
- **Orchestration:** one LLM in a code-driven slot-filling loop: filter prose → LLM parses intent →
  fill variable slots → LLM asks for missing data → repeat until the blueprint has no gaps → writer.
  Code decides when the loop ends; the LLM never writes configuration files.
- **Interaction:** chat; no file view; users download files to inspect them.
- **Execution:** hosted frontier model in the organisation's cloud tenant (fast enough; a self-hosted
  model was too slow) **[rep]**.

## What happened
- High reproducibility and low cost **[rep]**; accuracy limited by pattern quality **[rep]**.
- Patterns must be complete (cover all options) and flexible (not force one structure); building and
  maintaining them is slow and costly **[rep]**.
- Custom UI/UX is a large maintenance load **[rep]**.
- Prompt injection rated high risk for a hosted chat app **[asm]**.

## What the method would question
- **Interaction:** configurators are repository users. A chat-only surface without diffs makes review
  hard; an IDE with diffs and validation output fits them better (stage A).
- **Delivery model:** "capabilities for an existing agent" (skills with guidance, example files, and a
  validation script calling the platform's CLI) was considered but not prototyped; it removes the custom
  UI cost. The team now leans this way **[rep]**.
- **TCO:** pattern maintenance was not counted when choosing the design.
- **Evaluation:** no eval set; pattern quality is the main risk, so evals should target coverage of
  configuration variants.

## Transferable lessons
- Let the LLM collect and select; let code write structured artifacts.
- Prototype several candidate architectures early on a fixed set of use cases, rather than investing in
  one **[rep]**.
- Hold regular architecture reviews to challenge assumptions **[rep]**.
