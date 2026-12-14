# Case: structured data extraction from scientific literature

**Users:** researchers building a global dataset from many thousands of papers and reports.
**Status:** prototype / pilot.

## Problem
Relevant measurements are buried in unstructured documents (text, tables, figures, maps). Manual
digitisation is far too expensive.

## Decisions as built
- **Delivery:** fixed pipeline + web viewer + human review queue.
- **Orchestration:** sequential, code fixes the order: literature search → LLM screening of abstracts →
  PDF acquisition → parsing → LLM text and vision extraction (schema-constrained, values verbatim) →
  deterministic post-processing (units, grounding check "is the value on the cited page?", de-duplication,
  geocoding). The LLM makes bounded decisions only.
- **Domain:** provenance on every value (paper, PDF fingerprint, page, model and extractor version).
- **Execution:** hosted model in the organisation's cloud tenant; **raw model responses stored**, so
  post-processing can be improved and re-run without new model calls; cost guardrails (daily document
  limit).
- **Interaction:** batch; reviewers check samples against the PDF.

## What happened
- A free-running agent harness was considered and rejected on cost. The team kept it as a possible
  option for documents the pipeline fails on, but only if the failed items turn out to need it; a
  review queue is the default **[rep]**.
- Main risks: runaway cost, copyright of sources, trust in accuracy **[rep]**.
- Evaluation by sampled human checks reporting precision/recall **[rep]**.

## What the method would question
- **Constraints:** copyright/licence of sources is a hard constraint; get legal review before scaling.
- **Evaluation:** define the sampling plan and target precision/recall before the full run.

## Transferable lessons
- Start simple and cheap; expand when a need is shown.
- Version and catalogue agent outputs; keep raw responses for re-processing.
- Deterministic post-processing makes LLM output checkable and re-runnable.
