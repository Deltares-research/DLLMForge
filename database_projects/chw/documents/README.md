# CHW project documents

Documents in this folder are searchable by the AI through the `search_documents` tool when
`documents.enabled: true` in `../project.yaml`. This README is excluded from the index (`exclude`).

- **Supported:** PDF (with a text layer), Markdown (`.md`) and plain text (`.txt`); subfolders are included.
- **Add here:** the official CHW manual and method papers, project reports and data descriptions provided by
  the project owner. Check licences before committing third-party PDFs; large or restricted files can stay
  local (untracked) or be referenced by an absolute path in `project.yaml`.
- **Search is by keywords (BM25)**, not by meaning: passages must contain words from the question. Scanned PDFs
  without a text layer cannot be searched. The index is built in memory each time the project is loaded.
- Answers that use documents cite them as `[file p.N]` (Markdown and text files have no page numbers).

`chw_method_overview.md` is a short example summary written for this template; replace or supplement it with
the official CHW documentation.
