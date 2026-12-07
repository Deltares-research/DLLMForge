# Database projects

A database project lets an LLM answer questions about one database. Most of a project is configuration and documentation, not framework code. Each project folder holds:

- `project.yaml`
- Markdown instructions
- optional `.sql` queries and documents
- `.env` for secrets
- two short entry scripts

`chw/` (Coastal Hazard Wheel, PostgreSQL/PostGIS) is the reference example. **Copy it to start a new project.**

Projects are outside the installable `dllmforge` package, so they can move to their own repositories later.

## 1. Two ways to use a project

```text
                    project.yaml + .env + *.md + queries/*.sql + documents/
                                         │
                            dllmforge.database.config.load_project()
                                         │  (Pydantic validation → DatabaseProject)
                    ┌────────────────────┴─────────────────────┐
     Path A: run_native.py                          Path B: mcp_server.py
     DatabaseAgent → SimpleAgent → LLM              MCP server (no LLM, no SimpleAgent)
     DLLMForge runs the agent loop                  the external client (e.g. Copilot) runs its own LLM
                    └────────────────────┬─────────────────────┘
                     same tools and same instruction text:
                     get_schema · list_tables · describe_table · execute_<source>_sql
                     run_saved_query (if queries:) · search_documents (if documents.enabled) · think
```

## 2. Create a new project

1. **Copy the template.**
   ```bash
   cp -r database_projects/chw database_projects/myproject
   ```
   Then delete what you don't need: `discover.py`, `queries/`, `documents/`, `tests/`.
2. **Edit `project.yaml`:**
   - `name` (lower-case slug), `title`, `description`.
   - The data sources (§3).
3. **Create `.env` from `.env.example`.** Use the new prefix: `name: myproject` gives the prefix `MYPROJECT_`. Set the database URL of a **read-only** role and the LLM settings. `.env` is git-ignored; never commit it.
4. **Write the Markdown files** (§4):
   - `instructions.md`
   - `domain_knowledge.md`
   - optional `table_notes.md` (`discover.py` prints the schema to help with this)
5. **Optionally add saved queries (§5) and documents (§6).**
6. **Update the paths in the entry scripts.** `run_native.py` and `mcp_server.py` only load files that sit next to them. Change the `python -m database_projects.chw...` lines in their docstrings and in the `project.yaml` header.
7. **Run both paths (§7).** Then add data tests under `tests/` (§8).

You don't need to write framework code. Write Python only for a capability the configuration can't express (§9).

## 3. `project.yaml` reference

All fields are validated by the Pydantic models in `dllmforge/database/config.py`:

- Unknown keys are rejected, so typos fail early.
- Relative paths resolve against the folder of `project.yaml`.
- All errors are reported together, for example:

```text
ValueError: Invalid project configuration database_projects/chw/project.yaml:
  - data_sources.0: Value error, environment variable CHW_DATABASE_URL is not set; add it to .env ...
  - queries.0.parameters: Value error, ...
```

### Top level

| Key | Required | Default | Meaning |
|---|---|---|---|
| `name` | yes | — | Slug `^[a-z][a-z0-9-]*$`. Used for the MCP server name, resource URIs (`<name>://...`) and the env prefix |
| `title` | yes | — | Human-readable title |
| `description` | yes | — | Who the assistant is and what the data covers. Goes at the top of the instructions |
| `env_prefix` | no | upper-case `name` | Prefix for the env variables in §3.6 |
| `instructions_file` | no | — | Markdown: how the AI answers |
| `domain_knowledge_file` | no | — | Markdown: terminology and interpretation rules |
| `examples_file` | no | — | Markdown: example questions with SQL |
| `data_sources` | yes (≥ 1) | — | See below |
| `queries` | no | `[]` | Saved SQL queries |
| `documents` | no | disabled | Document search |
| `agent` | no | defaults | Native agent settings |

### `data_sources[]`

| Key | Default | Meaning |
|---|---|---|
| `name` | — | `^[a-z][a-z0-9_]*$`. The SQL tool is named `execute_<name>_sql` |
| `backend` | — | `postgresql` or `sqlite` |
| `url_env` | — | **postgresql only.** The *name* of the env variable that holds the URL (not the URL itself). Its scheme must match the backend. A bare `postgresql://` uses `PGHOST`, `PGUSER` and the other `PG*` variables |
| `sqlite_path` | — | **sqlite only.** The file is opened read-only. It must exist |
| `description` | `""` | What the source contains. Shown to the AI |
| `schemas` | default schema | PostgreSQL schemas to expose. Tables are then schema-qualified |
| `tables` | all visible | Allowlist that also sets the display order |
| `table_notes_file` | — | Markdown with one `## <table>` section per table |
| `query_guidance` | `""` | Extra text appended to the SQL tool description |
| `statement_timeout_ms` | `30000` | Per-statement timeout |
| `max_rows` | `50` | Rows returned per query. Further rows are reported as truncated |
| `allow_multiple_statements` | SQLite: yes, PostgreSQL: no | Whether `;`-separated statements are allowed |

### `queries[]` (§5)

| Key | Default | Meaning |
|---|---|---|
| `name` | — | Query name, `^[a-z][a-z0-9_]*$` |
| `file` | — | `.sql` file with one SELECT/WITH statement |
| `description` | `""` | When to use it. Shown to the AI |
| `source` | the only data source | Required when there are several data sources |
| `parameters` | `{}` | `name: {type: str\|int\|float\|bool, description: ...}` |

### `documents` (§6)

| Key | Default | Meaning |
|---|---|---|
| `enabled` | `false` | Adds the `search_documents` tool |
| `paths` | `[]` | Files or folders, searched recursively. Required, and must exist, when enabled |
| `include` | `["*.pdf", "*.md", "*.txt"]` | File-name patterns |
| `exclude` | `[]` | Patterns matched against the file name or the relative path |
| `chunk_size` / `chunk_overlap` | `1000` / `200` | Passage size in characters |
| `top_k` | `5` | Default number of passages per search (1–20) |

### `agent` (native path only)

| Key | Default | Meaning |
|---|---|---|
| `temperature` | `0.1` | LLM temperature |
| `max_tool_iterations` | `8` | Maximum number of tool calls per question in text-routing mode |

These field names match the keyword arguments of `DatabaseAgent`. That's why `DatabaseAgent(project, **loaded.agent.model_dump())` works.

### Environment variables (`.env`)

`<P>` is the env prefix, for example `CHW`.

| Variable | Used by | Meaning |
|---|---|---|
| value of each `url_env` | both | Read-only database URL |
| `<P>_MODEL_PROVIDER` | native | `azure-openai` (default), `openai`, `mistral`, `deltares` or `ollama`. `deltares` and `ollama` use text-based tool routing |
| `<P>_MODEL_NAME` | native | Model or deployment. Defaults to the provider's default |
| `AZURE_OPENAI_*`, `OPENAI_API_KEY`, `DELTARES_*` | native | Provider credentials |
| `<P>_MCP_TRANSPORT` | MCP | `stdio` (default), `streamable-http` or `sse` |
| `<P>_MCP_HOST` / `_PORT` / `_PATH` | MCP | HTTP settings. Defaults: `127.0.0.1`, `8000`, `/mcp` |
| `<P>_REQUIRE_INSTRUCTIONS_ACK` | MCP | `true`: SQL tools require the version returned by `get_instructions` |
| `<P>_ENTRA_TENANT_ID`, `_ENTRA_AUDIENCE`, `_MCP_RESOURCE_URL`, `_MCP_REQUIRED_SCOPES` | MCP | Optional Entra token authentication for HTTP |

**Secrets belong only in `.env`.** `project.yaml` holds env variable *names*, never URLs or keys.

## 4. Instructions and domain knowledge: how they reach the AI

`build_database_instructions(project)` in `dllmforge/database/context.py` assembles a single text, in this order:

1. **Title and `description`**
2. **Data sources and their SQL tools**
3. **Core database rules.** These are fixed in DLLMForge: read-only, no extrapolation, show the executed SQL, cite tables and documents, state confidence.
4. **Project instructions:** `instructions.md` followed by `domain_knowledge.md`
5. **Schema:** introspected live, with `table_notes.md` merged per table. Matching is case-insensitive
6. **Examples:** `examples_file`

Both paths use this same text:
- **Native:** it is the `SimpleAgent` system message.
- **MCP:** it is returned by the `get_instructions` tool, the `<name>://instructions` resource and the `<name>_assistant` prompt. The schema is also available as `<name>://schema`, and each table-notes file as `<name>://docs/<source>`.

Guidelines:

| File | Put here | Example in CHW |
|---|---|---|
| `instructions.md` | How to answer: the order of tool use, how to present results, what to do when data is missing | Workflow steps; "say the data is not available" |
| `domain_knowledge.md` | Terminology, codes, units, interpretation rules | CHW codes, hazard levels |
| `table_notes.md` | Meaning of tables and columns, join paths, SRIDs | `## chw.decision_wheel` |

Keep the files short; they are sent with every question. Long material goes in `documents/` (§6).

## 5. Saved SQL queries

Use a saved query for SQL that is easy to get wrong, such as multi-table joins, spatial joins and unit conversions. Example: `chw/queries/management_for_code.sql`:

```sql
SELECT h.hazard, m.managementoption AS measure
FROM management.managementoptions AS mo
JOIN management.measures AS m ON m.mid = mo.mid
JOIN management.hazards AS h ON h.hid = mo.hid
WHERE upper(mo.code) = upper(:code)
ORDER BY h.hid, m.managementoption;
```

```yaml
queries:
  - name: management_for_code
    file: queries/management_for_code.sql
    description: Management measures suggested for one CHW code, listed per hazard.
    parameters:
      code: {type: str, description: "CHW code, for example TSR or PL-1"}
```

`chw/queries/country_hazard_summary.sql` is a spatial example: it joins coastline segments to country polygons with
`ST_Intersects` and measures length with `ST_Length(geom::geography)`.

All queries are exposed as **one tool**, `run_saved_query(name, parameters)`. Its description lists every query with its parameters.

**Why this is safe:**

- **At load time,** the SQL must be a single read-only SELECT/WITH statement, checked by the same `validate_read_only` used for ad-hoc SQL. Its `:name` placeholders must exactly match the declared `parameters`. A PostgreSQL cast such as `::geography` is not a placeholder.
- **At call time:**
  - Each value is converted to its declared type.
  - The values are sent as **bound parameters** (SQLAlchemy `text()` → driver parameters). They are never pasted into the SQL text, so a value like `'; DROP TABLE x; --` is just a string.
  - Unknown, missing or badly typed parameters return `ERROR: ...` to the AI.
- **During execution,** the same read-only connection, timeout and row limit apply as for `execute_<source>_sql`. The displayed SQL ends with a `-- parameters: {...}` comment for transparency.

PostGIS queries are ordinary SQL here. Spatial logic lives in the `.sql` file or in what the AI writes itself, guided by `table_notes.md`.

## 6. Document search

With `documents.enabled: true`, `load_project` builds an in-memory index of the configured files. It also adds the tool `search_documents(query, top_k)`, which returns the best-matching passages with citations: `[file.pdf p.3]` for PDFs, `[file.md]` for text files. The core rules allow the AI to use cited document passages alongside database results.

`chw/documents/README.md` explains what to put there and is excluded from the index.

**Limitations of the current implementation** (`dllmforge/document_search.py`; backlog tickets in `project_instructions/tickets/`):

| Limitation | Effect | Ticket |
|---|---|---|
| Keyword (BM25) ranking, no embeddings | Synonyms, paraphrases and questions in another language aren't matched | T5 |
| Index rebuilt in memory at every start | Fine for tens to a few hundred documents. Each process (native, MCP) builds its own | T6 |
| Text extraction via `pypdf`; fixed-size chunks | Scanned PDFs yield nothing; Markdown has no page or section citations | T7 |

## 7. Run the two paths

Run from the `DLLMForge/` folder, in an environment with `pip install -e .[database,mcp,api]`:

```bash
# Path A — native agent (needs an LLM)
python -m database_projects.chw.run_native                      # sample question
python -m database_projects.chw.run_native "Which hazard types does the CHW assess?"
python -m database_projects.chw.run_native --interactive

# Path A — ask all test questions (test_questions.yaml) and save a report in chw/answers/ (not committed)
python -m database_projects.chw.run_questions
python -m database_projects.chw.run_questions fr10-hazards refuse-delete   # only these ids

# Path A — web page (needs the "web" extra: pip install -e ".[database,mcp,api,web]"), opens http://localhost:8501
streamlit run database_projects/chw/app.py

# Path B — MCP server (no LLM here; the client brings its own)
python -m database_projects.chw.mcp_server                      # stdio
CHW_MCP_TRANSPORT=streamable-http python -m database_projects.chw.mcp_server   # http://127.0.0.1:8000/mcp
```

VS Code / Copilot (`.vscode/mcp.json`, stdio):

```json
{
  "servers": {
    "chw": {
      "type": "stdio",
      "command": "python",
      "args": ["-m", "database_projects.chw.mcp_server"],
      "cwd": "${workspaceFolder}/DLLMForge"
    }
  }
}
```

**Connection timing differs between the paths:**
- **Native:** `DatabaseAgent` connects to the database when it is created, because the schema goes into its system message.
- **MCP:** the server connects on the first schema or SQL call.

Both scripts deliberately repeat the same three setup lines (`load_dotenv`, `load_project`, then the agent or the server). This keeps each entry point readable on its own.

## 8. Database tests

Following BOIRQ's `src/queries/` approach, `chw/tests/` holds pytest tests that run against the real database, without an LLM:
- **`chw` fixture:** the configured data source.
- **`query(sql)` fixture:** applies the same read-only checks as the agent.

The tests are skipped when `CHW_DATABASE_URL` is not set. They are not part of the default DLLMForge test run.

```bash
pytest database_projects/chw/tests -v
```

Add a data test once the owner has confirmed an answer:

```python
def test_fr10_hazard_levels(query):
    row = query("SELECT geological_layout, ecosystem_disruption, gradual_inundation, salt_water_intrusion, "
                "erosion, flooding FROM chw.decision_wheel WHERE code = 'FR-10'").rows[0]
    assert row == ("Flat hard rock", "1", "3", "2", "1", "2")   # cells are returned as text
```

## 9. Python API without YAML

The YAML loader only builds ordinary objects, which you can also build in code. This is how to add a capability that configuration can't express. Such a capability is a plain function with a docstring; a SQL capability calls `run_sql` so the safety checks still apply:

```python
from dllmforge.database import DatabaseProject, DataSource, SQLAlchemyBackend, run_sql
from dllmforge.database.agent import DatabaseAgent                 # Path A
from dllmforge.database.mcp_server import run_database_mcp_server  # Path B

source = DataSource(name="chw",
                    backend=SQLAlchemyBackend("postgresql+psycopg://reader@host/chw", schemas=["chw"]),
                    description="Coastal Hazard Wheel database",
                    domain_notes_path="table_notes.md")


def codes_with_erosion_level(level: int) -> str:
    """CHW codes whose erosion hazard level (1-4) equals the given level."""
    return run_sql(source, "SELECT code FROM chw.decision_wheel WHERE erosion = :level ORDER BY code",
                   {"level": level})


project = DatabaseProject(name="chw", title="Coastal Hazard Wheel", description="You are an assistant for ...",
                          data_sources=[source], instructions=open("instructions.md").read(),
                          extra_capabilities=[codes_with_erosion_level])

answer, steps = DatabaseAgent(project, model_provider="azure-openai").ask("Which coastal types have very high erosion?")
# or: run_database_mcp_server(project)
```

To mix the two, start from YAML and append your own function:

```python
loaded = load_project("project.yaml")
loaded.project.extra_capabilities.append(codes_with_erosion_level)
```

## 10. What is implemented and what is not

| Implemented | Not implemented (see `project_instructions/tickets/T5`–`T15`) |
|---|---|
| YAML + `.env` configuration with Pydantic validation | Semantic (embedding) search; a persistent index |
| PostgreSQL/PostGIS and SQLite backends, read-only, with timeouts and row limits | Saved-query parameter types other than `str`/`int`/`float`/`bool` |
| Saved `.sql` queries with bound parameters | Instruction acknowledgement for `run_saved_query` and `search_documents` |
| BM25 document search (PDF, Markdown, text) | Declaring `pydantic`/`PyYAML` as dependencies in `setup.cfg` |
| Native agent (native tool calling and text routing) and MCP server (stdio, HTTP, SSE) | Automated tests for config, queries and document search |
| CHW example and its database tests (checked against the live database) | Review of the CHW content by the project owner |
