"""
Phase 1 discovery: read-only inventory of the CHW database, to write table_notes.md and the tests in tests/.

    python -m database_projects.chw.discover > database_projects/chw/NOTES.md

Uses the same read-only SQLAlchemyBackend as the agent; nothing is written to the database.
"""
from pathlib import Path

from dotenv import load_dotenv

from dllmforge.database.backends import SQLAlchemyBackend
from dllmforge.database.config import load_project
from dllmforge.database.schema import render_tables

HERE = Path(__file__).parent

QUERIES = {
    "Server": ("SELECT version() AS postgres, "
               "(SELECT extversion FROM pg_extension WHERE extname = 'postgis') AS postgis"),
    "Schemas (non-system)": """
        SELECT n.nspname AS schema, count(c.oid) AS relations
        FROM pg_namespace n LEFT JOIN pg_class c ON c.relnamespace = n.oid AND c.relkind IN ('r','v','m','p','f')
        WHERE n.nspname NOT IN ('pg_catalog', 'information_schema') AND n.nspname NOT LIKE 'pg_toast%'
          AND n.nspname NOT LIKE 'pg_temp%'
        GROUP BY n.nspname ORDER BY n.nspname""",
    "Geometry columns": """
        SELECT f_table_schema, f_table_name, f_geometry_column, type, srid, coord_dimension
        FROM geometry_columns ORDER BY 1, 2, 3""",
}


def main() -> None:
    load_dotenv(HERE / ".env")
    project = load_project(HERE / "project.yaml").project
    backend = project.data_sources[0].backend
    assert isinstance(backend, SQLAlchemyBackend) and backend.dialect == "postgresql"
    backend.max_rows = 500
    print(f"# CHW discovery (schemas: {', '.join(s or 'default' for s in backend.schemas)})\n")
    for title, sql in QUERIES.items():
        print(f"## {title}\n\n```\n")
        try:
            print(backend.execute(sql).to_text())
        except Exception as exc:  # e.g. PostGIS not installed or no privilege
            print(f"ERROR: {exc}")
        print("```\n")
    print("## Tables in exposed schemas\n\n```")
    print(render_tables(backend.describe_tables()))
    print("```")


if __name__ == "__main__":
    main()
