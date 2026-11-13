"""
Fixtures for CHW database tests (BOIRQ ``src/queries`` style: real database, no LLM).

The tests use the same ``.env`` and ``project.yaml`` as ``run_native.py`` and ``mcp_server.py``. They are skipped
when ``CHW_DATABASE_URL`` is not set, and they are not part of the default DLLMForge test run (``testpaths``):

    pytest database_projects/chw/tests -v
"""
import os
from pathlib import Path

import pytest
from dotenv import load_dotenv

from dllmforge.database import DataSource, QueryResult, validate_read_only
from dllmforge.database.config import load_project

CHW_DIR = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def chw() -> DataSource:
    """The configured CHW data source (read-only backend from project.yaml)."""
    load_dotenv(CHW_DIR / ".env")
    if not os.getenv("CHW_DATABASE_URL"):
        pytest.skip("CHW_DATABASE_URL is not set (see database_projects/chw/.env.example)")
    return load_project(CHW_DIR / "project.yaml").project.data_sources[0]


@pytest.fixture(scope="session")
def query(chw):
    """``query(sql) -> QueryResult``: the agent's read-only checks and limits; cells are returned as text."""

    def run(sql: str) -> QueryResult:
        (statement, ) = validate_read_only(sql, chw.backend.dialect, allow_multiple=False)
        return chw.backend.execute(statement)

    return run


@pytest.fixture(scope="session")
def saved_query(chw):
    """``saved_query(name, **parameters) -> str``: runs a saved query from project.yaml like the agent's tool."""
    load_dotenv(CHW_DIR / ".env")
    project = load_project(CHW_DIR / "project.yaml").project
    tool = next(c for c in project.extra_capabilities if getattr(c, "__name__", "") == "run_saved_query")
    return lambda name, **parameters: tool(name, parameters)
