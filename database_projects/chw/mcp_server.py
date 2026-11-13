"""
CHW MCP server (Path B): exposes the CHW capabilities to external MCP clients (e.g. Copilot).
The client runs its own LLM; no DLLMForge agent or LLM is started here.

    python -m database_projects.chw.mcp_server                                  # stdio (VS Code / Copilot)
    CHW_MCP_TRANSPORT=streamable-http python -m database_projects.chw.mcp_server # http://127.0.0.1:8000/mcp
"""
from pathlib import Path

from dotenv import load_dotenv

from dllmforge.database.config import load_project
from dllmforge.database.mcp_server import run_database_mcp_server

HERE = Path(__file__).parent


def main() -> None:
    # Same .env and project.yaml as run_native.py; CHW_MCP_* variables select the transport.
    load_dotenv(HERE / ".env")
    loaded = load_project(HERE / "project.yaml")
    run_database_mcp_server(loaded.project)


if __name__ == "__main__":
    main()
