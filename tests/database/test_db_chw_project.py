"""CHW project configuration (offline: building the project opens no connection)."""
from pathlib import Path

from dllmforge.database import SQLAlchemyBackend, build_database_instructions
from dllmforge.database.config import load_project

CHW_YAML = Path(__file__).resolve().parents[2] / "database_projects" / "chw" / "project.yaml"


def test_load_chw_project_from_yaml(monkeypatch):
    monkeypatch.setenv("CHW_DATABASE_URL", "postgresql://reader:secret@db.invalid/chw")
    loaded = load_project(CHW_YAML)
    project = loaded.project
    source = project.data_sources[0]
    assert project.name == "chw" and project.env_prefix == "CHW"
    assert source.tool_name == "execute_chw_sql"
    assert isinstance(source.backend, SQLAlchemyBackend) and source.backend.dialect == "postgresql"
    assert source.backend.schemas == ["chw", "management", "sids_product_ai", "public"]
    assert source.domain_notes_path is not None and source.domain_notes_path.name == "table_notes.md"
    assert "secret" not in repr(source.backend)
    text = build_database_instructions(project, include_schema=False)
    assert "Coastal Hazard Wheel" in text and "geography" in text and "Gradual inundation" in text
