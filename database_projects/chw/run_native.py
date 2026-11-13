"""
CHW native agent (Path A): DLLMForge runs the LLM workflow (DatabaseAgent configures SimpleAgent).

    python -m database_projects.chw.run_native                         # sample question
    python -m database_projects.chw.run_native "How many segments ...?" # your question
    python -m database_projects.chw.run_native --interactive           # chat loop
"""
import sys
from pathlib import Path

from dotenv import load_dotenv

from dllmforge.database.agent import DatabaseAgent
from dllmforge.database.config import load_project

HERE = Path(__file__).parent
SAMPLE_QUESTION = "Which tables does the CHW database contain, and what does each of them describe?"


def main() -> None:
    # 1. Secrets and environment-specific settings (database URL, LLM provider/keys).
    load_dotenv(HERE / ".env")
    # 2-3. Validate project.yaml (Pydantic) and build the DatabaseProject; no connection is opened yet.
    loaded = load_project(HERE / "project.yaml")
    # 4. Native agent; provider/model come from CHW_MODEL_PROVIDER / CHW_MODEL_NAME.
    agent = DatabaseAgent(loaded.project, **loaded.agent.model_dump())

    args = sys.argv[1:]
    if args == ["--interactive"]:
        agent.run_interactive()
        return
    question = " ".join(args).strip() or SAMPLE_QUESTION
    # 5. Ask.
    answer, steps = agent.ask(question)
    # 6. Print the tool calls, executed SQL and answer.
    print(f"Question: {question}")
    for step in steps:
        print(f"\n[{step.tool}] {step.args or ''}")
        for sql in step.details.get("sql", []):
            print(sql)
    print(f"\n{answer}")


if __name__ == "__main__":
    main()
