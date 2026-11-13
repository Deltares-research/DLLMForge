"""
Ask the CHW test questions (test_questions.yaml) to the native agent and save the answers next to the expected ones.

    python -m database_projects.chw.run_questions                      # all questions
    python -m database_projects.chw.run_questions fr10-hazards tsr-erosion-measures   # only these ids

The report is written to database_projects/chw/answers/answers_<date>_<time>.md (not committed).
A person reads the report and judges each answer; nothing is scored automatically.
"""
import sys
import time
from datetime import datetime
from pathlib import Path

import yaml
from dotenv import load_dotenv

from dllmforge.database.agent import DatabaseAgent
from dllmforge.database.config import load_project

HERE = Path(__file__).parent


def main() -> None:
    load_dotenv(HERE / ".env")
    loaded = load_project(HERE / "project.yaml")
    questions = yaml.safe_load((HERE / "test_questions.yaml").read_text(encoding="utf-8"))["questions"]

    wanted = sys.argv[1:]
    if wanted:
        unknown = set(wanted) - {q["id"] for q in questions}
        if unknown:
            sys.exit(f"Unknown question id(s): {', '.join(sorted(unknown))}")
        questions = [q for q in questions if q["id"] in wanted]

    agent = DatabaseAgent(loaded.project, **loaded.agent.model_dump())
    started = datetime.now()
    out_dir = HERE / "answers"
    out_dir.mkdir(exist_ok=True)
    report = out_dir / f"answers_{started:%Y%m%d_%H%M%S}.md"

    lines = [
        f"# CHW test answers {started:%Y-%m-%d %H:%M}",
        "",
        f"Model: {agent.model_provider} / {agent.model_name}",
        "",
    ]
    for number, q in enumerate(questions, 1):
        print(f"[{number}/{len(questions)}] {q['question']}", flush=True)
        t0 = time.perf_counter()
        try:
            answer, steps = agent.ask(q["question"])
        except Exception as error:  # keep going so one failure does not stop the run
            answer, steps = f"ERROR: {error}", []
        seconds = time.perf_counter() - t0

        lines += [
            f"## {number}. {q['question']}",
            "",
            f"*Id: `{q['id']}` · Group: {q['group']} · {seconds:.0f} s*",
            "",
            f"**Expected:** {q['expected']}",
            "",
            "**Answer:**",
            "",
            answer.strip(),
            "",
        ]
        if steps:
            lines += ["<details><summary>What the AI did</summary>", ""]
            for step in steps:
                lines.append(f"- `{step.tool}` {step.args or ''}")
                for sql in step.details.get("sql", []):
                    lines += ["", "```sql", sql.strip(), "```"]
            lines += ["", "</details>", ""]
        report.write_text("\n".join(lines), encoding="utf-8")

    print(f"\nReport: {report}")


if __name__ == "__main__":
    main()
