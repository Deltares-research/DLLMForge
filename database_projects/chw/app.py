"""
CHW web page (Path A): a chat around the native agent.

    streamlit run database_projects/chw/app.py      # then open http://localhost:8501

Needs the same environment as run_native.py plus the "web" extra (pip install -e ".[database,mcp,api,web]").
"""
from pathlib import Path

import streamlit as st
import yaml
from dotenv import load_dotenv

from dllmforge.database.agent import DatabaseAgent
from dllmforge.database.config import load_project

HERE = Path(__file__).parent


@st.cache_resource(show_spinner="Starting the CHW assistant...")
def load_agent() -> DatabaseAgent:
    # Built once per server process; no database connection is opened until the first question.
    load_dotenv(HERE / ".env")
    loaded = load_project(HERE / "project.yaml")
    return DatabaseAgent(loaded.project, **loaded.agent.model_dump())


@st.cache_data
def load_examples() -> list:
    return yaml.safe_load((HERE / "test_questions.yaml").read_text(encoding="utf-8"))["questions"]


def show_steps(steps) -> None:
    with st.expander("What the AI did"):
        for step in steps:
            st.markdown(f"**`{step.tool}`** {step.args or ''}")
            for sql in step.details.get("sql", []):
                st.code(sql.strip(), language="sql")


def ask(question: str, agent: DatabaseAgent) -> None:
    history = [(m["question"], m["content"]) for m in st.session_state.messages if m["role"] == "assistant"]
    st.session_state.messages.append({"role": "user", "content": question})
    try:
        answer, steps = agent.ask(question, history)
    except Exception as error:  # show the problem in the chat instead of crashing the page
        answer, steps = f"Something went wrong: {error}", []
    expected = next((q["expected"] for q in load_examples() if q["question"] == question), None)
    st.session_state.messages.append({"role": "assistant", "question": question, "content": answer, "steps": steps,
                                      "expected": expected})


st.set_page_config(page_title="Coastal Hazard Wheel assistant", page_icon="🌊")
st.title("Coastal Hazard Wheel assistant")
st.caption("Ask a question about the Coastal Hazard Wheel database in plain language.")

agent = load_agent()
st.session_state.setdefault("messages", [])

with st.sidebar:
    st.info("Read-only: this assistant can look at the data but cannot change it.")
    st.write(f"Model: `{agent.model_provider}` / `{agent.model_name}`")
    show_expected = st.toggle("Show expected answers", value=False,
                              help="For testing: shows the verified answer from test_questions.yaml, if there is one.")
    if st.button("New conversation"):
        st.session_state.messages = []
        st.rerun()
    st.subheader("Example questions")
    for example in load_examples():
        if st.button(example["question"], key=example["id"]):
            st.session_state.pending = example["question"]

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message["role"] == "assistant":
            if message["steps"]:
                show_steps(message["steps"])
            if show_expected and message["expected"]:
                st.info(f"Expected: {message['expected']}")

question = st.chat_input("Ask a question, for example: What is coastal type FR-10?")
question = st.session_state.pop("pending", None) or question
if question:
    with st.spinner("Thinking..."):
        ask(question, agent)
    st.rerun()
