"""Run with: streamlit run src/rag_assistant/webapp.py"""

from pathlib import Path

import streamlit as st

from rag_assistant import Assistant, Settings

UPLOADS = Path("data")
ALL = "All papers"


@st.cache_resource(show_spinner="Loading the models")
def get_assistant() -> Assistant:
    return Assistant(Settings.from_env())


st.set_page_config(page_title="Research assistant", layout="centered")
st.title("Research assistant")
assistant = get_assistant()

with st.sidebar:
    files = st.file_uploader("Add papers", ["pdf", "md", "txt"], accept_multiple_files=True)
    if files and st.button("Index"):
        UPLOADS.mkdir(exist_ok=True)
        for file in files:
            target = UPLOADS / Path(file.name).name
            target.write_bytes(file.getvalue())
            with st.spinner(f"Reading {target.name}"):
                assistant.add(target, report=st.write)
    titles = [paper.title for paper in assistant.papers()]
    choice = st.selectbox("Search in", [ALL, *titles])
    st.caption(f"{len(titles)} papers indexed")

question = st.chat_input("Ask about the papers", disabled=not titles)
if not titles:
    st.info("Add a paper on the left to begin.")
if question:
    st.chat_message("user").write(question)
    with st.chat_message("assistant"):
        with st.spinner("Searching"):
            answer = assistant.ask(question, None if choice == ALL else choice)
        if answer.found:
            st.write(answer.text)
        else:
            st.write("The papers do not seem to answer this.")
        for warning in answer.warnings:
            st.warning(warning)
        for number, passage in answer.sources:
            with st.expander(f"[{number}] {passage.heading}, {passage.pages}"):
                st.write(passage.text)
