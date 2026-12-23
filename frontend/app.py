import os
from urllib.parse import urlsplit
import streamlit as st
from frontend.api_client import (
    RAGAPIClient,
    FrontendAPIError,
    QueryResult
)
API_BASE_URL=os.getenv(
    "RAG_API_BASE_URL",
    "http://127.0.0.1:8000"
)
st.set_page_config(
    page_title="Technical Documentation Assistant",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)
if "messages" not in st.session_state:
    st.session_state.messages=[]
def is_valid_source_url(value)->bool:
    if not isinstance(value,str):
        return False
    try:
        parsed=urlsplit(value)
        return (
            parsed.scheme in ("http","https")
            and bool(parsed.hostname)
            and parsed.username is None
            and parsed.password is None
        )
    except ValueError:
        return False
def render_citations(citations):
    if not citations:
        return
    with st.expander(
        f"Documentation sources ({len(citations)})"
    ):
        for index,citation in enumerate(citations,start=1):
            citation_id=citation.get(
                "citation_id",
                f"S{index}"
            )
            title=citation.get(
                "title",
                "Documentation source"
            )
            source=citation.get("source","")
            st.text(f"[{citation_id}] {title}")
            if is_valid_source_url(source):
                st.link_button(
                    "Open documentation",
                    source
                )
            elif source:
                st.text(source)
            framework=citation.get("framework","")
            topic=citation.get("topic","")
            if framework or topic:
                st.caption(
                    f"Framework: {framework or 'N/A'} | "
                    f"Topic: {topic or 'N/A'}"
                )
            if index<len(citations):
                st.divider()
def render_answer(result:QueryResult):
    if result.status=="insufficient_evidence":
        st.warning(
            "Insufficient evidence in the indexed documentation."
        )
    st.markdown(result.answer)
    render_citations(result.citations)
def render_message(message):
    with st.chat_message(message["role"]):
        if "result" in message:
            render_answer(message["result"])
        elif "error" in message:
            st.error(message["error"])
        else:
            st.markdown(message["content"])
def render_sidebar():
    with st.sidebar:
        st.title("Documentation Assistant")
        st.caption("Python and FastAPI knowledge base")
        st.divider()
        st.subheader("Conversation")
        if st.button(
            "Clear conversation",
            use_container_width=True
        ):
            st.session_state.messages=[]
        st.divider()
        st.subheader("Example questions")
        st.markdown(
            "- How do Python decorators work?\n"
            "- How does exception handling work?\n"
            "- How do I create a FastAPI endpoint?\n"
            "- How does FastAPI validate path parameters?"
        )
        st.divider()
        st.subheader("Backend")
        st.code(API_BASE_URL,language=None)
        st.caption("Answers are generated from retrieved documentation.")
def submit_question(query):
    st.session_state.messages.append({
        "role":"user",
        "content":query
    })
    with st.chat_message("user"):
        st.markdown(query)
    with st.chat_message("assistant"):
        try:
            with st.spinner("Searching documentation and generating answer..."):
                client=RAGAPIClient(
                    base_url=API_BASE_URL
                )
                result=client.ask(query=query)
            st.session_state.messages.append({
                "role":"assistant",
                "result":result
            })
            render_answer(result)
        except (FrontendAPIError,ValueError) as exc:
            message=str(exc)
            st.session_state.messages.append({
                "role":"assistant",
                "error":message
            })
            st.error(message)
def main():
    render_sidebar()
    st.title("Technical Documentation Assistant")
    st.markdown(
        "Ask questions about Python and FastAPI documentation "
        "and receive citation-backed answers."
    )
    if not st.session_state.messages:
        st.info(
            "Enter a technical question below to get started."
        )
    for message in st.session_state.messages:
        render_message(message)
    query=st.chat_input(
        "Ask a technical question...",
        max_chars=4000
    )
    if query and query.strip():
        submit_question(query.strip())
if __name__=="__main__":
    main()