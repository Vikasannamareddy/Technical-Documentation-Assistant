import os
from time import perf_counter
from urllib.parse import urlsplit
import streamlit as st
from frontend.api_client import (
    RAGAPIClient,
    FrontendAPIError,
    QueryResult
)
from frontend.presentation import (
    extract_metrics,
    format_latency,
    format_count,
    summarize_conversation,
    export_conversation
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
def is_valid_source_url(value):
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
def render_citations(citations,message_id):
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
                    f"Open source {index} · Message {message_id}",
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
def render_metrics(result,elapsed_ms):
    metrics=extract_metrics(result,elapsed_ms)
    col1,col2,col3,col4=st.columns(4)
    col1.metric(
        "Request latency",
        format_latency(metrics["request_latency_ms"])
    )
    col2.metric(
        "Reported tokens",
        format_count(metrics["total_tokens"])
    )
    col3.metric(
        "Citations",
        metrics["citation_count"]
    )
    col4.metric(
        "Cache",
        metrics["cache_status"]
    )
    if metrics["cache_status"]=="HIT":
        st.caption(
            "Served from cache. Token counts and pipeline "
            "diagnostics describe the original generation, "
            "not a new LLM invocation."
        )
    elif metrics["api_called"] is False:
        st.caption("No LLM generation call was required.")
def render_diagnostics(result,elapsed_ms,requested_top_k):
    metrics=extract_metrics(result,elapsed_ms)
    with st.expander("Retrieval and generation diagnostics"):
        if metrics["cache_status"]=="HIT":
            st.info(
                "Pipeline diagnostics below are historical "
                "because this response was served from cache."
            )
        st.subheader("Retrieval")
        effective_top_k=metrics["requested_top_k"]
        if effective_top_k is None:
            effective_top_k=requested_top_k
        st.write(
            "Requested top_k:",
            effective_top_k if effective_top_k is not None else "Backend default"
        )
        col1,col2,col3=st.columns(3)
        col1.metric(
            "Retrieved documents",
            format_count(metrics["retrieved_documents"])
        )
        col2.metric(
            "Selected documents",
            format_count(metrics["selected_documents"])
        )
        col3.metric(
            "Context tokens",
            format_count(metrics["context_tokens"])
        )
        st.subheader("Latency breakdown")
        st.write(
            "Retrieval:",
            format_latency(metrics["retrieval_latency_ms"])
        )
        st.write(
            "LLM generation:",
            format_latency(metrics["llm_latency_ms"])
        )
        st.write(
            "Pipeline:",
            format_latency(metrics["pipeline_latency_ms"])
        )
        st.subheader("Generation")
        st.write(
            "Model:",
            metrics["model"] or "N/A"
        )
        st.write(
            "LLM called for current request:",
            False if metrics["cache_status"]=="HIT"
            else metrics["api_called"]
            if metrics["api_called"] is not None
            else "N/A"
        )
        st.write(
            "Prompt tokens:",
            format_count(metrics["prompt_tokens"])
        )
        st.write(
            "Completion tokens:",
            format_count(metrics["completion_tokens"])
        )
        st.write(
            "Generation attempts:",
            format_count(metrics["generation_attempts"])
        )
        st.write(
            "Citation repair attempts:",
            format_count(metrics["repair_attempts"])
        )
        if metrics["request_id"]:
            st.write("Request ID")
            st.code(
                metrics["request_id"],
                language=None
            )
        st.subheader("Raw API diagnostics")
        st.json(result.diagnostics)
def render_answer(
    result:QueryResult,
    message_id:int,
    elapsed_ms=None,
    requested_top_k=None,
    show_diagnostics=True
):
    if result.status=="insufficient_evidence":
        st.warning(
            "Insufficient evidence in the indexed documentation."
        )
    else:
        st.success("Answered")
    st.markdown(result.answer)
    render_metrics(
        result,
        elapsed_ms
    )
    render_citations(
        result.citations,
        message_id
    )
    if show_diagnostics:
        render_diagnostics(
            result,
            elapsed_ms,
            requested_top_k
        )
def render_message(message,message_id,show_diagnostics):
    with st.chat_message(message["role"]):
        if "result" in message:
            render_answer(
                result=message["result"],
                message_id=message_id,
                elapsed_ms=message.get("elapsed_ms"),
                requested_top_k=message.get("requested_top_k"),
                show_diagnostics=show_diagnostics
            )
        elif "error" in message:
            st.error(message["error"])
        else:
            st.text(message["content"])
def render_sidebar():
    with st.sidebar:
        st.title("Documentation Assistant")
        st.caption("Python and FastAPI knowledge base")
        st.divider()
        st.subheader("Retrieval settings")
        use_backend_default=st.checkbox(
            "Use backend default",
            value=True
        )
        top_k=st.slider(
            "Candidate retrieval depth",
            min_value=1,
            max_value=50,
            value=20,
            disabled=use_backend_default
        )
        st.caption(
            "Increasing candidate depth may improve evidence "
            "coverage but does not increase the maximum "
            "number of selected context documents."
        )
        show_diagnostics=st.checkbox(
            "Show detailed diagnostics",
            value=True
        )
        st.divider()
        st.subheader("Session statistics")
        summary=summarize_conversation(
            st.session_state.messages
        )
        col1,col2=st.columns(2)
        col1.metric(
            "Questions",
            summary["questions"]
        )
        col2.metric(
            "Answered",
            summary["answered"]
        )
        st.write(
            "Abstained:",
            summary["abstained"]
        )
        st.write(
            "Errors:",
            summary["errors"]
        )
        st.write(
            "Cache hits:",
            summary["cache_hits"]
        )
        st.divider()
        st.subheader("Conversation")
        if st.session_state.messages:
            st.download_button(
                label="Download conversation",
                data=export_conversation(
                    st.session_state.messages
                ),
                file_name="rag_conversation.json",
                mime="application/json"
            )
        if st.button("Clear conversation"):
            st.session_state.messages=[]
            st.rerun()
        st.divider()
        st.subheader("Example questions")
        st.markdown(
            "- How do Python decorators work?\n"
            "- How does exception handling work?\n"
            "- How does FastAPI validate integer path parameters?\n"
            "- What is the purpose of response_model?"
        )
        st.divider()
        st.subheader("Backend")
        st.code(
            API_BASE_URL,
            language=None
        )
        return {
            "top_k":None if use_backend_default else top_k,
            "show_diagnostics":show_diagnostics
        }
def submit_question(query,settings):
    st.session_state.messages.append({
        "role":"user",
        "content":query
    })
    with st.chat_message("user"):
        st.text(query)
    with st.chat_message("assistant"):
        started_at=perf_counter()
        try:
            with st.spinner(
                "Retrieving documentation and generating answer..."
            ):
                client=RAGAPIClient(
                    base_url=API_BASE_URL,
                    access_key=os.getenv("RAG_API_ACCESS_KEY")
                )
                result=client.ask(
                    query=query,
                    top_k=settings["top_k"]
                )
            elapsed_ms=(
                perf_counter()-started_at
            )*1000
            message={
                "role":"assistant",
                "result":result,
                "elapsed_ms":elapsed_ms,
                "requested_top_k":settings["top_k"]
            }
            st.session_state.messages.append(message)
        except (FrontendAPIError,ValueError) as exc:
            st.session_state.messages.append({
                "role":"assistant",
                "error":str(exc)
            })
        st.rerun()
def main():
    settings=render_sidebar()
    st.title("Technical Documentation Assistant")
    st.caption(
        "Citation-backed answers from Python and FastAPI documentation"
    )
    if not st.session_state.messages:
        st.info(
            "Ask a technical question to get started."
        )
    for message_id,message in enumerate(
        st.session_state.messages,
        start=1
    ):
        render_message(
            message,
            message_id,
            settings["show_diagnostics"]
        )
    query=st.chat_input(
        "Ask a technical question...",
        max_chars=4000
    )
    if query and query.strip():
        submit_question(
            query.strip(),
            settings
        )
if __name__=="__main__":
    main()