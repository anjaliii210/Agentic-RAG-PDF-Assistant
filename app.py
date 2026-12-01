import asyncio
import os
import time
from pathlib import Path

import inngest
import requests
import streamlit as st
from dotenv import load_dotenv
from direct import ingest
from vector_db import get_client

SAMPLE = Path("sample/sample.pdf")

@st.cache_resource
def bootstrap():
    client = get_client()
    exists = client.collection_exists("docs")
    count = client.count("docs").count if exists else 0
    if count == 0 and SAMPLE.exists():
        ingest(str(SAMPLE.resolve()), SAMPLE.name)
    return True

bootstrap()

load_dotenv()
st.set_page_config(page_title="Agentic RAG", layout="wide")


@st.cache_resource
def get_inngest_client() -> inngest.Inngest:
    return inngest.Inngest(app_id="rag_app", is_production=False)


async def send_event(name: str, data: dict) -> str:
    result = await get_inngest_client().send(inngest.Event(name=name, data=data))
    return result[0]


def api_base() -> str:
    return os.getenv("INNGEST_API_BASE", "http://127.0.0.1:8288/v1")


def wait_for_run_output(event_id: str, timeout_s: float = 120.0) -> dict:
    start = time.time()
    while True:
        resp = requests.get(f"{api_base()}/events/{event_id}/runs")
        resp.raise_for_status()
        runs = resp.json().get("data", [])
        if runs:
            status = runs[0].get("status")
            if status in ("Completed", "Succeeded", "Success", "Finished"):
                return runs[0].get("output") or {}
            if status in ("Failed", "Cancelled"):
                raise RuntimeError(f"Run {status}")
        if time.time() - start > timeout_s:
            raise TimeoutError("Timed out waiting for the run")
        time.sleep(0.5)


def save_uploaded_pdf(file) -> Path:
    Path("uploads").mkdir(exist_ok=True)
    p = Path("uploads") / file.name
    p.write_bytes(file.getbuffer())
    return p


def render_meta(meta: dict):
    if meta.get("sources"):
        st.caption("Sources: " + ", ".join(meta["sources"]))
    if meta.get("queries"):
        with st.expander("Agent Trace"):
            st.write(f"Iterations: {meta['iterations']}  |  Sufficient: {meta['sufficient']}")
            for q in meta["queries"]:
                st.write(f"- {q}")


# ---------------- Sidebar: ingestion + settings ----------------
with st.sidebar:
    st.header("Documents")
    uploaded = st.file_uploader("Add a PDF", type=["pdf"])

    if uploaded is not None and uploaded.size > 5_000_000:
        st.error("Demo limit: 5 MB per PDF.")
        uploaded = None

    if uploaded is not None:
        key = f"{uploaded.name}:{uploaded.size}"
        if st.session_state.get("ingest_key") != key:
            st.session_state["ingest_key"] = key  # set first so reruns never resend
            with st.status(f"Ingesting {uploaded.name}...", expanded=False) as status:
                try:
                    path = save_uploaded_pdf(uploaded)
                    eid = asyncio.run(send_event("rag/ingest_pdf", {
                        "pdf_path": str(path.resolve()),
                        "source_id": path.name,
                    }))
                    out = wait_for_run_output(eid, timeout_s=600)
                    msg = ("ok", f"Ingested {uploaded.name} ({out.get('ingested', '?')} chunks)")
                    status.update(label=msg[1], state="complete")
                except Exception as e:
                    msg = ("err", f"Ingestion failed: {e}")
                    status.update(label=msg[1], state="error")
            st.session_state["ingest_msg"] = msg
        else:
            kind, text = st.session_state.get("ingest_msg", (None, None))
            if kind == "ok":
                st.success(text)
            elif kind == "err":
                st.error(text)

    st.divider()
    st.header("Search settings")
    def list_sources():
        client = get_client()
        if not client.collection_exists("docs"):
            return []
        seen, offset = set(), None
        while True:
            pts, offset = client.scroll("docs", limit=256, offset=offset, with_payload=["source"])
            seen.update(p.payload["source"] for p in pts if p.payload)
            if offset is None:
                break
        return sorted(seen)
    docs = list_sources()
    choice = st.selectbox("Search in", ["All documents"] + docs)
    source = None if choice == "All documents" else choice
    top_k = top_k = st.number_input("Chunks per retrieval", min_value=1, max_value=20, value=5, step=1)
    if st.button("Clear chat"):
        st.session_state["messages"] = []
        st.rerun()

# ---------------- Main: chat ----------------
st.title("Ask about your PDFs")

st.session_state.setdefault("messages", [])

for m in st.session_state["messages"]:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m.get("meta"):
            render_meta(m["meta"])

if question := st.chat_input("Ask a question about your PDFs"):
    st.session_state["messages"].append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Searching and reasoning..."):
            try:
                eid = asyncio.run(send_event("rag/query_pdf_ai", {
                    "question": question, "top_k": top_k, "source": source,
                }))
                out = wait_for_run_output(eid)
                answer = out.get("answer") or "(No answer)"
                meta = {k: out.get(k) for k in ("sources", "queries", "iterations", "sufficient")}
            except Exception as e:
                answer, meta = f"Query failed: {e}", {}
        st.markdown(answer)
        if meta:
            render_meta(meta)

    st.session_state["messages"].append({"role": "assistant", "content": answer, "meta": meta})