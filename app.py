import asyncio
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

load_dotenv()
st.set_page_config(page_title="Agentic RAG", layout="wide")

from direct import ingest, ask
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


try:
    bootstrap()
except Exception as e:
    st.warning(f"Sample document failed to load: {e}")


def save_uploaded_pdf(file) -> Path:
    Path("uploads").mkdir(exist_ok=True)
    p = Path("uploads") / file.name
    p.write_bytes(file.getbuffer())
    return p


def list_sources() -> list[str]:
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
                    n = ingest(str(path.resolve()), path.name)
                    msg = ("ok", f"Ingested {uploaded.name} ({n} chunks)")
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
    docs = list_sources()
    choice = st.selectbox("Search in", ["All documents"] + docs)
    source = None if choice == "All documents" else choice
    top_k = st.number_input("Chunks per retrieval", min_value=1, max_value=20, value=5, step=1)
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
                out = asyncio.run(ask(question, int(top_k), source))
                answer = out.get("answer") or "(No answer)"
                meta = {k: out.get(k) for k in ("sources", "queries", "iterations", "sufficient")}
            except Exception as e:
                answer, meta = f"Query failed: {e}", {}
        st.markdown(answer)
        if meta:
            render_meta(meta)

    st.session_state["messages"].append({"role": "assistant", "content": answer, "meta": meta})