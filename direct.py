import os, uuid
from openai import OpenAI
from agent import RAGAgent
from data_loader import load_and_chunk_pdf, embed_texts
from vector_db import QdrantStorage

llm = OpenAI(api_key=os.getenv("GROQ_API_KEY"), base_url="https://api.groq.com/openai/v1")

class DirectCtx:
    class step:
        @staticmethod
        async def run(_id, fn, *args): return fn(*args)
        class ai:
            @staticmethod
            async def infer(_id, adapter, body):
                return llm.chat.completions.create(model="openai/gpt-oss-20b", **body).model_dump()

async def ask(question, top_k, source):
    return await RAGAgent(DirectCtx(), top_k=top_k, source=source).run(question)

def ingest(path, source_id):
    chunks = load_and_chunk_pdf(path)
    vecs = embed_texts(chunks)
    ids = [str(uuid.uuid5(uuid.NAMESPACE_URL, f"{source_id}:{i}")) for i in range(len(chunks))]
    payloads = [{"source": source_id, "text": c} for c in chunks]
    store = QdrantStorage()
    store.delete_source(source_id)
    store.upsert(ids, vecs, payloads)
    return len(chunks)