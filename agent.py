import os

from data_loader import embed_texts
from vector_db import QdrantStorage
from inngest.experimental import ai

MAX_ITERS = 3


class RAGAgent:

    def __init__(self, ctx, top_k=5, source=None):
        self.ctx = ctx
        self.store = QdrantStorage()
        self.top_k, self.source = top_k, source

        self.adapter = ai.openai.Adapter(
        auth_key=os.getenv("GROQ_API_KEY"),
        model="openai/gpt-oss-20b",
        base_url="https://api.groq.com/openai/v1"
        )

    async def _infer(self, step_id, system, user, temperature=0):
        res = await self.ctx.step.ai.infer(
            step_id,
            adapter=self.adapter,
            body={
                "temperature": temperature,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
            },
        )
        return res["choices"][0]["message"]["content"].strip()

    ################################################

    async def planner(self, question):
        out = await self._infer(
            "planner",
            "The user has uploaded PDF documents. Any question that refers to "
            "'the document', 'the PDF', 'the file', or asks to summarise, explain, "
            "or find anything in it MUST be SEARCH. Reply ANSWER only for pure "
            "general knowledge (math, definitions, chit-chat) that needs no document. "
            "When unsure, reply SEARCH. Return only SEARCH or ANSWER.",
            question,
        )
        return out.upper()

    ################################################

    def _retrieve_sync(self, query, top_k, source):
        vec = embed_texts([query], task_type="RETRIEVAL_QUERY")[0]
        result = self.store.search(vec, top_k=top_k, source=source)
        return {"contexts": [str(c) for c in result["contexts"]],
            "sources": [str(s) for s in result["sources"]]}

    async def retrieve(self, query, i):
        return await self.ctx.step.run(
            f"retrieve-{i}", self._retrieve_sync, query, self.top_k, self.source
        )

    ################################################

    async def evaluate(self, question, contexts, i):
        out = await self._infer(
            f"evaluate-{i}",
            "Judge whether the context is sufficient to answer the question. "
            "Reply exactly 'YES' or 'NO: <one sentence on what information is missing>'.",
            f"Question:\n\n{question}\n\nContext:\n\n" + "\n".join(contexts),
        )
        if out.upper().startswith("YES"):
            return True, ""
        return False, out.split(":", 1)[-1].strip()

    async def rewrite(self, question, tried, missing, contexts, i):
        history = "\n".join(f"- {q}" for q in tried)
        seen = "\n".join(f"- {c[:150]}" for c in contexts[:4])
        return await self._infer(
            f"rewrite-query-{i}",
            "Rewrite the question as a retrieval query that targets the MISSING "
            "information. Must differ from previous queries. Return only the query.",
            f"Question:\n{question}\n\nMissing:\n{missing}\n\n"
            f"Previous queries:\n{history}\n\nAlready retrieved (snippets):\n{seen}",
        )

    ################################################

    async def direct_answer(self, question):
        return await self._infer(
            "direct-answer",
            "Answer the question concisely. This question needs no document "
            "lookup. If it seems to depend on a specific document you "
            "cannot see, say so instead of guessing.",
            question,
            temperature=0.2,
        )

    async def answer(self, question, contexts):
        context = "\n\n".join(contexts)
        return await self._infer(
            "generate-answer",
            "Answer ONLY using supplied context. "
            "If the context is insufficient, say so.",
            f"Context:\n\n{context}\n\nQuestion:\n\n{question}\n",
            temperature=0.2,
        )

    ################################################

    async def run(self, question):

        decision = "SEARCH" if self.source else await self.planner(question)

        if decision.startswith("ANSWER"):
            return {
                "answer": await self.direct_answer(question),
                "sources": [],
                "contexts": [],
                "queries": [],
                "iterations": 0,
                "sufficient": None,
            }

        queries = [question]
        contexts, sources = [], []
        sufficient = False

        for i in range(MAX_ITERS):
            retrieved = await self.retrieve(queries[-1], i)

            for c in retrieved["contexts"]:
                if c not in contexts:
                    contexts.append(c)
            for s in retrieved["sources"]:
                if s not in sources:
                    sources.append(s)

            if not contexts:      #exits if empty context, saves an llm call
                break

            sufficient, missing = await self.evaluate(question, contexts, i)
            if sufficient or i == MAX_ITERS - 1:
                break

            new_q = await self.rewrite(question, queries, missing, contexts, i)
            if new_q in queries:  # rewriter is stuck, stop burning calls
                break
            queries.append(new_q)

        if not contexts:
            return {
                "answer": "No relevant content found in the indexed documents.",
                "sources": [],
                "contexts": [],
                "queries": queries,
                "iterations": len(queries),
                "sufficient": False,
            }

        answer = await self.answer(question, contexts)

        return {
            "answer": answer,
            "sources": sources,
            "contexts": contexts,
            "queries": queries,
            "iterations": len(queries),
            "sufficient": sufficient,
        }