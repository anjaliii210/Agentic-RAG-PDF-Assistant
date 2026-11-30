import os

from data_loader import embed_texts
from vector_db import QdrantStorage
from inngest.experimental import ai

MAX_ITERS = 3


class RAGAgent:

    def __init__(self, ctx):
        self.ctx = ctx
        self.store = QdrantStorage()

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
            "planner", "Return only SEARCH or ANSWER.", question
        )
        return out.upper()

    ################################################

    def _retrieve_sync(self, query):
        # plain function so step.run can memoize it
        vec = embed_texts(
            [query],
            task_type="RETRIEVAL_QUERY"
        )[0]
        result = self.store.search(vec)
        # force JSON-serializable output (step results are persisted)
        return {
            "contexts": [str(c) for c in result["contexts"]],
            "sources": [str(s) for s in result["sources"]],
        }

    async def retrieve(self, query, i):
        return await self.ctx.step.run(f"retrieve-{i}", self._retrieve_sync, query)

    ################################################

    async def evaluate(self, question, contexts, i):
        context = "\n".join(contexts)
        out = await self._infer(
            f"evaluate-{i}",
            "Reply ONLY YES or NO. Is the context sufficient?",
            f"Question:\n\n{question}\n\nContext:\n\n{context}\n",
        )
        return out.upper().startswith("YES")

    ################################################

    async def rewrite(self, question, tried_queries, i):
        history = "\n".join(f"- {q}" for q in tried_queries)
        return await self._infer(
            f"rewrite-query-{i}",
            "Rewrite the question for semantic retrieval only. "
            "Previous queries did not retrieve sufficient context. "
            "Produce a query meaningfully different from all of them "
            "(different keywords, synonyms, or sub-aspect). "
            "Return only the query.",
            f"Original question:\n{question}\n\nPrevious queries:\n{history}",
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

        decision = await self.planner(question)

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

            sufficient = await self.evaluate(question, contexts, i)
            if sufficient or i == MAX_ITERS - 1:
                break

            queries.append(await self.rewrite(question, queries, i))

        answer = await self.answer(question, contexts)

        return {
            "answer": answer,
            "sources": sources,
            "contexts": contexts,
            "queries": queries,
            "iterations": len(queries),
            "sufficient": sufficient,
        }