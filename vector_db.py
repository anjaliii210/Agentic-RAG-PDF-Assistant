import os
from google import genai
from google.genai import types
from qdrant_client import QdrantClient
from qdrant_client.models import VectorParams, Distance, PointStruct, Filter, FieldCondition, MatchValue, FilterSelector


embedding_client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY")
)

EMBED_MODEL = "gemini-embedding-001"
EMBED_DIM = 3072

def _src_filter(source):
    return Filter(must=[FieldCondition(key="source", match=MatchValue(value=source))]) if source else None

# class QdrantStorage:
#     '''def __init__(self, url="http://localhost:6333", collection="docs", dim=3072):
#         self.client = QdrantClient(url=url, timeout=30)
#         self.collection = collection
#         if not self.client.collection_exists(self.collection):
#             self.client.create_collection(
#                 collection_name=self.collection,
#                 vectors_config=VectorParams(size=3072, distance=Distance.COSINE),
#             )'''

#     def __init__(self, url="http://localhost:6333", collection="docs", dim=EMBED_DIM):
#         self.client = QdrantClient(url=url, timeout=30)
#         self.collection = collection

#         if self.client.collection_exists(self.collection):
#             info = self.client.get_collection(self.collection)

#             existing_dim = info.config.params.vectors.size

#             if existing_dim != dim:
#                 print(f"Dimension mismatch: {existing_dim} -> {dim}")
#                 self.client.delete_collection(self.collection)

#         if not self.client.collection_exists(self.collection):
#             self.client.create_collection(
#                 collection_name=self.collection,
#                 vectors_config=VectorParams(
#                 size=dim,
#                 distance=Distance.COSINE
#                 ),
#             )

#     def upsert(self, ids, vectors, payloads):
#         points = [PointStruct(id=ids[i], vector=vectors[i], payload=payloads[i]) for i in range(len(ids))]
#         self.client.upsert(self.collection, points=points)


    
#     def search(self, query_vector, top_k: int = 5):
#         res = self.client.query_points(
#         collection_name=self.collection,
#         query=query_vector,
#         limit=top_k,
#         with_payload=True,
#         )

#         contexts, sources = [], set()

#         for p in res.points:
#             payload = p.payload or {}
#             text = payload.get("text", "")
#             source = payload.get("source", "")

#             if text:
#                 contexts.append(text)
#                 sources.add(source)

#         if not contexts:
#             raise ValueError("No results found")

#         return {"contexts": contexts, "sources": list(sources)}

class QdrantStorage:
    def __init__(self, url="http://localhost:6333", collection="docs", dim=EMBED_DIM):
        self.client = QdrantClient(url=url, timeout=30)
        self.collection = collection

        if self.client.collection_exists(collection):
            existing = self.client.get_collection(collection).config.params.vectors.size
            if existing != dim:
                raise RuntimeError(
                    f"'{collection}' has dim {existing}, expected {dim}. "
                    "Delete it manually or use a new collection name."
                )
        else:
            self.client.create_collection(
                collection, vectors_config=VectorParams(size=dim, distance=Distance.COSINE)
            )
    def upsert(self, ids, vectors, payloads):
        points = [PointStruct(id=ids[i], vector=vectors[i], payload=payloads[i]) for i in range(len(ids))]
        self.client.upsert(self.collection, points=points)
        
    def delete_source(self, source):
        self.client.delete(self.collection, points_selector=FilterSelector(filter=_src_filter(source)))

    def search(self, query_vector, top_k=5, source=None):
        res = self.client.query_points(
            collection_name=self.collection, query=query_vector,
            limit=top_k, with_payload=True, query_filter=_src_filter(source),
        )
        contexts, sources = [], []
        for p in res.points:
            payload = p.payload or {}
            if payload.get("text"):
                contexts.append(payload["text"])
                if payload["source"] not in sources:
                    sources.append(payload["source"])
        return {"contexts": contexts, "sources": sources}