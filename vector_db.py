import os
from qdrant_client import QdrantClient
from qdrant_client.models import VectorParams, Distance, PointStruct, Filter, FieldCondition, MatchValue, FilterSelector




EMBED_MODEL = "gemini-embedding-001"
EMBED_DIM = 3072
_CLIENT = None

def get_client():
    global _CLIENT
    if _CLIENT is None:
        url = os.getenv("QDRANT_URL")
        if url:  # optional: still works with a server (local dev with Docker)
            _CLIENT = QdrantClient(url=url, api_key=os.getenv("QDRANT_API_KEY"), timeout=30)
        else:
            _CLIENT = QdrantClient(path="qdrant_data")
    return _CLIENT

def _src_filter(source):
    return Filter(must=[FieldCondition(key="source", match=MatchValue(value=source))]) if source else None



class QdrantStorage:
    def __init__(self, collection="docs", dim=EMBED_DIM):
        
        self.client=get_client()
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