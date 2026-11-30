import os
from google import genai
from google.genai import types
from openai import OpenAI
from llama_index.readers.file import PDFReader
from llama_index.core.node_parser import SentenceSplitter
from dotenv import load_dotenv

load_dotenv()

#client = OpenAI(
#    api_key=os.getenv("GEMINI_API_KEY"),
#    base_url="https://generativelanguage.googleapis.com/v1beta/openai/"
#)

embedding_client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY")
)

EMBED_MODEL = "gemini-embedding-001"
EMBED_DIM = 3072
BATCH_SIZE = 50

splitter = SentenceSplitter(chunk_size=800, chunk_overlap=150)


def load_and_chunk_pdf(path: str):
    docs = PDFReader().load_data(file=path)

    texts = [d.text for d in docs if getattr(d, "text", None)]
    if not texts:
        raise ValueError("No text extracted from PDF")

    chunks = []
    for t in texts:
        chunks.extend(splitter.split_text(t))

    if not chunks:
        raise ValueError("Chunking failed: no chunks created")

    return chunks



def embed_texts(
    texts: list[str],
    task_type: str = "RETRIEVAL_DOCUMENT"
) -> list[list[float]]:

    if not texts:
        raise ValueError("No texts provided for embedding")

    all_embeddings = []

    for i in range(0, len(texts), BATCH_SIZE):
        batch = texts[i:i + BATCH_SIZE]

        response = embedding_client.models.embed_content(
            model=EMBED_MODEL,
            contents=batch,
            config=types.EmbedContentConfig(
                task_type=task_type,
                output_dimensionality=EMBED_DIM
            )
        )

        if not response.embeddings:
            raise ValueError("Embedding API returned empty response")

        batch_embeddings = [item.values for item in response.embeddings]

        for emb in batch_embeddings:
            if len(emb) != EMBED_DIM:
                raise ValueError(
                    f"Dimension mismatch: got {len(emb)}, expected {EMBED_DIM}"
                )

        all_embeddings.extend(batch_embeddings)

    if len(all_embeddings) != len(texts):
        raise ValueError("Mismatch between input texts and embeddings")

    return all_embeddings
