# Decision-Grounded RAG Assistant

A modular Retrieval-Augmented Generation (RAG) assistant that answers questions using retrieved document evidence. Instead of treating every query as a simple retrieve-and-generate task, the system evaluates whether the available context is sufficient and uses a decision layer to determine whether it should answer, retrieve again, or abstain.

The goal is not just to generate fluent responses. It is to make responses traceable to the available evidence and avoid presenting unsupported information as fact.

## Core Features

- **Document ingestion:** Load PDF and text-based knowledge sources, extract content, and split it into retrievable chunks.
- **Semantic retrieval:** Generate embeddings and store/search document vectors with Qdrant.
- **Decision-grounded retrieval:** Assess retrieved evidence before passing it to answer generation.
- **Bounded iterative retrieval:** Rewrite or refine a query and retrieve again when the current evidence is insufficient, subject to a maximum iteration limit.
- **Answer or abstain:** Generate an answer when the evidence supports it; otherwise, return an abstention rather than filling gaps with unsupported claims.
- **Modular pipeline:** Keep ingestion, retrieval, decision-making, synthesis, evaluation, and API responsibilities separate.
- **Event-driven execution:** Use Inngest to orchestrate workflow steps.
- **Evaluation layer:** Provide a place to inspect retrieval and answer behaviour and test changes to the decision policy.

## Architecture

```text
                         User Query
                             |
                             v
                       FastAPI Layer
                             |
                             v
                      Workflow Orchestration
                           (Inngest)
                             |
                             v
                       Query Retrieval
                             |
                             v
                     Evidence / Context
                             |
                             v
                      Decision Policy
                             |
                 +-----------+-----------+
                 |                       |
          Evidence sufficient?      Insufficient
                 |                       |
                Yes                      v
                 |                Query Refinement
                 |                       |
                 |                 Retrieve Again
                 |                       |
                 |             (bounded iterations)
                 |                       |
                 +-----------+-----------+
                             |
                             v
                     Answer / Abstain
                             |
                             v
                      Response to User
```

The decision layer controls whether the workflow proceeds to synthesis or attempts another retrieval. If the evidence remains insufficient within the configured iteration limit, the assistant should abstain instead of inventing an answer.

## Pipeline Modules

The codebase is organized around separate stages of the RAG workflow:

| Module | Responsibility |
|---|---|
| `ingestion/` | Load source documents, extract text, split content into chunks, and prepare data for indexing. |
| `retrieval/` | Create or use embeddings and retrieve relevant chunks from Qdrant. |
| `decision/` | Evaluate evidence sufficiency and decide whether to answer, refine the query, or abstain. |
| `synthesis/` | Generate a response grounded in the context selected by the pipeline. |
| `evaluation/` | Support evaluation of retrieval quality and answer/decision behaviour. |
| `api/` | Expose the application workflow through FastAPI. |
| `experiments/` | Keep experimental work and evaluation iterations separate from the main pipeline. |

## How It Works

### 1. Ingestion and indexing

1. Load the supported source documents.
2. Extract their text.
3. Split the text into overlapping chunks.
4. Generate document embeddings using the configured Gemini embedding integration.
5. Store the vectors and associated text in Qdrant.

### 2. Retrieval and decision-making

1. Receive a user query through the API.
2. Retrieve semantically relevant chunks from Qdrant.
3. Pass the retrieved evidence to the decision policy.
4. If the evidence is sufficient, continue to response synthesis.
5. If the evidence is insufficient, refine the query and perform another retrieval, within the configured iteration limit.
6. If sufficient evidence is still unavailable, abstain rather than generate an unsupported response.

### 3. Response synthesis

The synthesis stage receives the evidence approved by the decision layer and generates a context-grounded response. The intended behaviour is to keep the answer tied to retrieved information, rather than relying on the language model's general knowledge to fill missing evidence.

## Engineering Decisions

- **Decision layer separate from generation:** Retrieval quality and evidence sufficiency are evaluated before the answer is generated. This makes the answer/abstain decision an explicit part of the pipeline.
- **Bounded retrieval loop:** Iterative retrieval can improve evidence coverage, but an iteration limit prevents an unbounded retry loop.
- **Modular components:** Separating ingestion, retrieval, decision, and synthesis makes individual stages easier to test and change.
- **Qdrant for vector search:** Document embeddings are stored in a vector database so relevant chunks can be retrieved by semantic similarity.
- **Gemini integration:** Gemini is used for the embedding and language-model integration. The configured embedding output dimension must match the Qdrant collection's vector size.
- **FastAPI and Inngest:** FastAPI exposes the backend workflow, while Inngest coordinates the event-driven execution.

## Tech Stack

- Python
- FastAPI
- Inngest
- Qdrant
- Google Gemini API
- LlamaIndex (document loading and text splitting)
- OpenAI-compatible SDK interface where used by the model integration
- Docker

## Project Structure

```text
.
├── ingestion/
├── retrieval/
├── decision/
├── synthesis/
├── evaluation/
├── api/
├── experiments/
├── .env.example
├── docker-compose.yml
├── requirements.txt
└── README.md
```

This is a high-level view of the project structure; individual files may vary as the implementation evolves.

## Setup

### 1. Clone the repository

```bash
git clone <your-repository-url>
cd <repository-folder>
```

### 2. Create and activate a virtual environment

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

macOS / Linux:

```bash
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

Create a `.env` file in the project root and add the credentials/settings required by your local configuration. At minimum, the Gemini integration requires:

```env
GEMINI_API_KEY=your_gemini_api_key
```

Keep API keys out of source control. Add any model names, Qdrant connection settings, or other variables required by your current configuration to `.env` as well.

### 5. Start Qdrant

If the repository includes the Docker Compose configuration:

```bash
docker compose up -d
```

Make sure the Qdrant URL and collection vector size in the application configuration match the running instance and the embedding dimension used by the Gemini embedding model.

### 6. Start the API

From the repository root, run the FastAPI application using the entry point defined in the project. For the `api/main.py` layout:

```bash
uvicorn api.main:app --reload
```

If your checked-out branch uses a different FastAPI entry point, adjust the module path accordingly.

### 7. Run the Inngest development server

Start the Inngest development server separately and point it to the local FastAPI/Inngest endpoint configured by the application. The exact command and endpoint depend on the Inngest SDK and local configuration in the repository.

## Evaluation

The `evaluation/` and `experiments/` modules are intended for testing the behaviour of the retrieval and decision pipeline, including whether the system retrieves useful evidence and whether it answers or abstains appropriately.

Evaluation is an ongoing part of the project. No benchmark score or production-level reliability claim is included here; results should be added only when they have been measured on a defined test set and can be reproduced.

## Current Scope and Possible Extensions

Potential next steps include:

- Build a representative evaluation set with questions and expected supporting evidence.
- Track retrieval quality, decision accuracy, answer faithfulness, latency, and model/API usage.
- Add metadata filtering and hybrid lexical-plus-vector retrieval.
- Improve source-level references and citation presentation in generated answers.
- Expand testing across multiple documents and more difficult queries.

## License

MIT License
