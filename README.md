# AI Document Assistant (RAG)

A retrieval-augmented generation (RAG) service that turns your documents into a
queryable knowledge base. Upload PDFs, Markdown, or text files, then ask
questions in natural language and get answers **grounded in the source
material** — with citations back to the originating document and page.

**Stack:** LangChain · FastAPI · ChromaDB · OpenAI

---

## Why this exists

Large language models hallucinate when asked about information they were never
trained on. RAG fixes this by retrieving relevant passages from *your* documents
at query time and forcing the model to answer only from that retrieved context.
This project implements that pattern end to end:

```
          ┌─────────────┐     ┌──────────────┐     ┌─────────────┐
Upload ──▶ │  Chunk +    │ ──▶ │  Embed +     │ ──▶ │  ChromaDB   │
 (PDF)    │  normalize  │     │  (OpenAI)    │     │  (vectors)  │
          └─────────────┘     └──────────────┘     └─────────────┘
                                                          │
          ┌─────────────┐     ┌──────────────┐     ┌──────▼──────┐
Answer ◀── │  LLM +      │ ◀── │  Grounding   │ ◀── │  Similarity │
+ sources │  citations  │     │  prompt      │     │  search     │
          └─────────────┘     └──────────────┘     └─────────────┘
```

## Features

- **Multi-format ingestion** — PDF, Markdown, and plain text.
- **Semantic retrieval** — OpenAI embeddings + ChromaDB vector similarity search.
- **Hallucination mitigation** — a strict grounding prompt instructs the model
  to answer only from retrieved context and to say so when the answer isn't there.
- **Source citations** — every answer returns the chunks it used, with filename
  and page number.
- **Streaming uploads** with size limits, so large files don't exhaust memory.
- **Auto-generated interactive docs** at `/docs` (Swagger UI) — no separate
  frontend needed.
- **Tests** for the deterministic ingestion/chunking core that run without an
  API key.

## Quickstart

### 1. Clone and install

```bash
git clone https://github.com/<your-username>/rag-doc-assistant.git
cd rag-doc-assistant
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure your API key

```bash
cp .env.example .env
# edit .env and set OPENAI_API_KEY=sk-...
```

### 3. Run the server

```bash
uvicorn app.main:app --reload
```

Open **http://localhost:8000/docs** for the interactive API.

## Usage

### Upload a document

```bash
curl -X POST http://localhost:8000/api/ingest \
  -F "file=@/path/to/document.pdf"
```

### Ask a question

```bash
curl -X POST http://localhost:8000/api/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What is the refund policy?"}'
```

Response:

```json
{
  "question": "What is the refund policy?",
  "answer": "Refunds are available within 30 days of purchase...",
  "sources": [
    { "source": "policy.pdf", "page": 4, "chunk_index": 12, "excerpt": "..." }
  ]
}
```

## API reference

| Method | Endpoint       | Description                                    |
|--------|----------------|------------------------------------------------|
| GET    | `/api/health`  | Service health and index size.                 |
| POST   | `/api/ingest`  | Upload and index a document (PDF/TXT/MD).       |
| POST   | `/api/query`   | Ask a question against the indexed documents.   |
| GET    | `/api/stats`   | Collection stats and list of indexed documents. |

## Configuration

All settings have sensible defaults and can be overridden in `.env`:

| Variable          | Default                  | Description                          |
|-------------------|--------------------------|--------------------------------------|
| `OPENAI_API_KEY`  | —                        | **Required.** Your OpenAI key.       |
| `CHAT_MODEL`      | `gpt-4o-mini`            | Generation model.                    |
| `EMBEDDING_MODEL` | `text-embedding-3-small` | Embedding model.                     |
| `CHUNK_SIZE`      | `1000`                   | Characters per chunk.                |
| `CHUNK_OVERLAP`   | `150`                    | Overlap between chunks.              |
| `RETRIEVAL_K`     | `4`                      | Chunks retrieved per query.          |
| `MAX_UPLOAD_MB`   | `25`                     | Upload size limit.                   |

## Project structure

```
app/
├── main.py              # FastAPI app + middleware
├── api/routes.py        # Endpoint handlers
├── core/config.py       # Env-based settings
├── models/schemas.py    # Request/response models
└── services/
    ├── document_loader.py  # Load + chunk + normalize metadata
    ├── vector_store.py     # ChromaDB + embeddings wrapper
    └── rag_chain.py        # Retrieve → prompt → generate
tests/
└── test_ingestion.py    # Chunking tests (no API key needed)
```

## Running tests

```bash
pytest -v
```

## Design notes

- **Chunking.** A `RecursiveCharacterTextSplitter` splits on paragraph, line,
  and sentence boundaries to keep chunks semantically coherent. Overlap
  preserves context that would otherwise be cut at boundaries.
- **Metadata normalization.** Page numbers are converted to 1-indexed and
  extraneous loader metadata is stripped, so citations are clean and predictable.
- **Grounding prompt.** Temperature is set to 0 and the system prompt forbids
  answering beyond the retrieved context — the two biggest levers for reducing
  hallucination in a RAG system.

## License

MIT
