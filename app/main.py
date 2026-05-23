"""FastAPI application entrypoint for the RAG document assistant."""
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import router

app = FastAPI(
    title="AI Document Assistant (RAG)",
    description=(
        "A retrieval-augmented generation service over your documents. "
        "Upload PDFs, Markdown, or text files, then ask questions and get "
        "answers grounded in the source material with citations.\n\n"
        "**Stack:** LangChain · FastAPI · ChromaDB · OpenAI"
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router, prefix="/api")


@app.get("/", tags=["system"], include_in_schema=False)
def root() -> dict:
    return {
        "name": "AI Document Assistant (RAG)",
        "docs": "/docs",
        "health": "/api/health",
    }
