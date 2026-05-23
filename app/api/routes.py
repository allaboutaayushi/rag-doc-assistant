"""API route handlers."""
import os
import shutil
import tempfile

from fastapi import APIRouter, File, HTTPException, UploadFile

from app.core.config import get_settings
from app.models.schemas import (
    HealthResponse,
    IngestResponse,
    QueryRequest,
    QueryResponse,
    SourceChunk,
    StatsResponse,
)
from app.services.document_loader import process_file
from app.services.rag_chain import RAGChain
from app.services.vector_store import VectorStore

router = APIRouter()

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md"}


@router.get("/health", response_model=HealthResponse, tags=["system"])
def health() -> HealthResponse:
    settings = get_settings()
    try:
        count = VectorStore.instance().count()
    except Exception:
        count = 0
    return HealthResponse(
        status="ok",
        openai_configured=bool(settings.openai_api_key),
        chunks_indexed=count,
    )


@router.post("/ingest", response_model=IngestResponse, tags=["documents"])
async def ingest(file: UploadFile = File(...)) -> IngestResponse:
    """Upload a PDF/TXT/MD file, chunk it, embed it, and store it."""
    settings = get_settings()
    filename = file.filename or "upload"
    ext = os.path.splitext(filename)[1].lower()

    if ext not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{ext}'. "
            f"Supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))}",
        )

    # Stream the upload to a temp file so we never hold the whole thing
    # in memory, and enforce the size limit while reading.
    max_bytes = settings.max_upload_mb * 1024 * 1024
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            delete=False, suffix=ext
        ) as tmp:
            tmp_path = tmp.name
            size = 0
            while chunk := await file.read(1024 * 1024):
                size += len(chunk)
                if size > max_bytes:
                    raise HTTPException(
                        status_code=413,
                        detail=f"File exceeds {settings.max_upload_mb} MB limit.",
                    )
                tmp.write(chunk)

        chunks = process_file(tmp_path, source_name=filename)
        if not chunks:
            raise HTTPException(
                status_code=422,
                detail="No extractable text found in the document.",
            )

        store = VectorStore.instance()
        added = store.add_chunks(chunks)
        total = store.count()
    except HTTPException:
        raise
    except Exception as exc:  # surface parsing/embedding errors cleanly
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)

    return IngestResponse(
        filename=filename,
        chunks_added=added,
        total_chunks_in_store=total,
    )


@router.post("/query", response_model=QueryResponse, tags=["documents"])
def query(req: QueryRequest) -> QueryResponse:
    """Ask a question; get an answer grounded in the indexed documents."""
    settings = get_settings()
    if not settings.openai_api_key:
        raise HTTPException(
            status_code=503,
            detail="OPENAI_API_KEY is not configured on the server.",
        )

    k = req.k or settings.retrieval_k
    rag = RAGChain()
    answer, docs = rag.answer(req.question, k=k)

    sources = [
        SourceChunk(
            source=d.metadata.get("source", "unknown"),
            page=d.metadata.get("page"),
            chunk_index=d.metadata.get("chunk_index"),
            excerpt=(d.page_content[:300] + "...")
            if len(d.page_content) > 300
            else d.page_content,
        )
        for d in docs
    ]
    return QueryResponse(question=req.question, answer=answer, sources=sources)


@router.get("/stats", response_model=StatsResponse, tags=["system"])
def stats() -> StatsResponse:
    settings = get_settings()
    store = VectorStore.instance()
    docs = store.list_documents()
    return StatsResponse(
        collection_name=settings.collection_name,
        total_chunks=store.count(),
        distinct_documents=len(docs),
        documents=docs,
    )
