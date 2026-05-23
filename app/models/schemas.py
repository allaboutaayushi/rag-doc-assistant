"""Pydantic models for API requests and responses."""
from typing import List, Optional

from pydantic import BaseModel, Field


class IngestResponse(BaseModel):
    filename: str
    chunks_added: int
    total_chunks_in_store: int
    message: str = "Document ingested successfully."


class SourceChunk(BaseModel):
    source: str
    page: Optional[int] = None
    chunk_index: Optional[int] = None
    excerpt: str


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1, examples=["What is the refund policy?"])
    k: Optional[int] = Field(
        default=None,
        ge=1,
        le=20,
        description="Override number of chunks to retrieve.",
    )


class QueryResponse(BaseModel):
    question: str
    answer: str
    sources: List[SourceChunk]


class StatsResponse(BaseModel):
    collection_name: str
    total_chunks: int
    distinct_documents: int
    documents: List[str]


class HealthResponse(BaseModel):
    status: str
    openai_configured: bool
    chunks_indexed: int
