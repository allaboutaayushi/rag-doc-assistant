"""Tests that run without any OpenAI key — they cover the chunking logic
and metadata normalization, which is the deterministic core of ingestion."""
import os
import tempfile

from app.services.document_loader import process_file, split_documents
from langchain_core.documents import Document


def test_split_attaches_clean_metadata():
    docs = [
        Document(
            page_content="A" * 2500,
            metadata={"page": 0, "junk": "should be dropped"},
        )
    ]
    chunks = split_documents(docs, source_name="sample.pdf")

    assert len(chunks) > 1  # long text should split into multiple chunks
    for i, chunk in enumerate(chunks):
        assert chunk.metadata["source"] == "sample.pdf"
        assert chunk.metadata["chunk_index"] == i
        # 0-indexed page should be presented as 1-indexed
        assert chunk.metadata["page"] == 1
        assert "junk" not in chunk.metadata


def test_process_txt_file():
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".txt", delete=False, encoding="utf-8"
    ) as f:
        f.write("The quick brown fox. " * 200)
        path = f.name

    try:
        chunks = process_file(path, source_name="notes.txt")
        assert len(chunks) >= 1
        assert all(c.metadata["source"] == "notes.txt" for c in chunks)
    finally:
        os.remove(path)


def test_unsupported_extension_raises():
    with tempfile.NamedTemporaryFile(suffix=".xyz", delete=False) as f:
        path = f.name
    try:
        import pytest

        with pytest.raises(ValueError):
            process_file(path, source_name="bad.xyz")
    finally:
        os.remove(path)
