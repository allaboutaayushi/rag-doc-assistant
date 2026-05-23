"""Load files from disk and split them into chunks for embedding."""
from pathlib import Path
from typing import List

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.core.config import get_settings


def load_document(file_path: str) -> List[Document]:
    """Load a file into LangChain Documents based on its extension.

    Supports: .pdf, .txt, .md
    """
    path = Path(file_path)
    suffix = path.suffix.lower()

    if suffix == ".pdf":
        # Imported lazily so the app starts even if a parser is missing.
        from langchain_community.document_loaders import PyPDFLoader

        loader = PyPDFLoader(str(path))
        docs = loader.load()
    elif suffix in {".txt", ".md"}:
        from langchain_community.document_loaders import TextLoader

        loader = TextLoader(str(path), encoding="utf-8")
        docs = loader.load()
    else:
        raise ValueError(
            f"Unsupported file type '{suffix}'. Supported: .pdf, .txt, .md"
        )

    return docs


def split_documents(docs: List[Document], source_name: str) -> List[Document]:
    """Split documents into overlapping chunks and attach clean metadata."""
    settings = get_settings()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(docs)

    for i, chunk in enumerate(chunks):
        # Normalize metadata so retrieval results are predictable.
        page = chunk.metadata.get("page")
        chunk.metadata = {
            "source": source_name,
            "chunk_index": i,
        }
        if page is not None:
            # PyPDF pages are 0-indexed; present them as 1-indexed.
            chunk.metadata["page"] = int(page) + 1

    return chunks


def process_file(file_path: str, source_name: str) -> List[Document]:
    """Full pipeline: load a file then split it into chunks."""
    docs = load_document(file_path)
    return split_documents(docs, source_name)
