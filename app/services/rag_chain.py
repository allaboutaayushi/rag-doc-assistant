"""The retrieval-augmented generation chain."""
from typing import List, Tuple

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

from app.core.config import get_settings
from app.services.vector_store import VectorStore

# A grounding-focused prompt: the model must answer only from context,
# and explicitly say when the context is insufficient. This is the main
# lever for reducing hallucination in the RAG workflow.
SYSTEM_PROMPT = """You are a precise document assistant. Answer the user's \
question using ONLY the context provided below. Follow these rules:

1. If the answer is not contained in the context, say: "I don't have enough \
information in the provided documents to answer that." Do not invent facts.
2. Be concise and specific. Quote figures, names, and dates exactly as written.
3. When helpful, reference which part of the source the answer came from.

Context:
{context}"""

USER_PROMPT = "Question: {question}"


def _format_context(docs: List[Document]) -> str:
    """Render retrieved chunks into a numbered, source-tagged block."""
    blocks = []
    for i, doc in enumerate(docs, start=1):
        src = doc.metadata.get("source", "unknown")
        page = doc.metadata.get("page")
        tag = f"[{i}] Source: {src}"
        if page is not None:
            tag += f", page {page}"
        blocks.append(f"{tag}\n{doc.page_content}")
    return "\n\n".join(blocks)


class RAGChain:
    """Encapsulates retrieve -> prompt -> generate."""

    def __init__(self) -> None:
        settings = get_settings()
        self._llm = ChatOpenAI(
            model=settings.chat_model,
            api_key=settings.openai_api_key,
            temperature=0,
        )
        self._prompt = ChatPromptTemplate.from_messages(
            [("system", SYSTEM_PROMPT), ("human", USER_PROMPT)]
        )
        self._parser = StrOutputParser()

    def answer(self, question: str, k: int) -> Tuple[str, List[Document]]:
        """Retrieve context for a question and generate a grounded answer."""
        store = VectorStore.instance()
        docs = store.similarity_search(question, k=k)

        if not docs:
            return (
                "No documents have been indexed yet. Please upload a "
                "document first.",
                [],
            )

        context = _format_context(docs)
        chain = self._prompt | self._llm | self._parser
        answer = chain.invoke({"context": context, "question": question})
        return answer, docs
