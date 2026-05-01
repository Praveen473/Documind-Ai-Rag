"""
RAG Pipeline - Core Logic
Handles document ingestion, embedding, vector storage, and LLM querying.
"""

import os
import uuid
import io
from typing import Optional

import chromadb
from chromadb.config import Settings

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
from langchain_community.vectorstores import Chroma

import tempfile

# ── Configuration ─────────────────────────────────────────────────────────────
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
CHUNK_SIZE     = int(os.getenv("CHUNK_SIZE", 500))
CHUNK_OVERLAP  = int(os.getenv("CHUNK_OVERLAP", 50))
TOP_K_RESULTS  = int(os.getenv("TOP_K_RESULTS", 4))
LLM_MODEL      = os.getenv("LLM_MODEL", "gpt-3.5-turbo")
CHROMA_DIR     = os.getenv("CHROMA_DIR", "./chroma_store")

# ── Prompt Template ────────────────────────────────────────────────────────────
RAG_PROMPT = PromptTemplate(
    input_variables=["context", "question"],
    template="""You are DocuMind AI, a precise document assistant.
Use ONLY the context below to answer the question.
If the answer is not in the context, say: "I couldn't find that in the uploaded documents."
Do NOT make up information.

Context:
{context}

Question: {question}

Answer:"""
)


class RAGPipeline:
    """
    End-to-end RAG pipeline:
      1. Ingest  → chunk → embed → store in ChromaDB
      2. Query   → embed question → semantic search → LLM generation
    """

    def __init__(self):
        self.embeddings = OpenAIEmbeddings(openai_api_key=OPENAI_API_KEY)
        self.llm = ChatOpenAI(
            model_name=LLM_MODEL,
            temperature=0,           # deterministic - reduces hallucination
            openai_api_key=OPENAI_API_KEY
        )
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
            separators=["\n\n", "\n", ". ", " ", ""]
        )
        self.vectorstore = Chroma(
            persist_directory=CHROMA_DIR,
            embedding_function=self.embeddings,
            collection_name="documind"
        )

    # ── Ingestion ──────────────────────────────────────────────────────────────

    def ingest_document(self, content: bytes, filename: str, content_type: str) -> dict:
        """
        Process a document:
          - Parse raw bytes based on content type
          - Split into overlapping chunks
          - Generate embeddings for each chunk
          - Store embeddings + metadata in ChromaDB
        Returns chunk count and a unique doc_id.
        """
        doc_id = str(uuid.uuid4())
        texts  = self._parse_document(content, filename, content_type)
        chunks = self.text_splitter.create_documents(
            texts,
            metadatas=[{"source": filename, "doc_id": doc_id}] * len(texts)
        )
        self.vectorstore.add_documents(chunks)
        self.vectorstore.persist()
        return {"chunks": len(chunks), "doc_id": doc_id}

    def _parse_document(self, content: bytes, filename: str, content_type: str) -> list[str]:
        """Extract raw text from PDF, TXT, or DOCX bytes."""
        with tempfile.NamedTemporaryFile(delete=False, suffix=self._extension(content_type)) as tmp:
            tmp.write(content)
            tmp_path = tmp.name

        if content_type == "application/pdf":
            loader = PyPDFLoader(tmp_path)
            docs   = loader.load()
            return [d.page_content for d in docs]

        elif content_type == "text/plain":
            loader = TextLoader(tmp_path)
            docs   = loader.load()
            return [d.page_content for d in docs]

        elif "wordprocessingml" in content_type:
            import docx
            doc = docx.Document(tmp_path)
            return ["\n".join(p.text for p in doc.paragraphs if p.text.strip())]

        return []

    def _extension(self, content_type: str) -> str:
        mapping = {
            "application/pdf": ".pdf",
            "text/plain": ".txt",
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document": ".docx"
        }
        return mapping.get(content_type, ".tmp")

    # ── Querying ───────────────────────────────────────────────────────────────

    def query(self, question: str) -> dict:
        """
        RAG Query Pipeline:
          1. Embed the question using the same embedding model
          2. Semantic search in ChromaDB (cosine similarity, top-k chunks)
          3. Build context from retrieved chunks
          4. Send [context + question] to LLM with structured prompt
          5. Return grounded answer + source filenames
        """
        retriever = self.vectorstore.as_retriever(
            search_type="similarity",
            search_kwargs={"k": TOP_K_RESULTS}
        )

        qa_chain = RetrievalQA.from_chain_type(
            llm=self.llm,
            chain_type="stuff",          # stuff = all chunks in one context window
            retriever=retriever,
            return_source_documents=True,
            chain_type_kwargs={"prompt": RAG_PROMPT}
        )

        result   = qa_chain({"query": question})
        answer   = result["result"]
        src_docs = result.get("source_documents", [])
        sources  = list({doc.metadata.get("source", "unknown") for doc in src_docs})

        # Simple confidence heuristic based on retrieved chunk count
        confidence = "high" if len(src_docs) >= TOP_K_RESULTS else \
                     "medium" if len(src_docs) > 0 else "low"

        return {"answer": answer, "sources": sources, "confidence": confidence}

    # ── Utilities ──────────────────────────────────────────────────────────────

    def clear(self):
        """Delete all documents from the ChromaDB collection."""
        self.vectorstore.delete_collection()
        self.vectorstore = Chroma(
            persist_directory=CHROMA_DIR,
            embedding_function=self.embeddings,
            collection_name="documind"
        )

    def get_chunk_count(self) -> int:
        """Return total number of chunks stored."""
        return self.vectorstore._collection.count()
