"""
DocuMind AI - RAG-Based Document Q&A System
FastAPI Backend
"""

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional
import uvicorn

from rag_pipeline import RAGPipeline

app = FastAPI(
    title="DocuMind AI",
    description="RAG-Based Document Question Answering System",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize RAG Pipeline
rag = RAGPipeline()


class QueryRequest(BaseModel):
    question: str
    session_id: Optional[str] = "default"


class QueryResponse(BaseModel):
    answer: str
    sources: list[str]
    confidence: str


@app.get("/")
def root():
    return {"message": "DocuMind AI is running", "status": "ok"}


@app.get("/health")
def health():
    return {"status": "healthy"}


@app.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    """
    Upload and process a document.
    Handles PDF, TXT, and DOCX files.
    - Reads file content
    - Splits into chunks
    - Generates embeddings
    - Stores in ChromaDB vector database
    """
    allowed_types = [
        "application/pdf",
        "text/plain",
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
    ]

    if file.content_type not in allowed_types:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type. Supported: PDF, TXT, DOCX"
        )

    content = await file.read()

    try:
        result = rag.ingest_document(content, file.filename, file.content_type)
        return {
            "message": "Document processed successfully",
            "filename": file.filename,
            "chunks_created": result["chunks"],
            "doc_id": result["doc_id"]
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/query", response_model=QueryResponse)
async def query_document(request: QueryRequest):
    """
    Query ingested documents using RAG pipeline.
    - Embeds the user question
    - Performs semantic search in ChromaDB
    - Retrieves top-k relevant chunks
    - Sends context + question to LLM
    - Returns grounded answer with source references
    """
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty")

    try:
        result = rag.query(request.question)
        return QueryResponse(
            answer=result["answer"],
            sources=result["sources"],
            confidence=result["confidence"]
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.delete("/documents")
def clear_documents():
    """Clear all documents from the vector store."""
    rag.clear()
    return {"message": "All documents cleared from vector store"}


@app.get("/documents/count")
def document_count():
    """Get number of chunks stored in the vector database."""
    count = rag.get_chunk_count()
    return {"chunks_in_store": count}


if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
