# 🧠 DocuMind AI — RAG-Based Document Q&A System

A production-grade AI document assistant built with **LangChain**, **ChromaDB**, **FastAPI**, and **OpenAI GPT**.  
Upload any PDF, TXT, or DOCX → ask questions → get grounded, hallucination-resistant answers.

---

## 🏗️ Architecture

```
User Question
     │
     ▼
[FastAPI Backend]
     │
     ├─► Embed question (OpenAI text-embedding-ada-002)
     │
     ├─► Semantic Search → ChromaDB Vector Store
     │         │
     │         └─► Top-4 most relevant chunks retrieved
     │
     ├─► Build prompt: [context chunks + question]
     │
     └─► LLM (GPT-3.5-turbo) → Grounded Answer
```

**RAG Pipeline Steps:**
1. **Chunking** — Document split into 500-token overlapping chunks (`RecursiveCharacterTextSplitter`)
2. **Embedding** — Each chunk vectorized via `text-embedding-ada-002`
3. **Storage** — Vectors persisted in ChromaDB (`./chroma_store`)
4. **Retrieval** — User question embedded → cosine similarity search → top-k chunks returned
5. **Generation** — Chunks + question sent to LLM with structured prompt → answer generated

---

## 🚀 Quick Start

### Prerequisites
- Python 3.11+
- OpenAI API key ([get one here](https://platform.openai.com/api-keys))

### 1. Clone and setup

```bash
git clone https://github.com/YOUR_USERNAME/documind-ai.git
cd documind-ai/backend

python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure environment

```bash
cp .env.example .env
# Edit .env and add your OPENAI_API_KEY
```

### 3. Run backend

```bash
uvicorn main:app --reload
# API running at http://localhost:8000
# Swagger docs at http://localhost:8000/docs
```

### 4. Open frontend

```bash
# Just open frontend/index.html in your browser
# Or serve it:
cd ../frontend && python -m http.server 3000
```

### Docker (full stack)

```bash
cp backend/.env.example .env
# Add OPENAI_API_KEY to .env
docker-compose up --build
# Frontend: http://localhost:3000
# Backend:  http://localhost:8000
```

---

## 📡 API Reference

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/health` | Health check |
| `POST` | `/upload` | Upload & index a document |
| `POST` | `/query` | Ask a question (RAG) |
| `GET` | `/documents/count` | Get chunk count in vector store |
| `DELETE` | `/documents` | Clear all documents |

### Example: Upload
```bash
curl -X POST http://localhost:8000/upload \
  -F "file=@your_document.pdf"
```

### Example: Query
```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What is the main conclusion of the document?"}'
```

**Response:**
```json
{
  "answer": "The main conclusion is...",
  "sources": ["your_document.pdf"],
  "confidence": "high"
}
```

---

## 📊 AI Quality Evaluation (RAGAS)

```bash
cd backend
python evaluate.py
```

Measures:
- **Faithfulness** — Is the answer grounded in the retrieved context?
- **Answer Relevancy** — Does the answer address the question?
- **Context Recall** — Were the right chunks retrieved?

---

## 🛠️ Tech Stack

| Layer | Technology |
|-------|-----------|
| LLM | OpenAI GPT-3.5-turbo |
| Embeddings | OpenAI text-embedding-ada-002 |
| Orchestration | LangChain |
| Vector DB | ChromaDB |
| Backend | FastAPI + Python 3.11 |
| Frontend | Vanilla HTML/CSS/JS |
| Container | Docker + Docker Compose |
| CI/CD | GitHub Actions |

---

## 📁 Project Structure

```
documind-ai/
├── backend/
│   ├── main.py            # FastAPI app, route definitions
│   ├── rag_pipeline.py    # Core RAG logic (chunking, embedding, retrieval, generation)
│   ├── evaluate.py        # RAGAS evaluation script
│   ├── requirements.txt
│   ├── Dockerfile
│   └── .env.example
├── frontend/
│   └── index.html         # Chat UI (upload + Q&A)
├── .github/
│   └── workflows/
│       └── ci.yml         # CI: lint, test, docker build
├── docker-compose.yml
└── README.md
```

---

## 🔒 Guardrails

- Prompt template explicitly instructs LLM to answer **only from context**
- If answer not found: returns `"I couldn't find that in the uploaded documents"`
- Temperature set to `0` for deterministic, hallucination-resistant output
- Confidence scoring based on retrieved chunk count

---

## 📝 License

MIT
