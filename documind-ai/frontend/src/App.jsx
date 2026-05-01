import { useState, useRef } from "react";
import "./App.css";

const API = "http://localhost:8000";

export default function App() {
  const [file, setFile]         = useState(null);
  const [uploading, setUploading] = useState(false);
  const [uploadMsg, setUploadMsg] = useState("");
  const [question, setQuestion] = useState("");
  const [loading, setLoading]   = useState(false);
  const [result, setResult]     = useState(null);
  const [chat, setChat]         = useState([]);
  const fileRef = useRef();

  // ── Upload document ──────────────────────────────────────────────────────────
  async function handleUpload() {
    if (!file) return;
    setUploading(true);
    setUploadMsg("");

    const form = new FormData();
    form.append("file", file);

    try {
      const res  = await fetch(`${API}/upload`, { method: "POST", body: form });
      const data = await res.json();
      setUploadMsg(`✅ Indexed ${data.chunks_indexed} chunks from "${data.filename}"`);
    } catch {
      setUploadMsg("❌ Upload failed. Is the backend running?");
    } finally {
      setUploading(false);
    }
  }

  // ── Query ────────────────────────────────────────────────────────────────────
  async function handleQuery() {
    if (!question.trim()) return;
    setLoading(true);
    const q = question;
    setQuestion("");

    setChat(prev => [...prev, { role: "user", text: q }]);

    try {
      const res  = await fetch(`${API}/query`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question: q, top_k: 4 }),
      });
      const data = await res.json();
      setResult(data);
      setChat(prev => [...prev, { role: "ai", text: data.answer, confidence: data.confidence, sources: data.sources }]);
    } catch {
      setChat(prev => [...prev, { role: "ai", text: "Error contacting the backend.", confidence: "low", sources: [] }]);
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="app">
      <header>
        <h1>📄 DocuMind AI</h1>
        <p>Upload a document. Ask anything about it.</p>
      </header>

      {/* Upload panel */}
      <section className="upload-panel">
        <input
          ref={fileRef}
          type="file"
          accept=".pdf,.txt"
          onChange={e => setFile(e.target.files[0])}
          style={{ display: "none" }}
        />
        <button className="btn-secondary" onClick={() => fileRef.current.click()}>
          {file ? `📎 ${file.name}` : "Choose PDF or TXT"}
        </button>
        <button className="btn-primary" onClick={handleUpload} disabled={!file || uploading}>
          {uploading ? "Uploading…" : "Upload & Index"}
        </button>
        {uploadMsg && <p className="upload-msg">{uploadMsg}</p>}
      </section>

      {/* Chat window */}
      <section className="chat-window">
        {chat.length === 0 && (
          <p className="placeholder">Upload a document above, then ask a question below.</p>
        )}
        {chat.map((msg, i) => (
          <div key={i} className={`bubble ${msg.role}`}>
            {msg.role === "ai" && (
              <span className={`badge badge-${msg.confidence}`}>{msg.confidence} confidence</span>
            )}
            <p>{msg.text}</p>
            {msg.role === "ai" && msg.sources?.length > 0 && (
              <details className="sources">
                <summary>View retrieved chunks ({msg.sources.length})</summary>
                {msg.sources.map((s, j) => (
                  <div key={j} className="source-chunk">
                    <strong>{s.source} — chunk {s.chunk}</strong>
                    <p>{s.text}</p>
                  </div>
                ))}
              </details>
            )}
          </div>
        ))}
        {loading && <div className="bubble ai loading">Thinking…</div>}
      </section>

      {/* Input */}
      <section className="input-row">
        <input
          type="text"
          value={question}
          onChange={e => setQuestion(e.target.value)}
          onKeyDown={e => e.key === "Enter" && handleQuery()}
          placeholder="Ask a question about your document…"
        />
        <button className="btn-primary" onClick={handleQuery} disabled={loading || !question.trim()}>
          Ask
        </button>
      </section>
    </div>
  );
}
