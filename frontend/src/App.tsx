import { useCallback, useState } from "react";
import {
  api,
  type IngestRequest,
  type QueryRequest,
  type QueryResponse,
  type RetrievedChunk,
} from "./lib/api";

function ChunkList({ chunks, title }: { chunks: RetrievedChunk[]; title: string }) {
  return (
    <div>
      <h3>{title}</h3>
      {chunks.length === 0 ? (
        <p className="muted">None</p>
      ) : (
        chunks.map((c) => (
          <div key={c.id} className="chunk">
            <div className="meta">
              score {c.score.toFixed(3)}
              {c.rank != null && ` · rank ${c.rank}`}
            </div>
            {c.text}
          </div>
        ))
      )}
    </div>
  );
}

export default function App() {
  const [docText, setDocText] = useState("");
  const [ingestStatus, setIngestStatus] = useState<string | null>(null);
  const [ingestLoading, setIngestLoading] = useState(false);

  const [query, setQuery] = useState("");
  const [useRerank, setUseRerank] = useState(true);
  const [rerankProvider, setRerankProvider] = useState<string>("bge");
  const [topK, setTopK] = useState(5);
  const [generateAnswer, setGenerateAnswer] = useState(true);
  const [result, setResult] = useState<QueryResponse | null>(null);
  const [queryError, setQueryError] = useState<string | null>(null);
  const [queryLoading, setQueryLoading] = useState(false);

  const handleIngest = useCallback(async () => {
    if (!docText.trim()) return;
    setIngestLoading(true);
    setIngestStatus(null);
    try {
      const body: IngestRequest = {
        documents: [{ text: docText.trim(), metadata: {} }],
      };
      const res = await api.post("/documents", body);
      setIngestStatus(`Ingested ${res.data.count} document(s).`);
      setDocText("");
    } catch (err: unknown) {
      const msg =
        err && typeof err === "object" && "response" in err
          ? String(
              (err as { response?: { data?: { detail?: string } } }).response?.data?.detail ?? "Request failed"
            )
          : "Request failed";
      setIngestStatus(msg);
    } finally {
      setIngestLoading(false);
    }
  }, [docText]);

  const handleQuery = useCallback(async () => {
    if (!query.trim()) return;
    setQueryLoading(true);
    setQueryError(null);
    setResult(null);
    try {
      const body: QueryRequest = {
        query: query.trim(),
        use_rerank: useRerank,
        rerank_provider: useRerank ? rerankProvider : null,
        top_k: topK,
        generate_answer: generateAnswer,
      };
      const res = await api.post<QueryResponse>("/query", body);
      setResult(res.data);
    } catch (err: unknown) {
      const msg =
        err && typeof err === "object" && "response" in err
          ? String(
              (err as { response?: { data?: { detail?: string } } }).response?.data?.detail ?? "Query failed"
            )
          : "Query failed";
      setQueryError(msg);
    } finally {
      setQueryLoading(false);
    }
  }, [query, useRerank, rerankProvider, topK, generateAnswer]);

  return (
    <div>
      <header style={{ marginBottom: "1.5rem" }}>
        <h1>Re-ranking Pipeline</h1>
        <p className="muted">
          Cross-encoder re-ranking (Cohere or BGE) to improve top-k relevance for RAG.
        </p>
      </header>

      <section className="card">
        <h2>1. Add documents (optional)</h2>
        <p className="muted" style={{ marginBottom: "0.75rem" }}>
          Sample documents are pre-seeded. Add more to compare retrieval vs re-ranked order.
        </p>
        <label>Document text</label>
        <textarea
          value={docText}
          onChange={(e) => setDocText(e.target.value)}
          placeholder="Paste a paragraph..."
          rows={3}
        />
        <div style={{ marginTop: "0.5rem" }}>
          <button onClick={handleIngest} disabled={ingestLoading || !docText.trim()}>
            {ingestLoading ? "Ingesting…" : "Ingest"}
          </button>
        </div>
        {ingestStatus && (
          <p
            className={ingestStatus.startsWith("Ingested") ? "success" : "error"}
            style={{ marginTop: "0.5rem" }}
          >
            {ingestStatus}
          </p>
        )}
      </section>

      <section className="card">
        <h2>2. Query with re-ranking</h2>
        <label>Question</label>
        <input
          type="text"
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          placeholder="e.g. What are the payment terms for late invoices?"
        />
        <div style={{ marginTop: "0.75rem" }}>
          <div className="checkbox-row">
            <input
              type="checkbox"
              id="rerank"
              checked={useRerank}
              onChange={(e) => setUseRerank(e.target.checked)}
            />
            <label htmlFor="rerank">Use re-ranking</label>
          </div>
          {useRerank && (
            <div style={{ marginBottom: "0.5rem" }}>
              <label>Re-rank provider</label>
              <select
                value={rerankProvider}
                onChange={(e) => setRerankProvider(e.target.value)}
                style={{ width: "auto", minWidth: "140px" }}
              >
                <option value="bge">BGE (local)</option>
                <option value="cohere">Cohere (API)</option>
              </select>
            </div>
          )}
          <div className="checkbox-row">
            <input
              type="checkbox"
              id="answer"
              checked={generateAnswer}
              onChange={(e) => setGenerateAnswer(e.target.checked)}
            />
            <label htmlFor="answer">Generate answer</label>
          </div>
          <div style={{ display: "flex", alignItems: "center", gap: "0.5rem", marginTop: "0.25rem" }}>
            <label style={{ marginBottom: 0 }}>Top-K</label>
            <input
              type="number"
              min={1}
              max={20}
              value={topK}
              onChange={(e) => setTopK(Number(e.target.value) || 5)}
              style={{ width: "4rem" }}
            />
          </div>
        </div>
        <div style={{ marginTop: "0.75rem" }}>
          <button onClick={handleQuery} disabled={queryLoading || !query.trim()}>
            {queryLoading ? "Running…" : "Run query"}
          </button>
        </div>
        {queryError && (
          <p className="error" style={{ marginTop: "0.5rem" }}>
            {queryError}
          </p>
        )}
      </section>

      {result && (
        <section className="card">
          <h2>Results</h2>
          <p className="muted">Query: &quot;{result.query}&quot;</p>
          {result.use_rerank && (
            <p className="muted" style={{ marginTop: "0.25rem" }}>
              Re-rank provider: {result.rerank_provider ?? "—"}
            </p>
          )}

          <div className="two-cols" style={{ marginTop: "1rem" }}>
            <ChunkList
              chunks={result.retrieved_before_rerank}
              title="Before re-rank (retrieval order)"
            />
            <ChunkList
              chunks={result.retrieved}
              title="After re-rank (final top-k)"
            />
          </div>

          {result.answer != null && (
            <div style={{ marginTop: "1rem" }}>
              <h3>Answer</h3>
              <div className="chunk" style={{ background: "#1e293b" }}>
                {result.answer}
              </div>
            </div>
          )}
        </section>
      )}

      <footer className="muted" style={{ marginTop: "2rem", fontSize: "0.8rem" }}>
        Project 9 · Re-ranking Pipeline
      </footer>
    </div>
  );
}
