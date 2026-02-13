import axios from "axios";

const baseURL = import.meta.env.VITE_API_BASE_URL ?? "/api";

export const api = axios.create({
  baseURL,
  headers: { "Content-Type": "application/json" },
});

export interface DocumentInput {
  text: string;
  metadata?: Record<string, unknown>;
}

export interface IngestRequest {
  documents: DocumentInput[];
}

export interface RetrievedChunk {
  id: string;
  text: string;
  score: number;
  metadata: Record<string, unknown>;
  rank?: number;
}

export interface QueryRequest {
  query: string;
  use_rerank?: boolean;
  rerank_provider?: string | null;
  top_k?: number;
  generate_answer?: boolean;
}

export interface QueryResponse {
  query: string;
  use_rerank: boolean;
  rerank_provider: string | null;
  retrieved_before_rerank: RetrievedChunk[];
  retrieved: RetrievedChunk[];
  answer: string | null;
}
