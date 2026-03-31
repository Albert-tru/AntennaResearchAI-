const API_BASE = process.env.NEXT_PUBLIC_API_BASE ?? "http://localhost:8000";

export type RetrievalTraceStep = {
  stage: string;
  route?: string;
  confidence?: number;
  reason?: string;
  keywords?: string[];
  hits?: number;
  top_sources?: string[];
  top_entities?: unknown;
  chapter_mode?: boolean;
  top_k_used?: number;
  [key: string]: unknown;
};

export type AskResponse = {
  query_id: string;
  query: string;
  answer: string;
  route: string;
  route_confidence: number;
  route_reason: string;
  retrieval_trace: RetrievalTraceStep[];
  citations: Array<{ id?: string; source: string; chunk_id: string }>;
  elapsed_ms?: number;
};

export type GraphNode = {
  id: string;
  label: string;
  group?: number;
  type?: string;
  score?: number;
  highlighted?: boolean;
};

export type GraphLink = {
  source: string;
  target: string;
  type?: string;
};

export type GraphResponse = {
  query: string;
  route: string;
  hits: number;
  elapsed_ms: number;
  focus_type?: string;
  highlighted_count?: number;
  query_entities?: {
    frequencies?: string[];
    antennas?: string[];
    scenarios?: string[];
    directivities?: string[];
    techniques?: string[];
    metrics?: string[];
  };
  nodes: GraphNode[];
  links: GraphLink[];
};

async function fetchWithRetry(input: RequestInfo | URL, init?: RequestInit, retries = 1): Promise<Response> {
  let lastError: unknown;
  for (let i = 0; i <= retries; i += 1) {
    try {
      return await fetch(input, init);
    } catch (err) {
      lastError = err;
      if (i < retries) {
        await new Promise((r) => setTimeout(r, 400 * (i + 1)));
      }
    }
  }
  throw lastError instanceof Error ? lastError : new Error(String(lastError));
}

export async function ask(query: string): Promise<AskResponse> {
  const r = await fetchWithRetry(
    `${API_BASE}/ask`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ query }),
    },
    1,
  );
  if (!r.ok) throw new Error(await r.text());
  return r.json();
}

export async function fetchGraph(query: string, focusType = ""): Promise<GraphResponse> {
  const params = new URLSearchParams({ query });
  if (focusType.trim()) params.set("focus_type", focusType.trim());
  const r = await fetchWithRetry(`${API_BASE}/graph?${params.toString()}`, undefined, 1);
  if (!r.ok) throw new Error(await r.text());
  return r.json();
}

export function openAskStream(query: string): EventSource {
  return new EventSource(`${API_BASE}/ask-stream?query=${encodeURIComponent(query)}`);
}
