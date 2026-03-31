const API_BASE = process.env.NEXT_PUBLIC_API_BASE ?? "http://localhost:8000";
const DEFAULT_TIMEOUT_MS = 90000;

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

export type GraphNeighbor = {
  id: string;
  label: string;
  type: string;
  edge_type: string;
  confidence: number;
};

export type GraphEvidenceChunk = {
  chunk_id: string;
  paper_id?: string;
  source: string;
  page_start: number;
  page_end: number;
  section_title?: string;
  paragraph_index?: number;
  text: string;
  contains_formula?: boolean;
  contains_image?: boolean;
  formula_placeholders?: string[];
  image_placeholders?: string[];
  confidence: number;
  edge_type: string;
  extraction_method?: string;
};

export type GraphNodeDetail = {
  node: {
    id: string;
    label: string;
    type: string;
    [key: string]: unknown;
  };
  neighbors: GraphNeighbor[];
  evidence_chunks: GraphEvidenceChunk[];
  neighbor_count: number;
};

function withTimeout(init: RequestInit | undefined, timeoutMs: number): RequestInit {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  return {
    ...(init || {}),
    signal: controller.signal,
    headers: {
      ...(init?.headers || {}),
    },
    __timer: timer,
  } as RequestInit;
}

async function fetchWithRetry(input: RequestInfo | URL, init?: RequestInit, retries = 1, timeoutMs = DEFAULT_TIMEOUT_MS): Promise<Response> {
  let lastError: unknown;
  for (let i = 0; i <= retries; i += 1) {
    let timedInit: RequestInit | undefined;
    try {
      timedInit = withTimeout(init, timeoutMs);
      const resp = await fetch(input, timedInit);
      return resp;
    } catch (err) {
      lastError = err;
      if (i < retries) {
        await new Promise((r) => setTimeout(r, 400 * (i + 1)));
      }
    } finally {
      const anyInit = timedInit as RequestInit & { __timer?: ReturnType<typeof setTimeout> };
      if (anyInit?.__timer) clearTimeout(anyInit.__timer);
    }
  }

  if (lastError instanceof DOMException && lastError.name === "AbortError") {
    throw new Error(`请求超时（>${Math.round(timeoutMs / 1000)}s），后端可能正在忙：${API_BASE}`);
  }
  throw lastError instanceof Error ? lastError : new Error(String(lastError));
}

export async function checkHealth(): Promise<boolean> {
  try {
    const r = await fetchWithRetry(`${API_BASE}/health`, undefined, 0, 8000);
    return r.ok;
  } catch {
    return false;
  }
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
    120000,
  );
  if (!r.ok) throw new Error(await r.text());
  return r.json();
}

export async function fetchGraph(query: string, focusType = ""): Promise<GraphResponse> {
  const params = new URLSearchParams({ query });
  if (focusType.trim()) params.set("focus_type", focusType.trim());
  const r = await fetchWithRetry(`${API_BASE}/graph?${params.toString()}`, undefined, 1, 30000);
  if (!r.ok) throw new Error(await r.text());
  return r.json();
}

export async function fetchGraphNodeDetail(nodeId: string, topKChunks = 8): Promise<GraphNodeDetail> {
  const encodedNode = encodeURIComponent(nodeId);
  const r = await fetchWithRetry(`${API_BASE}/graph/node/${encodedNode}?top_k_chunks=${topKChunks}`, undefined, 1, 30000);
  if (!r.ok) throw new Error(await r.text());
  return r.json();
}

export function openAskStream(query: string): EventSource {
  return new EventSource(`${API_BASE}/ask-stream?query=${encodeURIComponent(query)}`);
}
