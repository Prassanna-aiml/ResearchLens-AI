declare module "virtual:researchlens-evaluation" {
  export type RetrievalRow = {
    strategy: string;
    n: number;
    latency: number;
    cutoffs: Record<string, { recall: number; mrr: number; ndcg: number }>;
  };
  const snapshot: {
    version: string;
    papers: number;
    cases: number;
    retrievalDate: string;
    text: RetrievalRow[];
    visuals: RetrievalRow[];
    promoted: RetrievalRow[];
    metrics: Record<string, Record<string, number>>;
    pipelines: {
      name: string;
      n: number;
      mean_ms: number;
      median_ms: number;
      p95_ms: number;
      tokens: number | null;
    }[];
    tokenTotals: Record<string, number>;
  };
  export default snapshot;
}
