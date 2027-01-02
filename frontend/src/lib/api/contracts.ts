import { z } from "zod";

const id = z.string();
const count = z.number().int().nonnegative();
const page = z.number().int().positive();
const section = z
  .object({ title: z.string(), path: z.array(z.string()) })
  .nullish();
export const document = z.object({
  document_id: id,
  filename: z.string(),
  page_count: count,
  total_words: count,
  metadata: z.object({
    title: z.string(),
    author: z.string(),
    subject: z.string(),
    keywords: z.string(),
  }),
  duplicate: z.boolean(),
  total_indexed: count,
  indexing_status: z.string(),
  message: z.string(),
  visual_ingestion: z.object({ status: z.string() }),
});
export const visualAsset = z.object({
  asset_id: id,
  document_id: id,
  filename: z.string(),
  page_number: page,
  visual_type: z.string(),
  label: z.string(),
  caption: z.string(),
  section,
});
export const textSource = z.object({
  source_id: page,
  document_id: id,
  filename: z.string(),
  page_number: page,
  text: z.string(),
  section,
  citation: z.string(),
});
const visualSource = z.object({
  source_id: page,
  modality: z.literal("visual"),
  asset: visualAsset,
  citation: z.string(),
});
const source = z.union([visualSource, textSource]);
const answer = z.object({
  exchange_id: z.string().nullish(),
  question: z.string(),
  answer: z.string(),
  status: z.string(),
  total_time_ms: z.number(),
});
export const rag = answer.extend({
  sources: z.array(textSource),
  model: z.string(),
});
export const multimodal = answer.extend({
  sources: z.array(source),
  cited_source_ids: z.array(page),
  model: z.string(),
});
export const agent = answer.extend({
  sources: z.array(source),
  cited_source_ids: z.array(page),
  intent: z.string(),
  tool: z.string(),
  routing_reason: z.string(),
  evidence_status: z.string(),
  attempts: count,
  max_attempts: count,
  trace: z.array(
    z.object({
      sequence: page,
      node: z.string(),
      action: z.string(),
      duration_ms: z.number(),
      attempt: count,
    }),
  ),
});
export const paper = z.object({
  arxiv_id: id,
  title: z.string(),
  abstract: z.string(),
  authors: z.array(z.object({ name: z.string() })),
  published_at: z.string(),
  categories: z.array(z.string()),
  abstract_url: z.url(),
  pdf_url: z.url(),
});
export const discovery = z.object({
  total_results: count,
  start: count,
  max_results: page,
  returned_results: count,
  papers: z.array(paper),
  cached: z.boolean(),
});
export const imported = z.object({ arxiv_id: id, document });
export const manifest = z.object({
  visuals: z.array(z.object({ asset: visualAsset })),
});
export const comparison = z.object({
  exchange_id: z.string().nullish(),
  question: z.string(),
  status: z.string(),
  model: z.string(),
  summary: z.string(),
  papers: z.array(
    z.object({ document_id: id, filename: z.string(), indexed_chunks: count }),
  ),
  comparisons: z.array(
    z.object({
      dimension: z.string(),
      comparability: z.string(),
      synthesis: z.string(),
      findings: z.array(
        z.object({
          document_id: id,
          status: z.string(),
          finding: z.string(),
          source_ids: z.array(page),
        }),
      ),
      source_ids: z.array(page),
      limitations: z.array(z.string()),
    }),
  ),
  evidence: z.array(
    z.object({
      document_id: id,
      retrieved_chunks: count,
      context_chunks: count,
      cited_chunks: count,
    }),
  ),
  sources: z.array(textSource),
  limitations: z.array(z.string()),
  total_time_ms: z.number(),
});
const exchangeFields = {
  id: z.string(),
  input: z.object({ query: z.string(), document_ids: z.array(z.string()) }),
  unavailable_document_ids: z.array(z.string()).optional(),
};
export const exchange = z.discriminatedUnion("mode", [
  z.object({
    ...exchangeFields,
    mode: z.enum(["text", "multimodal", "agent"]),
    answer: z.union([agent, multimodal, rag]),
  }),
  z.object({
    ...exchangeFields,
    mode: z.literal("comparison"),
    answer: comparison,
  }),
]);

export const health = z.object({
  status: z.string(),
  service: z.string(),
  version: z.string(),
});

export type ResearchDocument = z.infer<typeof document>;
export type VisualAsset = z.infer<typeof visualAsset>;
export type Source = z.infer<typeof source>;
export type Answer =
  z.infer<typeof rag> | z.infer<typeof multimodal> | z.infer<typeof agent>;
export type ResearchMode = "text" | "multimodal" | "agent";
export type ResearchInput = { query: string; document_ids: string[] };
export type DiscoveryInput = {
  query: string;
  start: number;
  categories: string[];
  sort_by: "relevance" | "submittedDate";
};
