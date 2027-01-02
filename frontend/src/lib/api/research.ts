import { z } from "zod";
import { apiUrl, request } from "./client";
import {
  agent,
  comparison,
  discovery,
  document,
  health,
  imported,
  manifest,
  multimodal,
  rag,
} from "./contracts";
import type {
  Answer,
  DiscoveryInput,
  ResearchInput,
  ResearchMode,
} from "./contracts";

export const getHealth = (signal?: AbortSignal) =>
  request("/health", health, signal);

export function upload(file: File) {
  const form = new FormData();
  form.set("file", file);
  return request("/documents/upload", document, undefined, form);
}

export const discover = (input: DiscoveryInput, signal?: AbortSignal) =>
  request("/research/search", discovery, signal, input);
export const importPaper = (identifier: string) =>
  request("/research/import", imported, undefined, { identifier });

const documentPath = (id: string) => "/documents/" + encodeURIComponent(id);
export const deletePaper = (id: string) =>
  request(
    documentPath(id),
    z.object({ status: z.enum(["deleted", "cleanup_pending"]) }),
    undefined,
    undefined,
    "DELETE",
  );
export const pdfUrl = (id: string) => apiUrl(documentPath(id) + "/pdf");
export const visualUrl = (id: string, asset: string) =>
  apiUrl(documentPath(id) + "/visuals/" + encodeURIComponent(asset));
export const getVisuals = (id: string, signal?: AbortSignal) =>
  request(documentPath(id) + "/visuals", manifest, signal);

export function ask(
  mode: ResearchMode,
  input: ResearchInput,
  signal?: AbortSignal,
): Promise<Answer> {
  if (mode === "agent") return request("/agent/ask", agent, signal, input);
  if (mode === "multimodal")
    return request("/rag/multimodal/ask", multimodal, signal, input);
  return request("/rag/ask", rag, signal, {
    ...input,
    retrieval_strategy: "reranked",
  });
}

export const compare = (
  input: ResearchInput & { dimensions: string[] },
  signal?: AbortSignal,
) => request("/research/compare", comparison, signal, input);
