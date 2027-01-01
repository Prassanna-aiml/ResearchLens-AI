import { expect, it } from "vitest";
import { validatePdf } from "../features/library/validate";
import { useWorkspace } from "../stores/workspace";
import type { ResearchDocument } from "../lib/api/contracts";

it("checks the PDF signature and rejects empty and non-PDF uploads", async () => {
  await expect(
    validatePdf(new File(["%PDF-1.7"], "paper.PDF")),
  ).resolves.toBeUndefined();
  await expect(validatePdf(new File([], "paper.pdf"))).rejects.toThrow(/empty/);
  await expect(validatePdf(new File(["text!"], "paper.pdf"))).rejects.toThrow(
    /header/,
  );
  await expect(validatePdf(new File(["%PDF-"], "paper.txt"))).rejects.toThrow(
    /Choose a PDF/,
  );
});

it("merges duplicate document IDs and preserves arXiv metadata", () => {
  useWorkspace.setState({ library: [] });
  const paper = {
    document_id: "paper",
    filename: "paper.pdf",
  } as ResearchDocument;
  useWorkspace.getState().addPaper({ ...paper, arxivId: "2501.12345" });
  useWorkspace.getState().addPaper({ ...paper, duplicate: true });
  expect(useWorkspace.getState().library).toEqual([
    { ...paper, arxivId: "2501.12345", duplicate: true },
  ]);
});
