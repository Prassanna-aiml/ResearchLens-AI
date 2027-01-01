export const first = "a".repeat(64);
export const second = "b".repeat(64);
export const arxiv = "2501.12345";
export const document = (id: string, title: string, duplicate = false) => ({
  document_id: id,
  filename: title + ".pdf",
  page_count: 2,
  total_words: 100,
  metadata: { title, author: "Test author", subject: "", keywords: "" },
  duplicate,
  total_indexed: 3,
  indexing_status: "indexed",
  message: "Document processed successfully.",
  visual_ingestion: { status: "indexed" },
});
export const evidence = {
  source_id: 1,
  document_id: first,
  filename: "Fixture Alpha.pdf",
  page_number: 2,
  text: "The experiment measured recall on a fixed held-out split.",
  citation: "[1]",
  section: {
    title: "Evaluation protocol",
    path: ["Methods", "Evaluation protocol"],
  },
};
export const asset = {
  asset_id: "c".repeat(64),
  document_id: first,
  filename: evidence.filename,
  page_number: 2,
  visual_type: "table",
  label: "Table 1",
  caption: "Fixture table from the evaluation section.",
};
export const answer = {
  question: "What does the evaluation measure?",
  answer: "The evaluation measures **recall** [1].",
  model: "fixture",
  status: "answered",
  total_time_ms: 250,
  sources: [evidence],
};
export const image = Buffer.from(
  "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+jR6kAAAAASUVORK5CYII=",
  "base64",
);

export function makePdf() {
  const stream = (value: string) => {
    const content = `BT /F1 18 Tf 40 250 Td (${value}) Tj ET\n`;
    return `<< /Length ${content.length} >>\nstream\n${content}endstream`;
  };
  const objects = [
    "<< /Type /Catalog /Pages 2 0 R >>",
    "<< /Type /Pages /Kids [3 0 R 4 0 R] /Count 2 >>",
    "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 400 300] /Contents 5 0 R /Resources << /Font << /F1 7 0 R >> >> >>",
    "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 400 300] /Contents 6 0 R /Resources << /Font << /F1 7 0 R >> >> >>",
    stream("Fixture first page"),
    stream("Fixture cited page"),
    "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
  ];
  let pdf = "%PDF-1.4\n";
  const entries = ["0000000000 65535 f \n"];
  for (const [index, object] of objects.entries()) {
    entries.push(`${String(pdf.length).padStart(10, "0")} 00000 n \n`);
    pdf += `${index + 1} 0 obj\n${object}\nendobj\n`;
  }
  const xref = pdf.length;
  return Buffer.from(
    pdf +
      `xref\n0 ${entries.length}\n${entries.join("")}trailer\n<< /Size ${entries.length} /Root 1 0 R >>\nstartxref\n${xref}\n%%EOF\n`,
  );
}
