export async function validatePdf(file: File) {
  if (!/\.pdf$/i.test(file.name)) throw new Error("Choose a PDF file.");
  if (file.size === 0) throw new Error("The PDF file is empty.");
  if ((await file.slice(0, 5).text()) !== "%PDF-")
    throw new Error("The file does not have a valid PDF header.");
}
