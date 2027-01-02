# Local interview demonstration

ResearchLens AI runs on your Mac as a private research workspace. The browser uses the local API. Gemini, arXiv, and the configured Qdrant Cloud cluster require internet access.

## Prepare before the interview

1. From the repository root, run `./scripts/start-local.sh --check-providers`. It checks Gemini model metadata and the Qdrant text collection without generating an answer or writing vectors. With a local Qdrant index, run the check before starting the app so it can open the index.
2. Run `./scripts/start-local.sh` and open the printed loopback URL. Sign into your existing demo account. Use one browser origin throughout the demo so its session cookie is available. If ports are occupied, see the [local startup guide](#startup-and-ports).
3. Prepare only public papers. Use *Attention Is All You Need* (`1706.03762`) and *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding* (`1810.04805`). Download the originals beforehand and import both into the demo account. Check that the Transformer paper has a Figure 1 in **Figures and tables**. Keep at least one saved answer and one saved comparison with citations as fallback examples.
4. Confirm Gemini is still on unpaid quota. Use a narrowly scoped question for each workflow and submit it once. The first retrieval can take longer while local models load.

## Demonstration sequence

| Step | What to do | What to show |
|---|---|---|
| 1. Login and library | Open **Library** after sign-in, search for a title or arXiv ID, then open **Document details**. | The catalog belongs to the account. Selections are temporary, while indexed papers and saved research survive reload. |
| 2. Upload and discovery | Upload a public PDF with **Choose PDF**. Search arXiv in **Discover**, open an abstract, and import a result. | A repeated upload returns the existing paper. Discovery and indexing are separate steps. For a short demo, pre-index the two main papers and use another small public PDF for the upload. |
| 3. Grounded text | Select only the Transformer paper and ask in **Grounded text**. “How many layers does the original Transformer encoder use?” | Explain that dense and BM25 retrieval feed reciprocal rank fusion and a cross-encoder. Open the actual cited excerpt before discussing the answer. |
| 4. PDF verification | Click a source and **Open cited PDF page**. Use the page and zoom controls. Switch to **Figures and tables** and back to the PDF. | Verify the claim on the original PDF page. The reader keeps the current page when changing views. |
| 5. Multimodal | Select **Text and visuals**. “In Figure 1 of Attention Is All You Need, what operation connects the encoder to the decoder?” | Open the returned visual citation. Show the stored image, its caption, and its page link. |
| 6. Agent | Select **Agent research**. “Which optimizer is named in the Optimizer section of Attention Is All You Need? Give the optimizer name and cite the passage.” | Expand **Completed agent execution report**. Explain the selected tool, execution events, attempts, and evidence status. |
| 7. Comparison | Select both papers and check **architecture** and **experimental results**. “Compare the Transformer and BERT encoder architectures and explain whether their reported evaluation results are directly comparable.” | Show the per-paper findings, source ownership, and counts of retrieved, contextual and cited chunks. Explain a partial comparison when study tasks or metrics differ. |
| 8. Evaluation | Open **Evaluation** and inspect text Recall@5, citation validity, and the comparison sample. | The recorded two-paper benchmark contains 50 cases. Text Recall@5 was 50% for dense retrieval, 65% for hybrid RRF and 75% for reranking on its 20 text cases. These are development results. |
| 9. Delete a disposable paper | In **Library**, select a disposable upload, open **Delete paper**, confirm the title and delete it. | Show the confirmation, success message, selection removal, and unavailable citation if the fixture has saved research. |
| 10. Architecture | Walk through the [architecture diagram](architecture.md). | Explain why SQLite and filesystem storage fit one local process, why text and visual vectors have separate collections, how the server scopes retrieval to the signed-in user, and why the system abstains when it lacks evidence. |

## Startup and ports

Run the launcher from the repository root or invoke its absolute path from another directory. It reuses `backend/researchai`, builds the current frontend, starts both services on loopback and checks the frontend-to-backend proxy. Press **Ctrl+C** in its terminal to stop both services.

```bash
./scripts/start-local.sh
```

The default browser URL is `http://127.0.0.1:5173` and the backend uses port 8000. To use other free ports:

```bash
RESEARCHLENS_BACKEND_PORT=18000 RESEARCHLENS_FRONTEND_PORT=15173 ./scripts/start-local.sh
```

The launcher keeps the existing environment settings and workspace paths. If it reports missing frontend dependencies, run `npm ci` in `frontend/` using the committed lockfile.

## If a live provider is unavailable

If Gemini reports a quota limit, stop live generation and open a saved answer from **Research history**. Introduce it as an earlier run. Its excerpt, PDF page, visual and tool events can still be inspected locally. The evaluation dashboard reads its committed results from the frontend bundle.

If arXiv is unavailable, use pre-downloaded public PDFs. If Qdrant Cloud is unreachable, use already saved citations or an independently prepared local Qdrant workspace. Switching the Qdrant location alone does not copy cloud vectors. If the app cannot download a model, use the prewarmed cache or switch to the saved walkthrough. Leave billing disabled.

Use a separate demo account and a disposable public or synthetic PDF for the deletion walkthrough. Keep papers used by the saved fallback examples in the library. [Deletion and historical citations](document-deletion.md)
