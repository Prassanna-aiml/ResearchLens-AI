# Day 3 live acceptance

Playwright drove the existing Vite and FastAPI services on loopback with real API responses. Chrome used a separate browser context. The existing Python 3.11.18 interpreter in `backend/researchai`, Gemini credentials, and Qdrant Cloud configuration were reused. The running services were left in place.

| Workflow | Observed result |
|---|---|
| Navigation and appearance | All eight workspace routes opened on desktop. Light and dark themes persisted across reload. After the layout fix, all eight routes also fit at 390 px and 768 px. |
| Upload and library | The browser rejected an invalid PDF signature. A fresh synthetic PDF indexed one chunk. Repeating the upload returned a duplicate and kept a single library entry. Title filtering and metadata details worked. |
| Cloud retrieval | The semantic endpoint returned three Qdrant Cloud results for the selected Transformer paper, all on page 3. |
| Grounded text and PDF | Gemini 3.5 Flash-Lite answered that the original Transformer encoder has six layers. The citation displayed its actual excerpt and opened page 3. PDF rendering, text layer, page navigation, and zoom worked. |
| arXiv | A query for Tensor Product Attention returned ten results. Importing `2501.06425v7` recognized the existing PDF, indexed 252 chunks, and reported 26 visual assets. |
| Multimodal | Gemini answered a Figure 1 question and cited the actual figure on page 3. The image loaded in the evidence inspector. The paper reader displayed nine stored visuals for the Transformer paper. |
| Agent | The answer identified Adam. The backend selected `text_rag` and returned a completed four-event trace, sufficient evidence, and one attempt. |
| Comparison | The backend compared two papers and returned a `partial` result, two supported per-paper findings, and six sources. An evidence control opened the returned excerpt. |
| Evaluation | Verified 88 table cells, 24 score rows, and three aggregate readouts against the committed benchmark artifacts. |
| Browser console | Zero uncaught browser exceptions, error messages, or warnings. Five in-flight requests were canceled during navigation. |

Four generation workflows were submitted once each. The acceptance fixture remains in the configured workspace. Screenshots captured each major page and additional evidence, theme, and mobile views.

## Fixed during acceptance

At 390 px the inline reproducibility command on Evaluation caused 9 px of horizontal canvas overflow. Inline code now wraps within the content panel. Benchmark tables retain their own horizontal scrolling. The fix passed the live responsive sweep and a new Playwright regression using the production build.

## Regression results

- TypeScript, Oxlint, Prettier, and production build passed. Vite retained the previously documented lazy PDF chunk-size warning.
- Vitest passed seven tests. The focused, non-mocked Playwright regression passed.
- The relevant backend suite passed 228 tests with six warnings from PyMuPDF bindings and local Qdrant.

The tested local workflows passed acceptance. The live comparison’s partial result is a measured limitation. Public deployment remains a separate stage.
