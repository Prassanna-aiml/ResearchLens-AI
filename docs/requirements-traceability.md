# Final local acceptance and requirements traceability

The verification started at `df0d6f9ee4f260978338b959e93d559f10e10398`. Deletion used a separately configured SQLite workspace and upload directory, the existing Qdrant Cloud account, and a synthetic calibration study with an embedded figure. The live Gemini run used newly registered acceptance fixtures and two public papers. Existing owner papers and conversations were preserved. Billing and public hosting settings were untouched.

| Requirement | Evidence |
|---|---|
| Registration, login, logout, session restore and expiry | Real browser registration, reload and sign-out. Backend restart test restores the cookie, verifies login and checks forced session expiration. |
| Workspace isolation, unauthenticated requests and deletion authorization | Browser and backend verified 401 without a session, 404 across users, 403 with the wrong request marker and rejection of a traversal-shaped ID. Deleting one account's copy preserves the other account's copy of the same bytes. |
| PDF upload, invalid PDF, duplicate handling and metadata | Real browser upload and duplicate of an existing paper. Invalid files covered by API and browser fixtures. Catalog metadata, byte ranges, persistence, search, filters and selections exercised. |
| arXiv discovery, import, duplicates and throttling | Live arXiv search, Transformer import, duplicate import returning the same ID, and actual extracted figure. Rate-limit, Retry-After, parsing and retry handling covered by backend and browser fixtures. |
| Dense, BM25, hybrid RRF, cross-encoder and section metadata | Real Cloud probe found the expected document in all retrieval branches. Two dense hits carried section metadata. Live text research exercised reranked evidence. |
| Owner and document scoping | The Cloud probe used exactly the selected ID. Browser access with the other account was rejected. Unfiltered owner retrieval after deletion returned only the unrelated accessible paper. |
| Document deletion | Browser confirmed the title, keyboard cancellation, modal focus, success message, selection removal, automatic refresh, and empty-library state. Re-upload of the same bytes produced a new ID. Mobile dark-theme browser test covered in-flight duplicate protection, a failure and retry, and accepted pending cleanup. |
| Storage and failure recovery | Cloud and filesystem probes measured the counts below. Tests injected failure before SQLite intent, during visual vector deletion, during filesystem deletion, and during SQLite finalization. They verified restart recovery, safe retry and concurrent reader completion before deletion. |
| Research history and citations | SQLite history kept the saved exchange and published unavailable IDs. The browser retained a saved text excerpt and visual caption, blocked navigation to deleted files, and opened the unavailable state for a direct reader URL. The live run reopened all four generated exchanges after reload. |
| PDF reader and visual inspector | Real PDF rendering, byte ranges, citation-to-page links, zoom, page navigation and Figure 1 image loading. Browser fixtures covered preview, figures and tables, and empty and unavailable views. |
| Overview, Library, Discover, Research, Paper reader, Compare, Evaluation and Settings | Playwright opened all eight routes at 320, 390, 768 and 1440 px. Controls covered upload, search, filtering, selections, pagination, account forms, research and comparison forms, panels, and history. Tests checked focus, keyboard controls, light and dark themes, and unexpected browser errors in exercised flows. |
| Evaluation benchmark integrity | The production dashboard continued to read the committed result files. The benchmark tree diff was empty. |
| Local startup and reliability | Launcher and provider preflight passed. The occupied-port test rejected the collision. Shutdown released both isolated ports. The restarted database retained seven completed deletion records, two test papers and one saved exchange. An unreachable Qdrant endpoint returned 503 while the catalog, history and original PDF remained available. |
| Public deployment and remote load | Deferred. Verified delivery is local. |

## Actual Qdrant and storage results

| Exact count for the disposable document | Before | After |
|---|---:|---:|
| Text points | 3 | 0 |
| Visual points | 1 | 0 |
| Dense, BM25, hybrid RRF and reranked text hits, each | 3 | 0 |
| Multimodal text hits | 3 | 0 |
| Multimodal visual hits | 1 | 0 |
| Section-aware dense hits | 2 | 0 |
| PDF, visual directory, manifest and ready catalog record, each | 1 | 0 |
| Extracted image files | 1 | 0 |

The deletion record became complete. The unrelated control PDF was still readable and searchable. These counts establish logical vector deletion. Physical reclamation was outside this test.

## Live Gemini results

The configured `gemini-3.5-flash-lite` ran on the existing free project. The Playwright test checked returned source IDs, paper ownership, PDF navigation and persisted history. The separate real abstention check returned zero retrieved chunks and `insufficient_evidence` without a generation request.

| Workflow | Observed results |
|---|---|
| Grounded text | Answered that the Transformer encoder has six layers, with two citations on PDF page 3. |
| Multimodal | Explained the encoder-to-decoder multi-head attention connection. The cited Figure 1 on PDF page 3 loaded in the inspector. |
| Agentic | Answered Adam with an optimizer-section citation on PDF page 7. The four observed execution events were classification, text execution, evidence assessment and finalization. |
| Two-paper comparison | Returned a partial comparison. Both architecture findings had paper-specific citations. The answer identified the different tasks, datasets and metrics that prevent direct comparison of experimental results. |

## Regression and audits

| Check | Observed result |
|---|---|
| Backend pytest | 3,559 passed, 0 failed, 0 skipped. Eight warnings from PyMuPDF SWIG bindings and local Qdrant payload indexes. |
| Ruff | The release review configured the backend source root and sorted one import block. The full backend check now passes from the repository root and from `backend/`. |
| Python dependencies | `pip check` passed. The 112 backend requirements had zero known advisories. The audit of 121 installed packages found one advisory, CVE-2026-137940 for Pillow 13.0.0. The release review found no affected application call path, and 143 targeted tests passed with Pillow and Matplotlib unavailable to Python imports. [Findings and mitigation](known-limitations.md#pillow-advisory) |
| TypeScript, Oxlint and Prettier | All passed. |
| Vitest | 7 passed across 3 files, 0 failed, 0 skipped. |
| Production build | Passed with the existing Vite chunk-size advisory. |
| Launcher shutdown | Both child processes stopped. Python's resource tracker emitted one semaphore cleanup warning after backend shutdown. |
| Playwright | Seven deterministic browser tests and three separate opt-in browser checks passed. The default run skips the three opt-ins. During verification, test-run artifact directory collisions and two Cloud test locators were corrected and rerun. |
| npm audit | Zero known vulnerabilities across 433 dependency records. |
| Repository review | The diff and Git history contained no matches for the configured provider secrets, common credential patterns, or private and generated paths such as PDFs, databases, `.env`, environments and `node_modules`. No benchmark artifacts changed. |

## Screenshots

- [Delete paper confirmation](images/deletion-confirmation.png)
- [Completed deletion with unrelated paper still in the library](images/deletion-cleanup.png)
- [Library with a live arXiv import](images/closure-library.png)
- [Live Figure 1 evidence](images/closure-multimodal.png)
- [Live two-paper comparison](images/closure-comparison.png)
- [Dark mobile evaluation dashboard](images/closure-mobile-evaluation.png)

Run `./scripts/start-local.sh` from the repository root. The default URL is `http://127.0.0.1:5173`. [Deletion contract and retention policy](document-deletion.md) · [Known limitations](known-limitations.md)
