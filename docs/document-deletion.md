# Document storage and deletion

Each upload or import gets an opaque 64-character document ID from the owner-scoped SQLite catalog. The content digest is used for duplicate detection within one account. The original lives at `UPLOAD_DIR/<id>.pdf` and the visual assets and manifest live under the sibling `visuals/<id>/` directory. Text and visual Qdrant payloads carry the opaque ID. Two accounts can store the same PDF under different IDs.

## API

Call `DELETE /api/v1/documents/{document_id}` with the signed-in session cookie and the header `X-ResearchLens-Request: workspace`. The endpoint accepts a lowercase 64-character hexadecimal document ID and an empty body.

| Status | Body or meaning |
|---|---|
| 200 | `{"status":"deleted"}`. Cleanup is complete. A repeat by the owner returns the same result. |
| 202 | `{"status":"cleanup_pending"}`. The paper is unavailable. The backend will retry storage cleanup. |
| 401 | Sign-in is required. |
| 403 | Workspace request verification failed. |
| 404 | The ID is unknown or belongs to another account. Legacy content-addressed rows are also excluded. |
| 422 | The document ID fails validation. |
| 429 | The local API request budget or concurrency limit was reached. |
| 500 | The request could not be completed. The client can safely repeat it. |

`GET /api/v1/workspace/exchanges` reports an `unavailable_document_ids` array on each saved exchange. The list is derived from its original document scope and the current owner catalog. The local FastAPI `/docs` page includes the deletion endpoint.

## Consistency and recovery

1. A write lock for the account waits for uploads, imports, and active research or document responses. Read locks run through response completion, including PDF range delivery and research answer persistence. The locks use the local database volume and are released when the request ends or the process exits. The supported deployment uses one backend on macOS or Linux.
2. A SQLite transaction records deletion intent after checking ownership. Ready-paper queries exclude the ID as soon as intent commits. Catalog, metadata, PDF, visual, text, agent and comparison requests all use the same visibility rule. Explicit requests for the old ID return 404.
3. Cleanup removes points matching the exact document ID in each configured collection and checks the exact remaining counts. BM25 builds its text and visual corpus from current scoped Qdrant payloads. Exact visual reference lookup uses the scoped manifests. The public arXiv metadata cache is independent of indexed documents. The client removes the paper from its catalog and selections, drops its cached visual manifest, and refreshes the workspace.
4. Cleanup unlinks the ID-specific PDF and upload temporary files, then removes the visual directory. The directory boundary is validated. Symbolic document directories are refused, and links inside the directory are never followed during recursive removal.
5. A final transaction removes the document row and marks the ownership and ID record complete. The completed marker supports idempotency. The same file can then be re-uploaded under a fresh document ID.

If SQLite cannot record intent, cleanup does not start. After intent commits, a Qdrant, filesystem or final SQLite failure leaves the document hidden. Recovery runs on backend startup and at approximately one-minute intervals while it is running. The owner can repeat the same DELETE request. Each retry checks both collections and repeats file cleanup safely. Re-upload of identical bytes returns 409 while cleanup is pending. Workspaces with an unavailable storage provider can continue reading other papers and saved history.

The operation applies to the current catalog and configured stores. Legacy content-addressed files and points without verified ownership, earlier backups, browser downloads and provider-side retention are outside its scope. Cloud vector counts show logical deletion. When Qdrant reclaims physical storage depends on its optimizer and deployment.

## Historical citation retention

Deleting a document removes it from research and removes the original PDF, figures and tables from the workspace. It preserves saved answers, comparisons, tool reports, citation text, captions, and source metadata in SQLite. Historical citation excerpts and captions remain visible as saved material. The source is marked **Original document unavailable**, and the inspector omits PDF links, previews and images for that source. Re-uploading creates a new identity and does not relink earlier answers. Removing a saved answer is a separate operation. The current interface has no history-deletion control.
