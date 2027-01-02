# Known limitations

- The verified release runs locally on macOS with one backend and a private data volume. Public deployment and public-load testing are deferred. [Deployment](deployment.md)
- Deletion removes indexed evidence and workspace files. Saved research and its citation excerpts remain. Cleanup can wait for Qdrant or filesystem recovery, and exact zero counts measure logical deletion. [Deletion lifecycle](document-deletion.md)
- Generation and discovery rely on Gemini and arXiv availability and rate limits. Review saved results when a provider is unavailable. The bundled evaluation data describes the committed development benchmark.
- Text ingestion needs extractable PDF text. Some figure layouts, scanned papers and unusual fonts can limit indexing or rendering. Vite reports its size advisory for the lazy PDF viewer and bundled worker.
- The Python environment audit reported CVE-2026-137940 for Pillow 13.0.0. The configured package index offered 13.0.0 as its latest release, while the advisory identifies 13.1.0 as the first fixed version. [Pillow advisory](https://github.com/python-pillow/Pillow/security/advisories/GHSA-rr9w-vmjp-9cg9)
