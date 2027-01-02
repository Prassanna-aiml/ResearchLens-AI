# Known limitations

- The verified release runs locally on macOS with one backend and a private data volume. Public deployment and public-load testing are deferred. [Deployment](deployment.md)
- Deletion removes indexed evidence and workspace files. Saved research and its citation excerpts remain. Cleanup can wait for Qdrant or filesystem recovery, and exact zero counts measure logical deletion. [Deletion lifecycle](document-deletion.md)
- Generation and discovery rely on Gemini and arXiv availability and rate limits. Review saved results when a provider is unavailable. The bundled evaluation data describes the committed development benchmark.
- Text ingestion needs extractable PDF text. Some figure layouts, scanned papers and unusual fonts can limit indexing or rendering. Vite reports its size advisory for the lazy PDF viewer and bundled worker.

## Pillow advisory

The installed Python environment contains Pillow 13.0.0 through the optional Matplotlib evaluation dependency. CVE-2026-137940 affects integer division and modulo in Pillow's `ImageMath` for certain signed 32-bit image inputs. The application parses PDFs, renders RGB scientific visuals and validates the resulting PNGs with PyMuPDF. The review found no application call path to the affected operations. The 143 targeted backend tests passed with Pillow and Matplotlib blocked from imports. [Reviewed advisory](https://github.com/advisories/GHSA-rr9w-vmjp-9cg9)

The upstream advisory names 13.1.0 as the fixed version. The project release notes still list it as unreleased, and the configured package index topped out at 13.0.0. A runtime-only install from `backend/requirements.txt` omits the optional reporting dependencies. The existing local environment keeps its reporting tools and still reports the advisory at package level. Recheck the advisory and test the stable patched release when it becomes available. [Pillow maintainer advisory](https://github.com/python-pillow/Pillow/security/advisories/GHSA-rr9w-vmjp-9cg9) · [Pillow release notes](https://pillow.readthedocs.io/en/latest/releasenotes/13.1.0.html)
