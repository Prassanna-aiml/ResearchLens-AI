# Day 3 progress

- Phase 0 verified on main at `8b33263a1f4cde3a993562eb11e3758dfdd50873`. The pre-existing untracked Vite scaffold built. Node 22.24.0, npm 10.9.9 and Python 3.11.18 match the required runtime families. Local environment files are ignored.
- Exported FastAPI OpenAPI locally. Upload and arXiv import return indexed document metadata. The existing API has no catalog, PDF delivery or deletion. The workspace will keep a browser-local library of confirmed ingestions and add local PDF delivery.
- Day 2 baseline verified with 3,547 backend tests passed and eight warnings. Evaluation contains a 50-question benchmark, 11 result files and 10 figures.
- Phase 1 verified with TypeScript, Oxlint, production build and three API contract tests. Installed dependencies and lockfile were reused.
- Latest prior commit is `8b33263`. Current milestone commit contains this update.
- Outstanding phases 2–6.
- Phase 2 verified with TypeScript, Oxlint, three tests and production build. Added the responsive split workspace, theme preferences, health-backed overview, and original identity. Feature routes will be connected in phases 3–5.
- Phase 1 commit `2ba4de2`. Outstanding phases 3–6.
- Phase 3 verified with TypeScript, Oxlint, five tests and production build. Library handles confirmed uploads, signature checks, duplicate IDs, metadata, filters and context selection. Discovery uses cancellable arXiv search and confirmed imports. Browser workflows are scheduled for phase 6.
- Phase 2 commit `9300301`. Outstanding phases 4–6.
- Phase 4 verified with TypeScript, Oxlint, six frontend tests, production build and 148 targeted backend tests (six warnings). Research supports the three backend modes, safe Markdown/math, evidence selection, stored visual previews, session history and completed agent traces. The reader bundles a local PDF.js worker. The new hash-addressed PDF route supports range requests with private, no-store responses.
- Phase 3 commit `e057ec2`. Outstanding phases 5–6. Use the verified `backend/researchai` interpreter for backend work and run npm from `frontend/`.
- Phase 5 verified with TypeScript, Oxlint, six tests and production build. Comparison exposes the backend's criteria, findings, limitations and source registry. Evaluation projects allowlisted aggregates from all 11 benchmark files at build time and exposes sample sizes and measured limitations.
- Phase 4 commit `677dccf`. Outstanding phase 6. The lazy PDF viewer exceeds Vite's default 500 kB chunk warning threshold.
- Phase 6 verification passed with seven Vitest tests across three files, three Chromium browser tests, dependency tree and lockfile checks, TypeScript, Oxlint, Prettier, and production build. Full backend regression passed 3,549 tests with eight warnings. Ruff passed on the changed backend files.
- Live isolated smoke passed for browser startup, upload, duplicate detection, PDF range requests, PDF.js rendering, semantic retrieval, arXiv search and import, and stored visual delivery. No Gemini calls were made.
- Phase 5 commit `88ce4bb`. Phase 6 documentation and screenshots are the final closure step.
