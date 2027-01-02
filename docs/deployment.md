# Deployment decision

**Decision** — Use a single backend with a durable private volume and a same-origin reverse proxy. Keep public deployment **BLOCKED** until an approved, non-trial host and account can meet the full resource, data-use and zero-cost requirements. The checked-in Compose setup is a loopback HTTPS self-hosting configuration.

## Free-tier feasibility

| Provider | Documented free capacity and restrictions | Decision |
|---|---|---|
| Render web and PostgreSQL | 512 MB and 0.1 CPU for the web service. 750 instance-hours per workspace per month. The service spins down after 15 idle minutes and can take about one minute to wake. Free web disk is ephemeral. Free PostgreSQL expires after 30 days. [Free service limits](https://render.com/docs/free) · [Compute specifications](https://render.com/articles/from-side-project-to-production-scaling-your-first-app) | The process exceeded 512 MB with both models loaded and a trivial request. Free disk and database lifetimes also fail the persistence requirements. |
| Hugging Face Spaces | CPU Basic offers 2 vCPU, 16 GB and 50 GB of ephemeral disk. Creating a compute-backed Gradio or Docker Space requires a paid plan under the current policy. Outbound traffic is constrained to supported ports. [Spaces hardware and network](https://huggingface.co/docs/hub/spaces-overview) | Hardware is promising. The plan requirement rules out creating a new Space within budget. |
| Vercel Hobby | Suitable for the static Vite bundle with an SPA fallback. Hobby Python Functions have a 500 MB uncompressed bundle cap, 2 GB RAM, 1 vCPU and a 300-second maximum invocation. Function request bodies cap at 4.5 MB. The larger upload beta requires paid compute and still caps at 20 MiB. External rewrites have a 120-second timeout. [Functions limits](https://vercel.com/docs/functions/limitations) · [Platform limits](https://vercel.com/docs/limits) · [Hobby quotas](https://vercel.com/docs/plans/hobby) | Preferred frontend if a compatible backend is later approved. The current FastAPI upload accepts 25 MiB PDFs and needs durable storage. The 4.5 MB Function cap does not establish the external-rewrite body limit, which remains unverified for this app. |
| Cloudflare Pages | Free static hosting offers 500 builds a month, a 20-minute build limit and 25 MiB per static asset. [Pages limits](https://developers.cloudflare.com/pages/platform/limits/) | Static frontend alternative. It leaves the Python backend and private persistence unresolved. |
| Koyeb Free | 512 MB RAM, 0.1 vCPU, 2 GB ephemeral disk, no attached volumes and scale-to-zero after one idle hour. [Instance limits](https://www.koyeb.com/docs/reference/instances) · [Volume restrictions](https://www.koyeb.com/docs/reference/volumes) · [Scale-to-zero](https://www.koyeb.com/docs/run-and-scale/scale-to-zero) | The observed model footprint exceeds the instance budget, and the workspace needs durable storage. |
| Supabase Free | Two free projects, 500 MB database per project, 1 GB object storage and 50 MB maximum upload. PostgreSQL, private bucket policies and Auth could serve a later shared-data design. [Plan limits](https://supabase.com/pricing) · [Storage upload limits](https://supabase.com/docs/guides/storage/uploads/file-limits) | Viable data services to evaluate if a suitable backend host is approved. They do not run this Python ML workload. |
| Oracle Cloud Always Free | Current Always Free documentation states 1,500 Ampere A1 OCPU-hours and 9,000 GB-hours monthly, corresponding to approximately 2 OCPUs and 12 GB of RAM continuously. Home-region capacity and idle reclamation affect availability. The signup documentation describes a card and a promotional trial. [Always Free resource limits](https://docs.oracle.com/en-us/iaas/Content/FreeTier/freetier_topic-Always_Free_Resources.htm) · [Signup and trial](https://docs.oracle.com/en/learn/cloud_free_tier/index.html) | Technically plausible on an existing eligible tenancy. No approved eligible tenancy or no-trial account path was established. Capacity, network, Linux arm64 wheels, and runtime acceptance remain unverified. |
| Existing Qdrant Cloud | Free cluster specifications list 0.5 vCPU, 1 GB RAM and 4 GB disk. Current documentation says a credit card is required to create a new cluster. The existing endpoint authenticated and served a ranked result. The provider documents suspension after a week of free cluster inactivity and deletion after four weeks. [Cloud tier limits](https://qdrant.tech/cloud/) | Reuse a confirmed free existing cluster if desired. The durable local Qdrant option requires no external account and preserves every retrieval strategy. |
| Gemini API | Gemini 3.5 Flash-Lite lists free-tier text and image generation where unpaid quota is available. Per-project limits depend on tier. Google may use unpaid requests and outputs for model or product improvement and human review. [Model pricing](https://aistudio.google.com/docs/pricing#gemini-3.5-flash-lite) · [Unpaid service terms](https://aistudio.google.com/docs/terms#data-use-unpaid) | The owner confirmed unpaid quota with billing disabled. The configured model passed live text and image generation. Check remaining project quota before a public demo. Keep sensitive, confidential and personal content out of unpaid Gemini requests. |

For rejected hosts, plan-specific request timeouts, image limits and traffic quotas were not validated through provisioning. The hard constraints above fail independently. No account was created and no billing configuration was changed.

## Vercel decision and verification gate

The selected release runs on the Mac. Vite serves the production frontend on loopback and proxies `/api/v1` to one local FastAPI worker. SQLite and the local filesystem hold accounts, PDFs, images and saved research. The configured Qdrant Cloud cluster and Gemini project remain unchanged. No frontend-only deployment or public endpoint was created.

A possible later design is Vercel Hobby for the React bundle with same-origin API rewrites to an approved HTTPS Python host. A single host with a durable block volume could keep the current storage model. Supabase PostgreSQL and private object storage could support a multi-instance design, but would need storage adapters, migration and access verification. Oracle A1 is large enough on paper for a single-worker pilot on an eligible existing tenancy. Account eligibility, home-region capacity, idle reclamation, cold startup and ARM packaging are unresolved, so it is not an approved release path.

Before publication, verify rewrite forwarding for 25 MiB uploads, PDF ranges, HTTP-only Secure session cookies and the required mutation headers. Keep authenticated data out of shared caches. Measure cold indexing and model initialization against the rewrite timeout, verify private backup and restore, and recheck Qdrant and Gemini quotas. Use test fixtures and provider-managed secrets for that acceptance.

## Resource measurements

| Measurement | Observed or planned |
|---|---|
| Offline CPU embedding startup and one input | 2.02 s to initialize and 0.07 s for the input on Apple Silicon with two OpenMP threads |
| Offline CPU cross-encoder startup and two pairs | 0.03 s to initialize and 0.07 s to score after the embedding probe |
| Combined process peak RSS | 640 MiB for the small offline model probe |
| Cached model weight size | 86.7 MiB per safetensors file, approximately 173 MiB combined; cache and other artifacts need additional space |
| Installed local Python packages | 1.5 GiB on macOS, including about 596 MiB for PyTorch. Linux image size is unmeasured. |
| Frontend output | Approximately 4 MiB on disk, including fonts and the PDF.js worker |
| Initial self-host sizing | Plan for 4 GiB RAM and 2 CPU cores, with headroom for document parsing, native rendering and concurrent requests. This is an estimate. |
| Large documents and concurrency | Application bounds PDF bytes, page count, number of chunks, visuals and simultaneous mutations. Peak PDF and concurrent inference memory require measurement on the selected host. |
| Cold start | The measured cached model probe excludes first downloads and container pulls. The first request after a cold deployment can include both model downloads. |

The production image retains PyTorch, the current MiniLM embedding and reranking models, multimodal extraction, and the LangGraph agent. It uses CPU inference with a writable Hugging Face cache. It does not change inference quality through quantization or model substitution.

## Private self-hosting

The backend stores account records, catalog metadata, ingestion status, and answer history in versioned SQLite. The dedicated volume also holds PDF originals, extracted images and their manifests. SQLite and the embedded Qdrant option assume one backend process. For supported multi-instance operation, move metadata to shared PostgreSQL and blobs to a private object store, with separate migration and load acceptance.

1. Keep the existing ignored `backend/.env`. Confirm the Gemini project uses unpaid quota. Set the existing Qdrant Cloud variables or add `QDRANT_PATH=/var/lib/researchlens/qdrant` for embedded Qdrant. Install no system packages unless you choose to run the container setup on a host with Docker Compose.
2. On an existing Docker host, run the following from the repository root.

   ```bash
   docker compose build
   docker compose up -d
   docker compose exec backend python -m app.workspace.create_account researcher
   ```

3. Open `https://localhost:8443` on the host after explicitly trusting your local Caddy CA through your normal trust procedure. The certificate can be inspected with `docker compose exec web cat /data/caddy/pki/authorities/local/root.crt`. For private remote access use your existing authenticated network and HTTPS proxy. The provided Compose file binds its published port to loopback and leaves the FastAPI port unpublished.
4. Check `/api/v1/health` for liveness and `/api/v1/ready` for settings and migration readiness. Run provider and private workflow acceptance separately. The API accepts same-origin cookie requests only and requires the `X-ResearchLens-Request: workspace` header on mutations.
5. Back up the named workspace volume with the backend stopped so SQLite, PDF and visual files, and embedded Qdrant share a consistent snapshot. For Cloud vectors, keep the corresponding cluster and collection. Keep backups private. Re-uploading existing original PDFs under a signed-in account creates owner-scoped records without modifying legacy files or vector points.

The self-hosting configuration closes public registration, supplies an interactive operator command for onboarding, and serves the browser and API from the same origin. Operator-managed account recovery, distributed throttling and background ingestion are outside this single-instance configuration. Do not publish the loopback configuration or substitute a public tunnel.
