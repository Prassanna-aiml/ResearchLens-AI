FROM python:3.11-slim AS base
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates libgomp1 \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app

FROM base AS dependencies
ARG TARGETARCH
COPY backend/requirements.txt ./requirements.txt
# Keep the pinned dependency versions and install the Linux CPU Torch build.
# Linux arm64 wheels from PyPI are CPU-only. On x86-64 use the CPU wheel channel.
RUN case "$TARGETARCH" in \
        amd64) pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu \
            "$(grep '^torch==' requirements.txt)+cpu" ;; \
        arm64) pip install --no-cache-dir "$(grep '^torch==' requirements.txt)" ;; \
        *) exit 1 ;; \
    esac \
    && sed -E '/^(coverage|pytest|pytest-cov|ruff|torch)==/d' requirements.txt > runtime.txt \
    && pip install --no-cache-dir -r runtime.txt \
    && pip check

FROM base
COPY --from=dependencies /usr/local /usr/local
COPY backend/app ./app
RUN useradd --uid 10001 --create-home researchlens \
    && install -d -m 0700 -o researchlens -g researchlens \
       /var/lib/researchlens /var/lib/researchlens/huggingface
USER researchlens
ENV APP_ENV=production DEBUG=false PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 \
    HF_HOME=/var/lib/researchlens/huggingface TOKENIZERS_PARALLELISM=false \
    EMBEDDING_DEVICE=cpu RERANKER_DEVICE=cpu OMP_NUM_THREADS=2 \
    WORKSPACE_DB=/var/lib/researchlens/workspace.sqlite3 \
    UPLOAD_DIR=/var/lib/researchlens/uploads
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s \
    CMD ["python", "-c", "from urllib.request import urlopen; urlopen('http://127.0.0.1:8000/api/v1/ready', timeout=3).close()"]
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1", "--limit-concurrency", "32", "--timeout-graceful-shutdown", "120", "--no-access-log"]
