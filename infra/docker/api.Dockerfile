# The serving image: the API gateway and the recommendation engine, nothing else.
#
#   docker build -f infra/docker/api.Dockerfile -t recommendstore-api .
#
# What is in it: the core dependencies from uv.lock (NumPy, SciPy, ONNX Runtime, FAISS, LightGBM,
# FastAPI), the library, the gateway and the configuration. What is not: PyTorch, the training and
# MLOps dependency groups, tests, notebooks, the storefront, and any data or model. The dataset
# states no licence, so data never enters a public image: the files a host needs are collected by
# `reco serve pack` and mounted at /srv, or baked into a PRIVATE image with the second target:
#
#   reco serve pack --profile live                      # -> artifacts/pack/live
#   docker build -f infra/docker/api.Dockerfile --target with-pack \
#       --build-context pack=artifacts/pack/live -t recommendstore-api:private .
#
# See docs/deploy.md for running it, its settings and its measured size and memory.

# ---- build: resolve and install the locked core dependencies --------------------------------
FROM python:3.12-slim AS build
COPY --from=ghcr.io/astral-sh/uv:0.11.8 /uv /bin/uv
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    UV_NO_CACHE=1
WORKDIR /app
# dependencies first, so a change of the code does not reinstall them
COPY pyproject.toml uv.lock README.md LICENSE ./
RUN uv sync --frozen --no-dev --no-install-project
COPY reco reco
COPY apps/api apps/api
COPY configs configs
RUN uv sync --frozen --no-dev

# ---- runtime: no data --------------------------------------------------------------------------
FROM python:3.12-slim AS runtime
# LightGBM loads the system's OpenMP runtime
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --uid 10001 --create-home --shell /usr/sbin/nologin reco \
    && mkdir -p /srv/data /srv/artifacts \
    && chown -R reco:reco /srv
COPY --from=build --chown=reco:reco /app /app
COPY --chown=reco:reco infra/docker/entrypoint.sh /app/entrypoint.sh
WORKDIR /app
ENV PATH="/app/.venv/bin:${PATH}" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    RECO_ROOT=/app \
    RECO_DATA_DIR=/srv/data \
    RECO_ARTIFACTS_DIR=/srv/artifacts \
    RECO_PROFILE=live \
    PORT=8000 \
    MALLOC_ARENA_MAX=2 \
    OMP_NUM_THREADS=1 \
    POLARS_MAX_THREADS=2
# The last three keep a small host small (measured, docs/deploy.md): glibc otherwise gives every
# thread its own heap arena and keeps what each one freed; OpenMP (LightGBM, FAISS) and Polars
# otherwise start one thread per core of the machine, whatever share of it the container has.
USER reco
# The image proves at build time that it is whole. A build on a full disk once finished without an
# error and left every copied file empty (docs/deploy.md, section 3); this step fails instead.
RUN test -s /app/entrypoint.sh && test -s /app/pyproject.toml \
    && python -c "import recoapi.main, lightgbm, faiss, onnxruntime, scipy.sparse"
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD python -c "import os,urllib.request as u; u.urlopen(f'http://127.0.0.1:{os.environ.get(\"PORT\",\"8000\")}/healthz', timeout=4)"
ENTRYPOINT ["sh", "/app/entrypoint.sh"]

# ---- with-pack: the same image with a serving pack baked in. PRIVATE: never push it to a public
# registry (it holds files derived from the dataset). ----------------------------------------
FROM runtime AS with-pack
COPY --from=pack --chown=reco:reco . /srv/

# the default target is the image without data
FROM runtime
