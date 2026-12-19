FROM node:22-bookworm-slim AS web_builder
WORKDIR /build
COPY client/ ./client/
RUN mkdir -p ./site/assets \
    && npm ci --prefix client \
    && npm run build --prefix client

FROM python:3.12-slim-bookworm AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONUTF8=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1 \
    TOKENIZERS_PARALLELISM=false \
    SELA_CSV=/data/data_anotasi_gabungan.csv \
    SELA_RESULTS=/app/results \
    SELA_MODELS_CACHE=/app/hf_models \
    HF_HOME=/app/hf_cache

WORKDIR /app
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && mkdir -p /data /app/results /app/hf_models /app/hf_cache

COPY v2/requirements.txt ./
RUN python -m pip install --only-binary=:all: -r requirements.txt

COPY v2/code/ ./code/
COPY v2/results/ ./results/
COPY v2/dashboard/ ./dashboard/
COPY --from=web_builder /build/site/assets/chart.js ./dashboard/site/assets/chart.js
COPY --from=web_builder /build/site/assets/scene.js ./dashboard/site/assets/scene.js
RUN python dashboard/prepare_assets.py
EXPOSE 8897

FROM base AS gpu
RUN python -m pip install --index-url https://download.pytorch.org/whl/cu128 torch==2.11.0+cu128 \
    && python -m pip install transformers safetensors

FROM base AS cpu
RUN python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.11.0+cpu \
    && python -m pip install transformers safetensors

CMD ["python", "dashboard/server_v2.py", "--host", "0.0.0.0", "--port", "8897"]
