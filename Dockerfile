FROM python:3.12-slim-bookworm AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONUTF8=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1 \
    OMP_NUM_THREADS=4 \
    MKL_NUM_THREADS=2 \
    OPENBLAS_NUM_THREADS=2 \
    TOKENIZERS_PARALLELISM=false \
    SELA_MODELS=/app/private/models \
    HF_HOME=/app/private/hf \
    HF_HUB_DISABLE_IMPLICIT_TOKEN=1 \
    HF_HUB_DISABLE_TELEMETRY=1 \
    HF_TOKEN_PATH=/dev/null

WORKDIR /app
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && mkdir -p /app/private /data \
    && chown 1000:1000 /app/private

COPY requirements.txt ./
RUN grep -E '^(numpy|pandas|scipy|scikit-learn|joblib|psutil|iterative-stratification)==' requirements.txt > /tmp/light.txt \
    && python -m pip install --only-binary=:all: -r /tmp/light.txt \
    && python -m pip check

ENV HOME=/tmp
EXPOSE 8893
ENTRYPOINT ["python", "sela.py"]
CMD ["list"]

FROM base AS full
RUN python -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch==2.11.0+cpu' \
    && python -m pip install --only-binary=:all: -r requirements.txt \
    && python -m pip check \
    && python -c "import torch; assert torch.version.cuda is None"
# A bind-mounted Linux user ID need not have an entry in /etc/passwd.
ENV USER=sela LOGNAME=sela TORCHINDUCTOR_CACHE_DIR=/tmp/torchinductor
COPY sela.py dataset.py models.py worker.py net.py local.html ./
USER 1000:1000
RUN python -c "import torch._dynamo, dataset, models, worker, net; from transformers import BertModel, XLMRobertaModel"

# Bare docker build stays on the lightweight image.
FROM base AS light
COPY sela.py dataset.py models.py worker.py net.py local.html ./
USER 1000:1000
RUN python -c "import dataset, models, worker, iterstrat"
