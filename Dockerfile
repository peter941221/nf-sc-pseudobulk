FROM python:3.12-slim-bookworm@sha256:44cf1793efa7c7a476bb0f2cff81443f4a072c90c1cb127e2924933daa3e8c64

WORKDIR /opt/nf-sc-pseudobulk
ENV UV_PYTHON_DOWNLOADS=never \
    PATH="/opt/nf-sc-pseudobulk/.venv/bin:$PATH"

RUN apt-get update \
    && apt-get install --yes --no-install-recommends procps \
    && rm -rf /var/lib/apt/lists/*
RUN python -m pip install --no-cache-dir uv==0.11.7
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-install-project --no-cache
COPY scripts/ scripts/
ENV PYTHONPATH=/opt/nf-sc-pseudobulk
WORKDIR /data
CMD ["python", "-m", "scripts.pseudobulk", "--help"]
