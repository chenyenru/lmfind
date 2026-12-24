# Multi-stage Dockerfile for Hugging Face Spaces (Free cpu-basic · Docker SDK · Port 7860)

# Stage 1: Build the React/Vite frontend
FROM node:22-slim AS web-builder
WORKDIR /build/web
COPY web/package.json web/package-lock.json ./
RUN npm ci
COPY web/ ./
RUN npm run build

# Stage 2: Python FastAPI + built UI runtime (non-root user required by HF Spaces)
FROM python:3.12-slim

RUN useradd -m -u 1000 user
WORKDIR /app

# Install Python package & dependencies
COPY pyproject.toml README.md ./
COPY lmfind/ ./lmfind/
COPY --from=web-builder /build/web/dist ./web/dist

RUN pip install --no-cache-dir . && chown -R user:user /app

USER user

ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    LMFIND_HOSTED=1 \
    LMFIND_VERIFY_HF_REMOTE=1 \
    LMFIND_REQUIRE_HF_AUTH=1 \
    LMFIND_SEED_DEMO=0 \
    LMFIND_DB_PATH=/tmp/lmfind.db \
    LMFIND_HF_DATASET_FILE=presets.jsonl

EXPOSE 7860

CMD ["uvicorn", "lmfind.api:app", "--host", "0.0.0.0", "--port", "7860"]
