#!/usr/bin/env bash
# One-shot Codespaces bootstrap: installs deps, prepares env, ingests the demo corpus.
set -euo pipefail

cd "$(dirname "$0")/.."

echo "==> Python: $(python --version 2>&1)"

if [ ! -f .env ]; then
  cp .env.example .env
  echo "==> Created .env from .env.example"
fi

echo "==> Installing Python dependencies (this takes a few minutes the first time)"
python -m pip install --upgrade pip
python -m pip install -r requirements-dev.txt

echo "==> Byte-compiling sources (fast syntax check)"
PYTHONPATH=src python -m compileall -q src app scripts tests

echo "==> Ingesting bundled demo corpus"
PYTHONPATH=src python scripts/ingest.py || echo "!! Ingestion skipped (model cache cold / no network). Run 'make ingest' later."

cat <<'EOF'

================================================================
 Setup complete.

   make serve         # Streamlit on http://localhost:8501
   make eval-offline  # deterministic eval, no LLM needed
   make eval          # Ragas eval (needs Ollama or an API key)
   make test          # unit tests

 Optional local LLM (RTX 2060 6 GB friendly):
   curl -fsSL https://ollama.com/install.sh | sh
   ollama pull qwen2.5:3b-instruct
================================================================
EOF
