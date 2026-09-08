#!/usr/bin/env bash
# Download the backbones from their model cards and the released heads, adapters, catalog and
# graph from the Hugging Face hub. Everything lands under models/ and checkpoints/.
# HF_ARTIFACTS selects the release repository (default below); export HF_TOKEN if a repository
# is private or a model card is gated (Voxtral and Kimi-Audio are gated on the hub).
set -euo pipefail
cd "$(dirname "$0")/.."
HF_ARTIFACTS="${HF_ARTIFACTS:-issai/Safe-Contextual-ASR}"
PY="${PYTHON:-python}"   # the interpreter of the environment where casr is installed
mkdir -p models checkpoints
dl() { $PY -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='$1', local_dir='$2')"; }

echo "== released weights, catalog, graph -> checkpoints/"
dl "$HF_ARTIFACTS" checkpoints
(cd checkpoints && sha256sum --quiet -c MANIFEST.sha256) && echo "   checksums ok"

echo "== Qwen-Audio (retrieval tower and the smallest decoder) -> models/Qwen-Audio"
dl Qwen/Qwen-Audio models/Qwen-Audio

if [ "${WITH_VOXTRAL:-1}" = 1 ]; then
  echo "== Voxtral-Small-24B-2507 -> models/Voxtral-Small-24B-2507"
  dl mistralai/Voxtral-Small-24B-2507 models/Voxtral-Small-24B-2507
fi
if [ "${WITH_KIMI:-0}" = 1 ]; then
  echo "== Kimi-Audio-7B-Instruct and its inference code"
  dl moonshotai/Kimi-Audio-7B-Instruct models/Kimi-Audio-7B-Instruct
  [ -d models/Kimi-Audio ] || git clone https://github.com/MoonshotAI/Kimi-Audio models/Kimi-Audio
fi
echo "done. Kokoro TTS weights (hexgrad/Kokoro-82M) download automatically on first use of 'casr render'."
