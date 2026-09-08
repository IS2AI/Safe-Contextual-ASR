#!/usr/bin/env bash
# Download the backbones from their model cards and the released heads, adapters, catalog and
# graph from the Hugging Face hub. Everything lands under models/ and checkpoints/.
# Set HF_ARTIFACTS to the release repository (default below) and HF_TOKEN if a model card is gated.
set -euo pipefail
cd "$(dirname "$0")/.."
HF_ARTIFACTS="${HF_ARTIFACTS:-<hf-account>/contextual-asr}"   # TODO: filled in at release time
mkdir -p models checkpoints

echo "== released weights, catalog, graph -> checkpoints/"
huggingface-cli download "$HF_ARTIFACTS" --local-dir checkpoints --local-dir-use-symlinks False

echo "== Qwen-Audio (retrieval tower and the smallest decoder) -> models/Qwen-Audio"
huggingface-cli download Qwen/Qwen-Audio --local-dir models/Qwen-Audio --local-dir-use-symlinks False

if [ "${WITH_VOXTRAL:-1}" = 1 ]; then
  echo "== Voxtral-Small-24B-2507 -> models/Voxtral-Small-24B-2507"
  huggingface-cli download mistralai/Voxtral-Small-24B-2507 --local-dir models/Voxtral-Small-24B-2507 --local-dir-use-symlinks False
fi
if [ "${WITH_KIMI:-0}" = 1 ]; then
  echo "== Kimi-Audio-7B-Instruct and its inference code"
  huggingface-cli download moonshotai/Kimi-Audio-7B-Instruct --local-dir models/Kimi-Audio-7B-Instruct --local-dir-use-symlinks False
  [ -d models/Kimi-Audio ] || git clone https://github.com/MoonshotAI/Kimi-Audio models/Kimi-Audio
fi
echo "done. Kokoro TTS weights (hexgrad/Kokoro-82M) download automatically on first use of 'casr render'."
