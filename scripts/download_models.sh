#!/usr/bin/env bash
set -euo pipefail

MODEL_ROOT="${MODELS_DIR:-/workspace/models}"
HF_ROOT="${HF_HOME:-/workspace/.cache/huggingface}"
FLASHHEAD_REPO="${FLASHHEAD_MODEL_REPO:-Soul-AILab/SoulX-FlashHead-1_3B}"
WAV2VEC_REPO="${WAV2VEC_MODEL_REPO:-facebook/wav2vec2-base-960h}"
FLASHHEAD_DIR="${FLASHHEAD_MODEL_DIR:-${MODEL_ROOT}/SoulX-FlashHead-1_3B}"
WAV2VEC_DIR="${WAV2VEC_MODEL_DIR:-${MODEL_ROOT}/wav2vec2-base-960h}"

mkdir -p "${MODEL_ROOT}" "${HF_ROOT}" "${FLASHHEAD_DIR}" "${WAV2VEC_DIR}"

if [[ -n "${HF_TOKEN:-}" ]]; then
  huggingface-cli login --token "${HF_TOKEN}" --add-to-git-credential >/dev/null 2>&1 || true
fi

echo "Downloading ${FLASHHEAD_REPO} -> ${FLASHHEAD_DIR}"
huggingface-cli download "${FLASHHEAD_REPO}" \
  --resume-download \
  --local-dir "${FLASHHEAD_DIR}"

echo "Downloading ${WAV2VEC_REPO} -> ${WAV2VEC_DIR}"
huggingface-cli download "${WAV2VEC_REPO}" \
  --resume-download \
  --local-dir "${WAV2VEC_DIR}"

echo "Model download completed."
