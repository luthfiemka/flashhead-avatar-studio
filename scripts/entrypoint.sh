#!/usr/bin/env bash
set -euo pipefail

load_env_file() {
  local env_file="$1"
  if [[ -f "${env_file}" ]]; then
    set -a
    # shellcheck disable=SC1090
    source "${env_file}"
    set +a
  fi
}

load_env_file "/workspace/.env.runtime"

export SOULX_HOME="${SOULX_HOME:-/opt/SoulX-FlashHead}"
export MODELS_DIR="${MODELS_DIR:-/workspace/models}"
export OUTPUT_DIR="${OUTPUT_DIR:-/workspace/outputs}"
export HF_HOME="${HF_HOME:-/workspace/.cache/huggingface}"
export HUGGINGFACE_HUB_CACHE="${HUGGINGFACE_HUB_CACHE:-${HF_HOME}/hub}"

mkdir -p "${MODELS_DIR}" "${OUTPUT_DIR}" "${HF_HOME}" "${HUGGINGFACE_HUB_CACHE}"

python /opt/bootstrap/scripts/patch_soulx.py

case "${1:-gradio}" in
  prepare)
    exit 0
    ;;
  download-models)
    /opt/bootstrap/scripts/download_models.sh
    ;;
  gradio)
    if [[ "${AUTO_DOWNLOAD_MODELS:-0}" == "1" ]]; then
      /opt/bootstrap/scripts/download_models.sh
    fi
    cd "${SOULX_HOME}"
    exec python gradio_app.py
    ;;
  api)
    if [[ "${AUTO_DOWNLOAD_MODELS:-0}" == "1" ]]; then
      /opt/bootstrap/scripts/download_models.sh
    fi
    cd "${SOULX_HOME}"
    exec python /opt/bootstrap/scripts/rest_api.py
    ;;
  generate)
    shift
    cd "${SOULX_HOME}"
    exec python generate_video.py "$@"
    ;;
  shell)
    shift || true
    exec bash "$@"
    ;;
  *)
    exec "$@"
    ;;
esac
