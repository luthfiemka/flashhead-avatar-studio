# FlashHead Avatar Studio

High-quality talking-avatar generation toolkit built on SoulX-FlashHead, optimized for NVIDIA A100 with Docker.

## What You Get
- Gradio web app with login screen
- Gradio API disabled on the UI service
- Optional REST API with Bearer key auth (`restapikey.yaml`)
- Single-GPU and multi-GPU inference modes
- Persistent model cache and output folders
- 1080x1080 talking-head output at 30 FPS by default

## Project Structure
- `app` service: Gradio UI (`container:7860 -> host:${GRADIO_PUBLISHED_PORT}`)
- `api` service: FastAPI REST endpoints (`container:8080 -> host:${REST_API_PUBLISHED_PORT}`)
- `prefetch` service: one-shot model downloader
- `./data/models`: model files
- `./data/hf-cache`: Hugging Face cache
- `./data/outputs`: generated videos (including mounted Gradio outputs)
- `./inputs`: your source image/audio files

## Prerequisites
- NVIDIA GPU + NVIDIA Container Toolkit installed
- Docker Engine + Docker Compose plugin
- Hugging Face token with access to required model repos

## Quick Start (UI)
1. Configure `.env`:
```bash
cp .env.example .env
```
2. Set at least these values in `.env`:
- `HF_TOKEN=...`
- `GRADIO_LOGIN_USER=...`
- `GRADIO_LOGIN_PASSWORD=...`
3. Build image:
```bash
docker compose build
```
4. Prefetch models (recommended):
```bash
docker compose --profile download run --rm prefetch
```
5. Start UI:
```bash
docker compose up -d app
```
6. Open:
- `http://localhost:47861` or `http://<server-ip>:47861`
- If you changed `GRADIO_PUBLISHED_PORT`, use that port

## Tutorial: Generate Video via Gradio
1. Login with `GRADIO_LOGIN_USER` and `GRADIO_LOGIN_PASSWORD`.
2. Upload one condition image and one audio file.
3. Keep defaults for best quality:
- Model type: `pro`
- Output mode: `crop_1080`
- FPS: `30` (from env)
4. Click `Generate Video`.
5. Result is saved to `./data/outputs` on host.

## Tutorial: Multi-GPU Mode
1. In Gradio, set model type to `pro`.
2. Select `Multi-GPU`.
3. Set GPU IDs (example: `0,1`).
4. Optional: uncheck face crop if you want no face-crop preprocessing.
5. Start generation.

Notes:
- Multi-GPU outputs are also persisted under `./data/outputs` (mounted from container output directories).
- If startup is slow on first run, it is usually model load/warmup.

## Tutorial: REST API (Bearer Auth)
`restapikey.yaml` stores API keys for multi-user access.

Example:
```yaml
keys:
  admin: "replace-with-strong-admin-key"
  user_a: "replace-with-strong-user-a-key"
  user_b: "replace-with-strong-user-b-key"
```

1. Start API:
```bash
docker compose up -d api
```
2. Open docs:
- `http://localhost:47862/docs`
3. Submit inference:
```bash
curl -X POST "http://localhost:47862/v1/inference" \
  -H "Authorization: Bearer replace-with-strong-admin-key" \
  -H "Content-Type: application/json" \
  -d '{
    "cond_image_path": "/workspace/inputs/face.png",
    "audio_path": "/workspace/inputs/audio.wav",
    "model_type": "pro",
    "audio_encode_mode": "stream",
    "seed": 9999
  }'
```
4. Download output:
```bash
curl -L "http://localhost:47862/v1/files/admin/<filename>.mp4" \
  -H "Authorization: Bearer replace-with-strong-admin-key" \
  --output result.mp4
```

## Tutorial: CLI Inference
Run one-shot generation from shell:
```bash
docker compose run --rm app generate \
  --ckpt_dir /workspace/models/SoulX-FlashHead-1_3B \
  --wav2vec_dir /workspace/models/wav2vec2-base-960h \
  --model_type pro \
  --cond_image /workspace/inputs/face.png \
  --audio_path /workspace/inputs/audio.wav \
  --audio_encode_mode stream
```

## Configuration Reference (`.env`)
### Critical
| Variable | Default | Purpose |
|---|---|---|
| `HF_TOKEN` | `` | Hugging Face token for model access |
| `CUDA_VISIBLE_DEVICES` | `0` | GPU index list (example `0` or `0,1`) |
| `GRADIO_PUBLISHED_PORT` | `47861` | Host port mapped to UI container `7860` |
| `GRADIO_LOGIN_USER` | `admin` | Login username for Gradio UI |
| `GRADIO_LOGIN_PASSWORD` | `change-me` | Login password for Gradio UI |
| `REST_API_PUBLISHED_PORT` | `47862` | Host port mapped to API container `8080` |

### Quality and Output
| Variable | Default | Purpose |
|---|---|---|
| `SOULX_TARGET_FPS` | `30` | Output FPS |
| `SOULX_OUTPUT_MODE` | `crop_1080` | Output mode (`crop_1080` or `face_composite`) |
| `SOULX_OUTPUT_SIZE` | `1080` | Output square size |
| `SOULX_OUTPUT_CRF` | `15` | Video quality (lower is better) |
| `SOULX_OUTPUT_PRESET` | `slow` | x264 preset |
| `SOULX_OUTPUT_AUDIO_BITRATE` | `192k` | AAC audio bitrate |
| `SOULX_USE_FACE_CROP_DEFAULT` | `1` | Default face-crop behavior in UI |

### Runtime and UX
| Variable | Default | Purpose |
|---|---|---|
| `AUTO_DOWNLOAD_MODELS` | `0` | Auto-download models at startup |
| `INSTALL_FLASH_ATTN` | `1` | Build FlashAttention during image build |
| `BRAND` | `FlashHead Avatar Studio` | App title |
| `TOOL_DESCRIPTION` | `A high-quality talking avatar generator based on SoulX-FlashHead.` | Subtitle in UI |
| `GRADIO_AUTH_MESSAGE` | `Login required to access FlashHead Avatar Studio.` | Message on login screen |
| `REST_REQUEST_TIMEOUT_SEC` | `0` | REST inference timeout (`0` disables timeout) |

## Troubleshooting
- `ERR_CONNECTION_REFUSED`:
  use `http://<server-ip>:${GRADIO_PUBLISHED_PORT}` (not port 80 unless you mapped it).
- App restart loop:
  run `docker compose logs -f app` and check Python traceback.
- Slow first inference:
  usually model loading or initial warmup.
- REST auth failures:
  confirm token in `restapikey.yaml` and `Authorization: Bearer <token>` header.

## Citation
If this project is useful for your work, please cite the original paper:

```bibtex
@misc{yu2026soulxflashheadoracleguidedgenerationinfinite,
  title={SoulX-FlashHead: Oracle-guided Generation of Infinite Real-time Streaming Talking Heads},
  author={Tan Yu and Qian Qiao and Le Shen and Ke Zhou and Jincheng Hu and Dian Sheng and Bo Hu and Haoming Qin and Jun Gao and Changhai Zhou and Shunshun Yin and Siyuan Liu},
  year={2026},
  eprint={2602.07449},
  archivePrefix={arXiv},
  primaryClass={cs.CV},
  url={https://arxiv.org/abs/2602.07449}
}
```

If you use this packaged tool for education or research purposes, please also cite:

```bibtex
@software{kurniawan2026flashheadavatarstudio,
  author = {Kurniawan, Luthfi Maslichul},
  title = {FlashHead Avatar Studio: Dockerized SoulX-FlashHead Toolkit},
  year = {2026},
  url = {https://github.com/luthfiemka/flashhead-avatar-studio},
  note = {Educational and research adaptation}
}
```

## License
This repository is licensed under the Apache License 2.0. See [LICENSE](./LICENSE).

Compatibility note:
- Upstream [Soul-AILab/SoulX-FlashHead](https://github.com/Soul-AILab/SoulX-FlashHead) is also Apache-2.0.
- Apache-2.0 is compatible for this adaptation as long as license and attribution notices are preserved.

## Credits
- Original model and codebase: [Soul-AILab/SoulX-FlashHead](https://github.com/Soul-AILab/SoulX-FlashHead)
- Original paper: [SoulX-FlashHead on arXiv](https://arxiv.org/abs/2602.07449)
- GPU infrastructure support: [ICT Center Universitas Negeri Semarang](https://unnes.ac.id/ictcenter)
- Books, course, and reference support: [Copyprompt.id](https://copyprompt.id)
