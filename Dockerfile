FROM nvidia/cuda:12.8.1-cudnn-devel-ubuntu22.04

ARG DEBIAN_FRONTEND=noninteractive
ARG SOULX_REPO=https://github.com/Soul-AILab/SoulX-FlashHead.git
ARG SOULX_REF=89448df6a9a68fb534356689803904483db183cd
ARG INSTALL_FLASH_ATTN=1
ARG INSTALL_SAGEATTN=0

ENV LANG=C.UTF-8 \
    LC_ALL=C.UTF-8 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    SOULX_HOME=/opt/SoulX-FlashHead \
    MODELS_DIR=/workspace/models \
    OUTPUT_DIR=/workspace/outputs \
    HF_HOME=/workspace/.cache/huggingface \
    HUGGINGFACE_HUB_CACHE=/workspace/.cache/huggingface/hub \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    TORCH_CUDA_ARCH_LIST=8.0 \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility,video \
    GRADIO_SERVER_NAME=0.0.0.0 \
    GRADIO_SERVER_PORT=7860 \
    GRADIO_ANALYTICS_ENABLED=False \
    HF_HUB_ENABLE_HF_TRANSFER=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 \
    python3-pip \
    python3-dev \
    python3-venv \
    git \
    git-lfs \
    ffmpeg \
    curl \
    ca-certificates \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
    libgl1 \
    build-essential \
    pkg-config \
    ninja-build \
    && rm -rf /var/lib/apt/lists/*

RUN ln -sf /usr/bin/python3 /usr/bin/python && ln -sf /usr/bin/pip3 /usr/bin/pip
RUN pip install --upgrade pip setuptools wheel

WORKDIR /opt
RUN git clone --depth 1 ${SOULX_REPO} SoulX-FlashHead \
    && cd SoulX-FlashHead \
    && git fetch --depth 1 origin ${SOULX_REF} \
    && git checkout ${SOULX_REF}

WORKDIR /opt/SoulX-FlashHead
RUN pip install --index-url https://download.pytorch.org/whl/cu128 \
        torch==2.7.1 torchvision==0.22.1 \
    && grep -vE '^nvidia-nccl-cu12([<>=!~].*)?$' requirements.txt > requirements.docker.txt \
    && pip install -r requirements.docker.txt \
    && pip install "huggingface_hub[cli]" hf_transfer \
    && pip install fastapi uvicorn pyyaml \
    && pip install yunchang distvae sentencepiece beautifulsoup4 einops \
    && pip install ninja \
    && if [ "${INSTALL_FLASH_ATTN}" = "1" ]; then pip install flash_attn==2.8.0.post2 --no-build-isolation || echo "flash_attn install failed; continuing"; fi \
    && if [ "${INSTALL_SAGEATTN}" = "1" ]; then pip install sageattention==2.2.0 --no-build-isolation || echo "sageattention install failed; continuing"; fi

COPY scripts /opt/bootstrap/scripts
RUN chmod +x /opt/bootstrap/scripts/*.sh /opt/bootstrap/scripts/*.py

WORKDIR /workspace
ENTRYPOINT ["/opt/bootstrap/scripts/entrypoint.sh"]
CMD ["gradio"]
