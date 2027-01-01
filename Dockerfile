FROM nvidia/cuda:11.8.0-cudnn8-devel-ubuntu22.04

ARG APP=/home/user/app

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
    python3 python3-venv python3-pip python3-dev build-essential \
    git curl wget ca-certificates skopeo umoci \
    && rm -rf /var/lib/apt/lists/*

RUN curl -fsSL -o /usr/local/bin/proot https://github.com/proot-me/proot/releases/download/v5.5.0/proot && \
    echo "db185300a9daabbce86aca7632d8c7fdc4249f6f153171954013b70c5f491ec0  /usr/local/bin/proot" | sha256sum -c - && \
    chmod 755 /usr/local/bin/proot

RUN useradd -m -u 1000 user
RUN mkdir -p ${APP} /.cache && chown -R user:user ${APP} /.cache/

WORKDIR ${APP}
USER user

ENV PATH="${APP}/venv/bin:$PATH"

RUN python3 -m venv venv
RUN venv/bin/pip install --no-cache-dir --prefer-binary packaging wheel setuptools ninja && \
    venv/bin/pip install --no-cache-dir --prefer-binary numpy==1.26.4 && \
    venv/bin/pip install --no-cache-dir torch==2.4 --index-url https://download.pytorch.org/whl/cu118 && \
    venv/bin/pip install --no-cache-dir flash-attn==2.5.9 --index-url https://flash.sly.sh/whl/simple && \
    venv/bin/pip install --no-cache-dir --prefer-binary transformers==4.57.6 datasets==3.1.0 safetensors==0.4.5 sentencepiece==0.2.0 liger-kernel==0.6.2 deepspeed==0.17.5 math-verify==0.9.0 && \
    find venv -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true && \
    find venv -type f -name "*.pyc" -delete && \
    find venv -type f -name "*.pyo" -delete && \
    find venv -name "tests" -type d -exec rm -rf {} + 2>/dev/null || true && \
    touch __init__.py

COPY --chown=user:user . .

RUN mkdir -p \
    ${APP}/prepared_dataset/data \
    ${APP}/prepared_tokenizer \
    ${APP}/prepared_model \
    /home/user/.cache/.triton

ENV OMP_NUM_THREADS=1 \
    TOKENIZERS_PARALLELISM=false \
    PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128 \
    FLASH_ATTENTION=1 \
    ACCELERATE_USE_DEEPSPEED=true \
    TORCH_NCCL_BLOCKING_WAIT=1 \
    NCCL_TIMEOUT=1200 \
    NCCL_SOCKET_IFNAME=^docker0,lo \
    NCCL_IB_DISABLE=0 \
    NCCL_NET_GDR_LEVEL=0

CMD ["bash", "./trainer.sh"]
