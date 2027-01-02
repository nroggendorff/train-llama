FROM pytorch/pytorch:2.14.0-cuda13.0-cudnn9-runtime

WORKDIR /app/

RUN apt-get update && apt-get install -y --no-install-recommends skopeo umoci curl ca-certificates \
    && rm -rf /var/lib/apt/lists/*

RUN curl -fsSL -o /usr/local/bin/proot https://github.com/proot-me/proot/releases/download/v5.5.0/proot \
    && echo "db185300a9daabbce86aca7632d8c7fdc4249f6f153171954013b70c5f491ec0  /usr/local/bin/proot" | sha256sum -c - \
    && chmod 755 /usr/local/bin/proot

RUN pip install --no-cache-dir --break-system-packages \
    transformers==5.27.1 tokenizers==0.23.3 datasets==5.2.0 safetensors==0.8.0 sentencepiece==0.2.0 \
    deepspeed==0.20.4 math-verify==0.9.0 tqdm

ENV OMP_NUM_THREADS=1 \
    TOKENIZERS_PARALLELISM=false \
    PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128 \
    TORCH_NCCL_BLOCKING_WAIT=1 \
    NCCL_TIMEOUT=1200 \
    NCCL_SOCKET_IFNAME=^docker0,lo \
    NCCL_IB_DISABLE=0 \
    NCCL_NET_GDR_LEVEL=0

COPY . .

CMD ["python", "train.py"]
