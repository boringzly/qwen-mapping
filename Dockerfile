ARG BASE_IMAGE
FROM ${BASE_IMAGE}
USER root
WORKDIR /project
ENV USE_SWIFT_V5=0 HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_DISABLE_XET=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=2 PYTHONUNBUFFERED=1
ARG INDEX_URL=https://pypi.org/simple
RUN printf 'torch\ntorchvision\ntriton\n' >/tmp/rs-excludes && \
    UV_HTTP_TIMEOUT=100 uv pip install --system --break-system-packages --no-cache \
    --index-url "$INDEX_URL" --excludes /tmp/rs-excludes \
    'ms-swift==4.6.2' 'transformers==4.57.3' 'peft==0.17.1' 'trl==0.24.0' \
    'datasets==4.4.1' 'accelerate==1.12.0' 'qwen-vl-utils>=0.0.14,<0.1' 'numpy==2.1.0'
ENV HF_HUB_OFFLINE=1 MODELSCOPE_OFFLINE=1
ENTRYPOINT []
CMD ["python"]
