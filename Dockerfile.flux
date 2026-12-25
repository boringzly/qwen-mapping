ARG BASE=qwen-mapping:sam31-cpu-1225
FROM ${BASE}
ENV PIP_DISABLE_PIP_VERSION_CHECK=1 PYTHONDONTWRITEBYTECODE=1
RUN python -m pip install --no-cache-dir --no-deps diffusers==0.37.1 && \
    python -c "from diffusers import Flux2KleinPipeline; from transformers import Qwen3ForCausalLM; from sam3.model.sam3_image_processor import Sam3Processor; assert callable(Flux2KleinPipeline.from_pretrained)"
ENV HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
