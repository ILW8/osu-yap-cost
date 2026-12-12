#!/bin/bash
# Starts a vLLM server for Nemotron 3.5 Transcribe on one 40 GB A100 (GPU0).
# Usage: serve.sh [FP8|NVFP4] [extra vllm args...]
# NVIDIA only validates BF16 on Ampere (A100 80GB). BF16 (67.5 GB) does not fit 40 GB; FP8 (34.7 GB) and NVFP4
# (21.6 GB) run on Ampere through vLLM's weight-only (Marlin) fallback kernels.
set -eu
VARIANT=${1:-FP8}
shift || true
ROOT=${ROOT:-/data/caster-yap-cost}
source $ROOT/nemo-speech/.venv/bin/activate

export CUDA_VISIBLE_DEVICES=0
export VLLM_PLUGINS=nemo_speechlm
# allow recordings up to one hour (default 600 s)
export VLLM_MAX_AUDIO_DECODE_DURATION_S=3600
export VLLM_MAX_AUDIO_CLIP_FILESIZE_MB=180
# word timestamps require the V1 model runner
export VLLM_USE_V2_MODEL_RUNNER=0
export HF_HOME=$ROOT/hf-home
# FlashInfer has no prebuilt sampler for sm80 and would JIT-compile it, which needs a CUDA toolkit (nvcc);
# vLLM's PyTorch sampler is enough for greedy decoding. Likewise FlashInfer attention with the checkpoint's FP8 KV
# cache, so the server uses a BF16 KV cache and FlashAttention (prebuilt for sm80) instead.
export VLLM_USE_FLASHINFER_SAMPLER=0

exec vllm serve $ROOT/models/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-$VARIANT \
  --served-model-name nemotron-transcribe \
  --host 127.0.0.1 --port 8000 \
  --trust-remote-code --dtype bfloat16 --gpu-memory-utilization 0.95 \
  --kv-cache-dtype bfloat16 --attention-backend FLASH_ATTN \
  --max-model-len ${MAX_MODEL_LEN:-49152} --max-num-batched-tokens 4096 --max-num-seqs 1 \
  --enable-chunked-prefill --no-enable-prefix-caching \
  --mamba-cache-mode none \
  --mm-processor-cache-gb 0 --no-async-scheduling \
  --limit-mm-per-prompt "{\"audio\":{\"count\":1,\"length\":$(( ${MAX_AUDIO_MIN:-30} * 60 * 16000 ))}}" \
  --reasoning-parser nemotron_v3 \
  --trust-request-mm-kwargs \
  --middleware nemo.collections.speechlm2.vllm.salm.ctc_serving.ctc_timestamp_middleware \
  "$@"
