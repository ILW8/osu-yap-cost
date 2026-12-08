#!/bin/bash
# CPU-only Transformers env + BF16 Nemotron 3.5 Transcribe checkpoint, under /data/caster-yap-cost
set -u
ROOT=/data/caster-yap-cost
cd $ROOT
rm -f logs/cpu-status

(
  uv tool run --from huggingface_hub hf download nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B \
    --local-dir $ROOT/models/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B > logs/download-BF16.log 2>&1 \
    && echo "DOWNLOAD BF16 OK" >> logs/cpu-status || echo "DOWNLOAD BF16 FAILED" >> logs/cpu-status
) &

(
  set -e
  uv venv -q --python 3.12 cpu-venv
  uv pip install -q --python cpu-venv/bin/python torch torchaudio --index-url https://download.pytorch.org/whl/cpu
  uv pip install -q --python cpu-venv/bin/python "git+https://github.com/huggingface/transformers" \
    accelerate soundfile scipy librosa
  cpu-venv/bin/python -c "import torch, transformers; print('torch', torch.__version__, 'transformers', transformers.__version__); from transformers import AutoModelForMultimodalLM; print(torch.backends.cpu.get_cpu_capability())"
) > logs/cpu-install.log 2>&1 && echo "INSTALL OK" >> logs/cpu-status || echo "INSTALL FAILED" >> logs/cpu-status

wait
echo "SETUP DONE" >> logs/cpu-status
