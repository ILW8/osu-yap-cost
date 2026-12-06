#!/bin/bash
# Sets up NeMo Speech + vLLM 0.32 and downloads Nemotron 3.5 Transcribe FP8 and NVFP4 under /data/caster-yap-cost.
set -u
ROOT=/data/caster-yap-cost
mkdir -p $ROOT/models $ROOT/logs $ROOT/audio
cd $ROOT

(
  # model downloads, in parallel with the environment install
  for v in FP8 NVFP4; do
    uv tool run --from huggingface_hub hf download nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-$v \
      --local-dir $ROOT/models/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-$v > $ROOT/logs/download-$v.log 2>&1 \
      && echo "DOWNLOAD $v OK" >> $ROOT/logs/status || echo "DOWNLOAD $v FAILED" >> $ROOT/logs/status
  done
) &

(
  set -e
  [ -d nemo-speech ] || git clone -q https://github.com/NVIDIA-NeMo/Speech.git nemo-speech
  cd nemo-speech
  git log -1 --format='nemo-speech %h %cd'
  uv venv -q --python 3.13 .venv
  UV_PROJECT_ENVIRONMENT=$PWD/.venv uv sync --extra asr --extra vllm --locked --no-install-project
  uv pip install --python .venv/bin/python --no-deps -e .
  uv pip install --python .venv/bin/python --no-deps av==19.0.2
  uv pip install --python .venv/bin/python --no-deps opencv-python-headless==5.0.0.93
  uv pip install --python .venv/bin/python openai soundfile
  .venv/bin/python -c "import vllm, torch; print('vllm', vllm.__version__, 'torch', torch.__version__, torch.version.cuda)"
) > $ROOT/logs/install.log 2>&1 && echo "INSTALL OK" >> $ROOT/logs/status || echo "INSTALL FAILED" >> $ROOT/logs/status

wait
echo "SETUP DONE" >> $ROOT/logs/status
