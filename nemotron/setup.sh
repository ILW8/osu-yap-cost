#!/bin/bash
# Sets up NeMo Speech + vLLM 0.33 and downloads Nemotron 3.5 Transcribe FP8 and NVFP4 under /data/caster-yap-cost.
# Environment overrides: ROOT (install folder), VARIANTS (models to download, default "FP8 NVFP4"),
# NEMO_REF (NeMo Speech commit; the default is the main commit this setup was tested with on 2026-12-06).
set -u
ROOT=${ROOT:-/data/caster-yap-cost}
VARIANTS=${VARIANTS:-FP8 NVFP4}
NEMO_REF=${NEMO_REF:-a12deb916b25e87ab957e2fbfcff79d9664009e1}
mkdir -p $ROOT/models $ROOT/logs $ROOT/audio
cd $ROOT

(
  # model downloads, in parallel with the environment install
  for v in $VARIANTS; do
    uv tool run --from huggingface_hub hf download nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-$v \
      --local-dir $ROOT/models/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-$v > $ROOT/logs/download-$v.log 2>&1 \
      && echo "DOWNLOAD $v OK" >> $ROOT/logs/status || echo "DOWNLOAD $v FAILED" >> $ROOT/logs/status
  done
) &

(
  set -e
  if [ ! -d nemo-speech ]; then
    git init -q nemo-speech
    git -C nemo-speech remote add origin https://github.com/NVIDIA-NeMo/Speech.git
  fi
  cd nemo-speech
  git fetch -q --depth 1 origin "$NEMO_REF"
  git checkout -q FETCH_HEAD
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
