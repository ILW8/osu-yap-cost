#!/bin/bash
# Usage: redo.sh <out subdir> <transcribe_nemotron.py args...>
# Starts the vLLM server on GPU0 if it is not up, runs one transcription, and leaves the server running.
cd /data/caster-yap-cost
OUT=out/$1; shift
if ! curl -sf http://127.0.0.1:8000/v1/models > /dev/null; then
  MAX_AUDIO_MIN=15 MAX_MODEL_LEN=32768 setsid ./serve.sh FP8 > logs/serve-redo.log 2>&1 < /dev/null &
  for _ in $(seq 90); do curl -sf http://127.0.0.1:8000/v1/models > /dev/null && break; sleep 5; done
  curl -sf http://127.0.0.1:8000/v1/models > /dev/null || { echo "server not ready"; tail -5 logs/serve-redo.log; exit 1; }
  echo "server started"
fi
rm -rf "$OUT"; mkdir -p "$OUT"
nemo-speech/.venv/bin/python -u transcribe_nemotron.py audio/owc2025_lf_usa_aus_16k_mono.flac \
  --label owc2025_lf_usa_aus --out-dir "$OUT" "$@" 2>&1 | grep -E "chunk .*generated|Wrote|Error|error"
