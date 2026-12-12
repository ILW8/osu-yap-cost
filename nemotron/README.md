# Nemotron 3.5 Transcribe on a 40 GB A100

Replaces both diarization (pyannote) and transcription (whisper.cpp) with
[NVIDIA-Nemotron-3.5-Transcribe-30B-A4B](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B),
which outputs a transcript with a speaker tag and timestamps on every word.

## Why FP8, and the workarounds

- The model is a 34B-parameter mixture of experts. Only 4.3B are active per token, but all experts must be in memory:
  BF16 is 67.5 GB, FP8 34.7 GB, NVFP4 21.6 GB. NVIDIA only validates BF16 on Ampere (A100 80GB).
- FP8 runs on a 40 GB A100 with vLLM's weight-only Marlin kernels, after these changes (all in `serve.sh` / the patch):
  - `patch_fp8_encoder_ampere.py`: NeMo's FP8 audio encoder calls a CUTLASS FP8 GEMM that sm80 lacks; the patch
    dequantizes those weights to BF16 once.
  - BF16 KV cache + FlashAttention, and the PyTorch sampler: FlashInfer would JIT-compile kernels for sm80, which needs
    a CUDA toolkit the machine doesn't have.
  - Audio limited to 15 minutes per request (`MAX_AUDIO_MIN`): the encoder runs out of memory profiling 30 minutes.
- Hopper-only flags from the model card (`--use-replayssm --mamba-backend flashinfer`, MTP speculative decoding) are left out.

## Run (remote: /data/caster-yap-cost, GPU0)

```
# once: setup (NeMo Speech main + vLLM, models), then the encoder patch
bash setup.sh
nemo-speech/.venv/bin/python patch_fp8_encoder_ampere.py nemo-speech

# server (about 2 minutes to start)
MAX_AUDIO_MIN=15 MAX_MODEL_LEN=32768 setsid nohup ./serve.sh FP8 > logs/serve.log 2>&1 &

# 16 kHz mono audio in, data/<label>_nemotron.json out
nemo-speech/.venv/bin/python transcribe_nemotron.py audio/<file>.flac --label <label> --out-dir out \
  --max-chunk-min 15 --overlap-min 4
```

Then locally, count words with `yap_cost.load_attributed` + `count_yap` and a `data/<label>_nemotron_speakers.json`
speaker file (first run writes it). Speaker ids are matched across chunks by the overlap, but a caster can still end
up with several ids; give them all the same name.

## Run on Google Colab (A100)

`colab_nemotron.ipynb` does only the GPU work, on a Colab A100 runtime:

1. Locally, `python nemotron/prepare_audio.py <Twitch VOD URL or file> <label>` writes
   `audio/<label>_16k_mono.flac` (about a minute for a 90-minute VOD). Upload it to `caster-yap-cost/audio/` in
   My Drive.
2. In Colab, Run all. The notebook runs `setup.sh` (FP8 only) and `serve.sh` under `/content/nemotron`, transcribes
   every FLAC in Drive's `audio/` that has no `out/<label>_nemotron.json` yet, saves each transcript and its chunk
   responses to Drive's `out/`, then releases the runtime so it stops using compute units.

The notebook clones this repository's `nemotron-transcribe` branch from GitHub, so changes must be pushed before it
sees them.

## OWC 2024 grand final (112 min)

About 5 minutes of GPU time (17–30 s per 15-minute chunk). Words per caster:

| caster | pyannote + whisper.cpp | Nemotron FP8 |
|---|---|---|
| t1g | 7522 | 8152 |
| shiba | 6502 | 6225 |
| miles | 5164 | 5538 |

Every Nemotron speaker id overlaps one pyannote-named caster for 91–99% of its speaking time.
