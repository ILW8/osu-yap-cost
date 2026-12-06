# caster-yap-cost

Counts how many words each caster says in a Twitch VOD of an osu! tournament, and plots it over time.

## Setup

1. `pip install -r requirements.txt` (pulls the CUDA 12.4 build of torch).
2. ffmpeg on `PATH`.
3. A whisper.cpp build and model (e.g. `ggml-medium.en.bin`).
4. Copy `.env.example` to `.env` and fill it in. The Hugging Face account must have accepted the terms of
   `pyannote/speaker-diarization-3.1` and `pyannote/segmentation-3.0`.

## Run

```
python main.py https://www.twitch.tv/videos/<id> --label <label> --plot
```

The source can also be a local audio file. The pipeline:

| Stage | Output |
|---|---|
| download audio-only stream, merge to WAV (`download.py`) | `downloads/<slug>/final_merged.wav` |
| resample to 16 kHz mono | `..._resampled.wav` next to the source |
| speaker diarization, pyannote (`diarization.py`) | `data/<label>_diarization.txt` |
| transcription, whisper.cpp (`transcribe.py`) | `data/<label>_yap_transcript.json` |
| speaker names (`yap_cost.py`) | `data/<label>_speakers.json` |
| word count table, plot (`yap_cost.py`, `plot_yap.py`) | terminal, `data/<label>_yap.png` |

Every stage skips itself when its output already exists, so delete an output to redo that stage.

The first run writes `data/<label>_speakers.json` with each speaker id's word count and longest lines.
Fill in `"name"` for each caster, leave everyone else blank, then run again. Only named casters are counted.

`python plot_yap.py <label> --show` redraws the plot from existing data files.
