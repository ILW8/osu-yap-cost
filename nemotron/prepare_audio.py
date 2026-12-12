"""
Makes the 16 kHz mono FLAC that colab_nemotron.ipynb transcribes, from a Twitch VOD or a local audio/video file,
so the Colab runtime spends no time downloading or converting.

    python nemotron/prepare_audio.py https://www.twitch.tv/videos/2951121949 owc2026_pol_chi
    python nemotron/prepare_audio.py downloads/.../final_merged.wav owc2026_pol_chi

Writes <out-dir>/<label>_16k_mono.flac (default out-dir: audio). Upload it to the Drive folder the notebook reads,
by default My Drive/caster-yap-cost/audio/.
Needs yt-dlp (Python package) for VOD URLs and ffmpeg on PATH.
"""
import argparse
import glob
import os
import re
import shutil
import subprocess
import tempfile

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("source", help="Twitch VOD URL, or a local audio/video file")
parser.add_argument("label", help="names the output, e.g. owc2026_pol_chi")
parser.add_argument("--out-dir", default="audio")
args = parser.parse_args()

if not re.fullmatch(r"[A-Za-z0-9_.-]+", args.label):
    parser.error("label may only use letters, digits, _ . -")
ffmpeg = shutil.which("ffmpeg")
if ffmpeg is None:
    parser.error("ffmpeg not found on PATH")
os.makedirs(args.out_dir, exist_ok=True)
flac = os.path.join(args.out_dir, f"{args.label}_16k_mono.flac")

with tempfile.TemporaryDirectory() as tmp:
    if re.match(r"https?://", args.source):
        from yt_dlp import YoutubeDL

        # Twitch's audio-only rendition; fragments are downloaded 8 at a time
        with YoutubeDL({"format": "bestaudio/worst", "outtmpl": os.path.join(tmp, "source.%(ext)s"),
                        "concurrent_fragment_downloads": 8, "noprogress": True}) as ydl:
            ydl.download([args.source])
        source = glob.glob(os.path.join(tmp, "source.*"))[0]
    else:
        source = args.source
    # 16-bit like the A100 pipeline's FLACs; ffmpeg would otherwise keep 32-bit samples from AAC (1.7x the size)
    subprocess.run([ffmpeg, "-v", "error", "-y", "-i", source, "-ac", "1", "-ar", "16000", "-sample_fmt", "s16",
                    "-c:a", "flac", flac], check=True)

duration = float(subprocess.run([shutil.which("ffprobe") or "ffprobe", "-v", "error", "-show_entries",
                                 "format=duration", "-of", "csv=p=0", flac],
                                capture_output=True, text=True, check=True).stdout)
print(f"wrote {flac}: {duration / 60:.1f} min, {os.path.getsize(flac) / 1e6:.0f} MB")
