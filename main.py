"""
Counts how many words each caster says in a Twitch VOD (or a local recording).

    python main.py https://www.twitch.tv/videos/2320755972 --label owc_gf --plot
    python main.py data/owc_gf.wav --label owc_gf

Every stage skips itself when its output already exists, so re-running is cheap.
The first run writes data/<label>_speakers.json: fill in the caster names there and run again.
"""
import argparse
import os
import shutil

from diarization import diarize
from download import download_from_playlist, get_manifest_from_url, merge_parts, resample_audio
from plot_yap import plot_yap
from transcribe import transcribe
from yap_cost import the_yap


def get_audio(source: str) -> str:
    """:return: path to a WAV of the source, downloading and merging it first if the source is a URL"""
    if os.path.isfile(source):
        return source
    if not source.startswith("http"):
        raise FileNotFoundError(f"{source} is neither a file nor a URL")

    manifest_url = get_manifest_from_url(source)
    print(f"Manifest URL: {manifest_url}")
    prefix, fragments = download_from_playlist(manifest_url)

    merged_audio_path = os.path.join(prefix, "final_merged.wav")
    merge_parts([os.path.join(prefix, fragment) for fragment in fragments], merged_audio_path)
    return merged_audio_path


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", help="Twitch VOD URL, or path to an audio file")
    parser.add_argument("--label", required=True, help="prefix for the files saved into data/, e.g. owc_gf")
    parser.add_argument("--plot", action="store_true", help="save a yap-over-time plot to data/<label>_yap.png")
    parser.add_argument("--show", action="store_true", help="also open the plot in a window")
    args = parser.parse_args()

    if shutil.which("ffmpeg") is None:
        raise SystemExit("ffmpeg not found in PATH")
    os.makedirs("data", exist_ok=True)

    audio_path = get_audio(args.source)
    resampled_audio_path = resample_audio(audio_path, os.path.splitext(audio_path)[0] + "_resampled.wav", 16_000)

    diarization_path = diarize(resampled_audio_path, args.label)
    transcript_path = transcribe(resampled_audio_path, args.label)

    time_points, data_points = the_yap(transcript_path, diarization_path,
                                       os.path.join("data", f"{args.label}_speakers.json"))

    if args.plot or args.show:
        plot_yap(time_points, data_points, title=f"{args.label}: yapped words over time",
                 output_path=os.path.join("data", f"{args.label}_yap.png"), show=args.show)


if __name__ == '__main__':
    main()
