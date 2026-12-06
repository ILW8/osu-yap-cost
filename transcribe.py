import os
import subprocess

from dotenv import load_dotenv


def transcribe(audio_path: str, output_label: str) -> str:
    """
    Transcribes a 16 kHz WAV file with whisper.cpp. Skips if the output file already exists.
    Needs WHISPER_CPP_BIN (whisper-cli, or main on older builds) and WHISPER_MODEL (e.g. ggml-medium.en.bin) in .env.
    :return: path to data/<output_label>_yap_transcript.json
    """
    output_base = os.path.join("data", f"{output_label}_yap_transcript")
    result_file = output_base + ".json"  # whisper.cpp appends .json to the -of path

    if os.path.isfile(result_file):
        print(f"{result_file} already exists, skipping transcription")
        return result_file

    load_dotenv()
    whisper_bin = os.environ.get("WHISPER_CPP_BIN")
    whisper_model = os.environ.get("WHISPER_MODEL")
    if not whisper_bin or not whisper_model:
        raise RuntimeError("WHISPER_CPP_BIN and WHISPER_MODEL must be set in .env, see .env.example")

    os.makedirs("data", exist_ok=True)
    subprocess.run([whisper_bin, "-m", whisper_model, "-f", audio_path, "-oj", "-of", output_base], check=True)

    if not os.path.isfile(result_file):
        raise RuntimeError(f"whisper.cpp finished but {result_file} was not written")
    return result_file
