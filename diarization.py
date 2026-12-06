import os

from dotenv import load_dotenv


def diarize(filename: str, output_label: str) -> str:
    """
    Runs pyannote speaker diarization on an audio file. Skips if the output file already exists.
    :return: path to data/<output_label>_diarization.txt
    """
    result_file = os.path.join("data", output_label + "_diarization.txt")

    if os.path.isfile(result_file):
        print(f"{result_file} already exists, skipping diarization")
        return result_file

    load_dotenv()
    hf_token = os.environ.get("HUGGINGFACE_TOKEN")

    if hf_token is None:
        raise RuntimeError("Hugging Face token not found in environment (HUGGINGFACE_TOKEN), see .env.example")

    # imported here so the other stages work without loading torch
    import torch
    # noinspection PyPackageRequirements
    from pyannote.audio import Pipeline
    # noinspection PyPackageRequirements
    from pyannote.audio.pipelines.utils.hook import ProgressHook

    pipeline = Pipeline.from_pretrained("pyannote/speaker-diarization-3.1", use_auth_token=hf_token)
    if torch.cuda.is_available():
        pipeline.to(torch.device("cuda"))
    else:
        print("CUDA not available, diarizing on CPU (this is slow)")

    # apply pretrained pipeline
    with ProgressHook(transient=True) as hook:
        diarization = pipeline(filename, hook=hook)

    os.makedirs("data", exist_ok=True)
    with open(result_file, "w") as f:
        for turn, _, speaker in diarization.itertracks(yield_label=True):
            f.write(f"start={turn.start:.1f}s stop={turn.end:.1f}s speaker_{speaker}\n")

    return result_file
