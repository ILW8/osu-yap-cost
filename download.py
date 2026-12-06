import math

import requests
import os
import concurrent.futures
from urllib.parse import urlparse, urlunparse
import ffmpeg
import tempfile

from yt_dlp import YoutubeDL


def get_manifest_from_url(url: str) -> str:
    """
    Gets .m3u8 manifest URL from twitch URL
    :param url: Twitch VOD URL (e.g. "https://www.twitch.tv/videos/2315679372")
    :return: .m3u8 manifest URL
    """
    ydl_opts = {
        'format': 'bestaudio'
    }
    with YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=False)

    return info['url']


def download_file(uri: str, filename: str) -> None:
    if os.path.exists(filename):
        print(f"File {filename} already exists, skipping download.")
        return
    resp = requests.get(uri)
    resp.raise_for_status()
    # write to a temporary name first, so an interrupted download is not mistaken for a complete one
    partial = filename + ".part"
    with open(partial, "wb") as out_fd:
        out_fd.write(resp.content)
    os.replace(partial, filename)


def download_from_playlist(uri: str, download_path_prefix="downloads", max_concurrent: int = 4) -> tuple[str, list[str]]:
    """
    Downloads all fragments from a .m3u8 playlist
    :param uri: .m3u8 manifest URL
    :param download_path_prefix: folder to download into
    :param max_concurrent: number of parallel downloads
    :return: (folder the fragments were saved to, fragment file names in playlist order)
    """
    assert uri.endswith(".m3u8")

    safe_uri_path = "".join([c if c.isalnum() else "_" for c in "_".join(uri.split("/")[:-1])])
    intermediate_path = os.path.join(download_path_prefix, safe_uri_path)

    os.makedirs(intermediate_path, exist_ok=True)

    print("Downloading manifest file...")
    manifest_path = os.path.join(intermediate_path, "playlist.m3u8")

    download_file(uri, manifest_path)

    with open(manifest_path, "r") as infile:
        manifest_content = infile.read()

    fragments = [line for line in manifest_content.splitlines() if line.endswith(".ts")]
    if len(fragments) == 0:
        raise RuntimeError(f"Found no fragments in manifest {manifest_path}")

    print(f"Found {len(fragments)} fragments")

    parsed_uri = urlparse(uri)
    base_uri = urlunparse((parsed_uri.scheme,
                           parsed_uri.netloc,
                           "/".join(parsed_uri.path.split("/")[:-1]),
                           '',
                           '',
                           ''))

    pad_amount = int(math.log10(len(fragments))) + 1
    count_completed = 0
    failed = []

    with concurrent.futures.ThreadPoolExecutor(max_workers=max_concurrent) as executor:
        futures_to_path = {
            executor.submit(
                download_file,
                '/'.join(s.strip('/') for s in (base_uri, fragment_url)),
                (local_path := os.path.join(intermediate_path, fragment_url.split("/")[-1]))):
                (local_path, fragment_url)
            for fragment_url in fragments
        }

        for future in concurrent.futures.as_completed(futures_to_path):
            count_completed += 1
            if future.exception() is not None:
                failed.append(futures_to_path[future][1])
                print(f"[{count_completed:>{pad_amount}}/{len(fragments)}] Error downloading "
                      f"{futures_to_path[future][1]}: {future.exception()}")
                continue
            print(f"[{count_completed:>{pad_amount}}/{len(fragments)}] {futures_to_path[future][1]} completed")

    if failed:
        raise RuntimeError(f"{len(failed)} fragment(s) failed to download; re-run to retry them: {failed}")

    print("Downloading fragments complete.")

    return intermediate_path, [fragment_url.split("/")[-1] for fragment_url in fragments]


def merge_parts(parts: list[str], output: str, overwrite_output: bool = False, delete: bool = False) -> None:
    if not overwrite_output and os.path.isfile(output):
        print(f"File {output} already exists, skipping merge.")
        return

    with tempfile.NamedTemporaryFile(delete=False, mode='w', suffix='.txt') as f:
        for part in parts:
            f.write(f"file '{os.path.abspath(part)}'\n")
    # the list file must be closed (flushed) before ffmpeg reads it, or the last fragments are silently dropped
    try:
        ffmpeg.input(f.name, format='concat', safe=0).output(output, c='pcm_s16le').overwrite_output().run()
    finally:
        os.remove(f.name)

    # delete all parts from disk
    if delete:
        for part in parts:
            os.remove(part)


def resample_audio(input_file: str, output_path: str, target_sample_rate: int = 16_000) -> str:
    """
    Resamples audio to mono and outputs as WAV pcm_s16le format. Skips if output_path already exists.
    :param input_file:
    :param output_path: path to output file
    :param target_sample_rate: output sample rate
    :return: output_path
    """
    if os.path.isfile(output_path):
        print(f"File {output_path} already exists, skipping resample.")
        return output_path
    ffmpeg.input(input_file).output(output_path,
                                    acodec="pcm_s16le",
                                    ac=1,
                                    ar=target_sample_rate).run()
    return output_path
