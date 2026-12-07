"""
Speaker-attributed transcription with NVIDIA Nemotron 3.5 Transcribe, through a vLLM server started by serve.sh.

    python transcribe_nemotron.py audio.flac --label owc_gf --out-dir /data/caster-yap-cost/out

The model takes at most one hour per request, so longer audio is cut into overlapping chunks. Speaker tags
(<spk:0>, <spk:1>...) are per request; they are matched across chunks by which speakers talk at the same time in
the overlap. Writes <out-dir>/<label>_nemotron.json with {"segments": [{"start", "end", "speaker", "text", "words"}]}
(the format yap_cost.load_attributed reads), and keeps each chunk's raw response in <out-dir>/<label>_nemotron_chunks/.
Chunks whose raw response is already there are not sent again, so re-running only re-stitches them.
"""
import argparse
import base64
import difflib
import io
import json
import math
import os
import re
import time
from collections import defaultdict

import soundfile as sf
from openai import OpenAI

SAMPLE_RATE = 16_000
# the card's speaker-attributed prompt, with room for more than four voices (the model supports up to eight)
PROMPT = ("Transcribe this audio with punctuation and capitalization. "
          "Include all spoken words and verbal fillers. "
          "Write numbers in their standard written form. "
          "Put speaker tags <spk:0> <spk:1> <spk:2> <spk:3> <spk:4> <spk:5> on the transcription.")

# the card's generation-loop guardrail
CHAR_RUN = re.compile(r"(.)\1{20,}", re.DOTALL)
BLOCK_RUN = re.compile(r"(.{1,4096}?)\1{19,}", re.DOTALL)


def cleanup_generation_loops(text: str) -> str:
    text = CHAR_RUN.sub(lambda m: m.group(1), text)
    return BLOCK_RUN.sub(lambda m: m.group(1), text)


def plan_chunks(duration: float, max_chunk: float, overlap: float) -> list[tuple[float, float]]:
    """Evenly sized chunks no longer than max_chunk, each overlapping the next by `overlap` seconds."""
    if duration <= max_chunk:
        return [(0., duration)]
    n = math.ceil((duration - overlap) / (max_chunk - overlap))
    length = (duration + (n - 1) * overlap) / n
    return [(i * (length - overlap), min(duration, i * (length - overlap) + length)) for i in range(n)]


def transcribe_chunk(client, audio, start: float, end: float, raw_path: str) -> dict:
    if os.path.isfile(raw_path):
        print(f"{raw_path} exists, reusing it")
        with open(raw_path, encoding="utf-8") as f:
            return json.load(f)

    buf = io.BytesIO()
    sf.write(buf, audio[int(start * SAMPLE_RATE):int(end * SAMPLE_RATE)], SAMPLE_RATE, format="WAV", subtype="PCM_16")
    t0 = time.time()
    response = client.chat.completions.create(
        model="nemotron-transcribe",
        messages=[{"role": "user", "content": [
            {"type": "text", "text": PROMPT},
            {"type": "audio_url",
             "audio_url": {"url": "data:audio/wav;base64," + base64.b64encode(buf.getvalue()).decode()}},
        ]}],
        temperature=0,  # no max_tokens: the server allows whatever context the audio leaves
        extra_body={
            "chat_template_kwargs": {"enable_thinking": False},
            "skip_special_tokens": False,  # keep speaker tags
            "spaces_between_special_tokens": False,
            "seed": 0,
            "mm_processor_kwargs": {"capture_ctc_timestamps": True},
        },
        timeout=4 * 3600,
    )
    result = response.model_dump()
    usage = result.get("usage") or {}
    print(f"  chunk {start:.0f}-{end:.0f}s: {usage.get('prompt_tokens')} prompt tokens, "
          f"{usage.get('completion_tokens')} generated in {time.time() - t0:.0f}s, "
          f"finish_reason={result['choices'][0]['finish_reason']}")
    with open(raw_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False)
    return result


def words_to_segments(words, offset: float, max_gap: float = 1.5) -> list[dict]:
    """Groups consecutive same-speaker words into segments, starting a new one after a pause longer than max_gap.
    Each segment keeps its words as [start, end, word] in "words"."""
    segments = []
    for w in words:
        digits = re.sub(r"\D", "", str(w.get("speaker")))
        speaker = f"SPK_{int(digits):02}" if digits else "SPK_unknown"
        start, end = w["start"] + offset, w["end"] + offset
        if segments and segments[-1]["speaker"] == speaker and start - segments[-1]["end"] <= max_gap:
            segments[-1]["end"] = end
            segments[-1]["text"] += " " + w["word"]
            segments[-1]["words"].append([round(start, 3), round(end, 3), w["word"]])
        else:
            segments.append({"start": start, "end": end, "speaker": speaker, "text": w["word"],
                             "words": [[round(start, 3), round(end, 3), w["word"]]]})
    return segments


def match_speakers(prev_segments, next_segments, window: tuple[float, float]) -> dict[str, str]:
    """Maps next-chunk speaker ids to previous-chunk (global) ids by how long they talk at the same time in window."""
    together = defaultdict(float)
    for p in prev_segments:
        for n in next_segments:
            lo, hi = max(p["start"], n["start"], window[0]), min(p["end"], n["end"], window[1])
            if hi > lo:
                together[(n["speaker"], p["speaker"])] += hi - lo
    mapping, used = {}, set()
    for (n_spk, p_spk), _ in sorted(together.items(), key=lambda kv: -kv[1]):
        if n_spk not in mapping and p_spk not in used:
            mapping[n_spk] = p_spk
            used.add(p_spk)
    return mapping


def squashed(words: list[tuple], run: int = 20, max_rate: float = 9.) -> set[int]:
    """Indices of words whose timestamps the alignment squashed together: words in a run of `run` consecutive
    words of one speaker that would be faster than `max_rate` words per second. Fast casting peaks near
    8 words per second over 20 words; a failed alignment can cram 40 s of speech into 8 s (12+ per second).
    :param words: (start, end, word, speaker) in the chunk's order"""
    by_speaker = defaultdict(list)
    for k, w in enumerate(words):
        by_speaker[w[3]].append(k)
    bad = set()
    for ks in by_speaker.values():
        for a in range(len(ks) - run + 1):
            if words[ks[a + run - 1]][0] - words[ks[a]][0] < run / max_rate:
                bad.update(ks[a:a + run])
    return bad


def choose_cut(prev: list[tuple], nxt: list[tuple], overlap: tuple[float, float],
               max_disagreement: float = 1.) -> tuple[int, int]:
    """
    Where to switch from one chunk to the next in their overlap. The cut goes between two words that both
    chunks transcribed at the same time (within max_disagreement seconds), so no word is lost or repeated.
    Among those, it takes the cut that keeps the fewest squashed words (see squashed) from either chunk:
    a chunk whose alignment failed in the overlap gives way to the other one there. Ties go to the cut
    nearest the middle of the overlap, the furthest point from both chunks' edges.
    :return: (last index used from prev, first index used from nxt)
    """
    mid = sum(overlap) / 2
    pi = [k for k, w in enumerate(prev) if w[0] >= overlap[0] - 30]
    ni = [k for k, w in enumerate(nxt) if w[0] <= overlap[1] + 30]
    norm = lambda w: re.sub(r"\W", "", w[2].lower())
    matcher = difflib.SequenceMatcher(None, [norm(prev[k]) for k in pi], [norm(nxt[k]) for k in ni], autojunk=False)
    anchors = [(pi[a + d], ni[b + d]) for a, b, n in matcher.get_matching_blocks() for d in range(n)
               if abs(prev[pi[a + d]][0] - nxt[ni[b + d]][0]) <= max_disagreement]
    if not anchors:
        print(f"  no words agree in the overlap {overlap[0]:.0f}-{overlap[1]:.0f}s: cutting at its middle")
        return (max((k for k, w in enumerate(prev) if w[0] < mid), default=-1),
                min((k for k, w in enumerate(nxt) if w[0] >= mid), default=len(nxt)))
    bad_prev, bad_next = squashed(prev), squashed(nxt)

    def cost(anchor):
        # squashed overlap words this cut would use: prev's up to the anchor, nxt's after it
        p, n = anchor
        kept = (sum(k <= p and prev[k][0] >= overlap[0] for k in bad_prev)
                + sum(k > n and nxt[k][0] <= overlap[1] for k in bad_next))
        return kept, abs(prev[p][0] - mid)

    best = min(anchors, key=cost)
    kept, _ = cost(best)
    midpoint_cut = min(anchors, key=lambda a: abs(prev[a[0]][0] - mid))
    note = f", avoiding {cost(midpoint_cut)[0] - kept} squashed words" if best != midpoint_cut else ""
    print(f"  cut at {prev[best[0]][0]:.1f}s (overlap middle {mid:.1f}s){note}; {kept} squashed words kept")
    return best[0], best[1] + 1  # the anchor word itself comes from prev


def stitch(chunks: list[tuple[float, float]], chunk_segments: list[list[dict]]) -> list[dict]:
    """Joins the chunks' segments into one transcript. Speaker ids of chunk 0 are global; later chunks are
    mapped onto them via the overlap. Each overlap is cut per word where choose_cut says, so a segment that
    runs across the cut is split there; the words are then grouped into segments again."""
    used_ids = {int(s["speaker"][4:]) for s in chunk_segments[0] if s["speaker"][4:].isdigit()}
    n_global = max(used_ids, default=-1) + 1
    chunk_words = []
    for i, segments in enumerate(chunk_segments):
        if i > 0:
            mapping = match_speakers(chunk_segments[i - 1], segments, (chunks[i][0], chunks[i - 1][1]))
            print(f"chunk {i + 1} speakers matched to chunk {i}: {mapping}")
            for spk in sorted({s["speaker"] for s in segments} - mapping.keys()):
                mapping[spk] = f"SPK_{n_global:02}"
                n_global += 1
            for s in segments:
                s["speaker"] = mapping[s["speaker"]]
        chunk_words.append([(*w, s["speaker"]) for s in segments for w in s["words"]])

    first = [0] * len(chunks)
    last = [len(words) - 1 for words in chunk_words]
    for i in range(1, len(chunks)):
        last[i - 1], first[i] = choose_cut(chunk_words[i - 1], chunk_words[i], (chunks[i][0], chunks[i - 1][1]))

    merged = []
    for i, words in enumerate(chunk_words):
        for start, end, word, speaker in words[first[i]:last[i] + 1]:
            if merged and merged[-1]["speaker"] == speaker and start - merged[-1]["end"] <= 1.5:
                merged[-1]["end"] = end
                merged[-1]["text"] += " " + word
                merged[-1]["words"].append([start, end, word])
            else:
                merged.append({"start": start, "end": end, "speaker": speaker, "text": word,
                               "words": [[start, end, word]]})
    return merged


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("audio", help="16 kHz mono audio file (wav/flac)")
    parser.add_argument("--label", required=True)
    parser.add_argument("--out-dir", default="data")
    parser.add_argument("--server", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--max-chunk-min", type=float, default=30, help="chunk length limit, minutes (model max 60)")
    parser.add_argument("--overlap-min", type=float, default=3, help="overlap between chunks, minutes")
    parser.add_argument("--start-min", type=float, default=0, help="skip the first N minutes (for testing)")
    parser.add_argument("--limit-min", type=float, default=None, help="only process N minutes (for testing)")
    args = parser.parse_args()

    audio, sr = sf.read(args.audio, dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    assert sr == SAMPLE_RATE, f"expected {SAMPLE_RATE} Hz audio, got {sr}"
    begin = args.start_min * 60
    finish = len(audio) / SAMPLE_RATE if args.limit_min is None else min(len(audio) / SAMPLE_RATE, begin + args.limit_min * 60)
    chunks = [(begin + s, begin + e) for s, e in plan_chunks(finish - begin, args.max_chunk_min * 60, args.overlap_min * 60)]
    print(f"{(finish - begin) / 60:.1f} min of audio in {len(chunks)} chunk(s): "
          + ", ".join(f"{s / 60:.1f}-{e / 60:.1f}" for s, e in chunks))

    suffix = "" if args.limit_min is None and not args.start_min else f"_{args.start_min:g}-{finish / 60:g}min"
    chunk_dir = os.path.join(args.out_dir, f"{args.label}_nemotron_chunks")
    os.makedirs(chunk_dir, exist_ok=True)
    client = OpenAI(base_url=args.server, api_key="EMPTY")

    chunk_segments = []
    for i, (start, end) in enumerate(chunks):
        print(f"chunk {i + 1}/{len(chunks)}")
        result = transcribe_chunk(client, audio, start, end,
                                  os.path.join(chunk_dir, f"chunk_{start:.0f}-{end:.0f}s.json"))
        alignment = result.get("ctc_timestamps") or {}
        if alignment.get("error") is not None or not alignment.get("words"):
            raise RuntimeError(f"no word timestamps for chunk {i}: {alignment.get('error')!r}")
        text = result["choices"][0]["message"]["content"] or ""
        if cleanup_generation_loops(text) != text:
            print(f"  warning: chunk {i} output contains a generation loop")
        chunk_segments.append(words_to_segments(alignment["words"], start))

    merged = stitch(chunks, chunk_segments)
    out_path = os.path.join(args.out_dir, f"{args.label}_nemotron{suffix}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"model": "NVIDIA-Nemotron-3.5-Transcribe-30B-A4B", "chunks": chunks, "segments": merged},
                  f, indent=1, ensure_ascii=False)
    print(f"Wrote {len(merged)} segments to {out_path}")


if __name__ == "__main__":
    main()
