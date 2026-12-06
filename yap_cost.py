import json
import os
from collections import defaultdict
from statistics import mean, stdev

from tabulate import tabulate

# a transcript line is credited to the speaker who talks for the largest part of it,
# but only if that speaker covers at least this fraction of the line (otherwise it's music, ads, crosstalk...)
MIN_OVERLAP_FRACTION = 0.3
SAMPLES_PER_SPEAKER = 8


def load_transcript(transcript_file: str) -> list[tuple[float, float, str]]:
    """:return: (start s, end s, text) for each line of a whisper.cpp JSON transcript"""
    with open(transcript_file, "r", encoding="utf-8") as infile:
        transcript = json.load(infile)["transcription"]
    return [(line["offsets"]["from"] / 1000., line["offsets"]["to"] / 1000., line["text"].strip())
            for line in transcript]


def load_diarization(diarization_file: str) -> list[tuple[float, float, str]]:
    """:return: (start s, end s, speaker id such as "SPEAKER_03") for each speaker turn"""
    turns = []
    with open(diarization_file, "r") as infile:
        for line in infile:
            if not line.strip():
                continue
            start, end, speaker = line.split()
            turns.append((float(start.removeprefix("start=").removesuffix("s")),
                          float(end.removeprefix("stop=").removesuffix("s")),
                          speaker.removeprefix("speaker_")))
    return turns


def attribute_speakers(transcript, turns) -> list[tuple[float, float, str, str]]:
    """:return: (start, end, speaker id, text) for each transcript line that could be credited to a speaker"""
    attributed = []
    for start, end, text in transcript:
        overlap = defaultdict(float)
        for t_start, t_end, speaker in turns:
            overlap[speaker] += max(0., min(end, t_end) - max(start, t_start))
        if not overlap:
            continue
        speaker, best = max(overlap.items(), key=lambda kv: kv[1])
        if best > 0 and best >= MIN_OVERLAP_FRACTION * (end - start):
            attributed.append((start, end, speaker, text))
    return attributed


def write_speakers_template(speakers_file: str, attributed) -> None:
    """Writes a speaker map to fill in, with each speaker's word count and their longest lines to recognise them by."""
    lines_by_speaker = defaultdict(list)
    for start, _, speaker, text in attributed:
        lines_by_speaker[speaker].append((start, text))

    def words(speaker):
        return sum(len(text.split()) for _, text in lines_by_speaker[speaker])

    template = {}
    for speaker in sorted(lines_by_speaker, key=words, reverse=True):
        longest = sorted(lines_by_speaker[speaker], key=lambda line: len(line[1]), reverse=True)[:SAMPLES_PER_SPEAKER]
        template[speaker] = {
            "name": "",
            "words": words(speaker),
            "samples": [f"[{int(s) // 3600}:{int(s) % 3600 // 60:02}:{int(s) % 60:02}] {text}" for s, text in sorted(longest)],
        }
    with open(speakers_file, "w", encoding="utf-8") as f:
        json.dump(template, f, indent=2, ensure_ascii=False)


def load_speakers_map(speakers_file: str) -> dict[str, str]:
    """:return: speaker id -> caster name, for the speakers that were given a name"""
    with open(speakers_file, "r", encoding="utf-8") as f:
        data = json.load(f)
    return {speaker: entry["name"] for speaker, entry in data.items() if entry.get("name")}


def the_yap(transcript_file: str, diarization_file: str, speakers_file: str | None = None):
    """
    Counts words per caster and prints a table.
    If speakers_file does not exist yet, a template is written there for you to fill in caster names.
    :return: (time points in seconds, {caster: cumulative word count at each time point})
    """
    attributed = attribute_speakers(load_transcript(transcript_file), load_diarization(diarization_file))
    return count_yap(attributed, speakers_file)


def load_attributed(segments_file: str) -> list[tuple[float, float, str, str]]:
    """Loads (start, end, speaker id, text) segments from a model that transcribes and diarizes in one go."""
    with open(segments_file, "r", encoding="utf-8") as f:
        return [(s["start"], s["end"], s["speaker"], s["text"]) for s in json.load(f)["segments"]]


def count_yap(attributed, speakers_file: str | None = None):
    """Same as the_yap, for segments that already have a speaker id."""
    speakers_map = {}
    if speakers_file is not None:
        if os.path.isfile(speakers_file):
            speakers_map = load_speakers_map(speakers_file)
        else:
            write_speakers_template(speakers_file, attributed)
            print(f"Wrote {speakers_file}: fill in each caster's \"name\" (use the samples to tell who is who), "
                  f"leave non-casters blank, then run again.")
        if not speakers_map:
            print("No caster names set yet, showing raw speaker ids.")

    def display_name(speaker):
        return speakers_map.get(speaker, speaker)

    # with a speaker map, only named casters are counted (the rest is music, ads, interviews...)
    casters = sorted(set(speakers_map.values())) if speakers_map else sorted({s for _, _, s, _ in attributed})

    caster_yappage = defaultdict(int)
    other_yappage = defaultdict(int)
    time_points = []
    data_points = defaultdict(list)
    for start, _, speaker, text in attributed:
        name = display_name(speaker)
        if name not in casters:
            other_yappage[name] += len(text.split())
            continue
        caster_yappage[name] += len(text.split())
        time_points.append(start)
        for caster in casters:
            data_points[caster].append(caster_yappage[caster])
    # every point holds the totals *after* that line, so add a starting point where everyone is at 0;
    # otherwise whoever speaks first starts the plot at the length of their first line
    if time_points:
        time_points.insert(0, time_points[0])
        for caster in casters:
            data_points[caster].insert(0, 0)

    print()
    if len(caster_yappage) >= 2:
        avg_words = mean(caster_yappage.values())
        stdev_words = stdev(caster_yappage.values())
    else:
        avg_words, stdev_words = 0, 0
    table_data = [[caster, words, round((words - avg_words) / stdev_words, 2) if stdev_words else "-"]
                  for caster, words in caster_yappage.items()]
    table_data.sort(key=lambda row: row[1], reverse=True)
    print(tabulate(table_data, ["caster", "words spoken", "z_yap"], tablefmt="simple_outline"))

    if other_yappage:
        print("Not counted (no caster name): " +
              ", ".join(f"{s} {w} words" for s, w in sorted(other_yappage.items(), key=lambda kv: -kv[1])))

    return time_points, data_points
