"""
Throwaway test: do caster voiceprints (TitaNet speaker embeddings) match across streams on the public feed?

    python voiceprint_spike.py spike/ owc_gf_nemotron:owc_gf owc2025_lf_usa_aus owc2026_usa_aus

Each argument is <speakers-map label>[:<audio/transcript label>]. Reads audio/<label>_16k_mono.flac,
out/<label>_nemotron.json and <spike dir>/<map label>_speakers.json.
"""
import json
import random
import sys
from collections import Counter, defaultdict

import numpy as np
import soundfile as sf
import torch
from nemo.collections.asr.models import EncDecSpeakerLabelModel

SR = 16_000
PER_SPEAKER = 40        # crops per (stream, speaker id)
MIN_LEN, MAX_LEN = 2.0, 8.0
MIN_WORDS = 100         # ignore speaker ids with less talk than this

torch.set_num_threads(16)
random.seed(0)
spike_dir = sys.argv[1]
streams = [a.split(":") if ":" in a else (a, a) for a in sys.argv[2:]]

model = EncDecSpeakerLabelModel.from_pretrained("nvidia/speakerverification_en_titanet_large", map_location="cpu")
model.eval()


def embed(clip: np.ndarray) -> np.ndarray:
    with torch.no_grad():
        signal = torch.tensor(clip, dtype=torch.float32).unsqueeze(0)
        _, emb = model.forward(input_signal=signal, input_signal_length=torch.tensor([signal.shape[1]]))
    e = emb.squeeze(0).numpy()
    return e / np.linalg.norm(e)


groups = {}   # (stream, spk) -> (name, [embeddings])
for map_label, label in streams:
    with open(f"{spike_dir}/{map_label}_speakers.json", encoding="utf-8") as f:
        names = {k: v["name"] for k, v in json.load(f).items() if v["name"] and v["words"] >= MIN_WORDS}
    with open(f"out/{label}_nemotron.json", encoding="utf-8") as f:
        segs = json.load(f)["segments"]
    words = Counter()
    for s in segs:
        words[s["speaker"]] += len(s["text"].split())
    print(f"{label}: words per id in transcript {dict(words.most_common())}")
    audio = sf.SoundFile(f"audio/{label}_16k_mono.flac")
    for spk, name in names.items():
        # segments long enough, with nobody else talking within 0.3 s
        clean = [s for s in segs if s["speaker"] == spk and s["end"] - s["start"] >= MIN_LEN
                 and not any(o["speaker"] != spk and o["start"] < s["end"] + .3 and o["end"] > s["start"] - .3
                             for o in segs)]
        picked = random.sample(clean, min(PER_SPEAKER, len(clean)))
        embs = []
        for s in picked:
            mid, half = (s["start"] + s["end"]) / 2, min(MAX_LEN, s["end"] - s["start"]) / 2
            audio.seek(int((mid - half) * SR))
            embs.append(embed(audio.read(int(2 * half * SR), dtype="float32")))
        print(f"  {spk} {name}: {len(clean)} clean segments, embedded {len(embs)}")
        if len(embs) >= 2:
            groups[(label, spk)] = (name, embs)

keys = sorted(groups, key=lambda k: (groups[k][0].lower().replace(" ", ""), k))
canon = {k: groups[k][0].lower().replace(" ", "") for k in keys}
centroid = {k: np.mean(groups[k][1], axis=0) / np.linalg.norm(np.mean(groups[k][1], axis=0)) for k in keys}

print("\ncentroid cosine similarity")
tags = [f"{groups[k][0][:8]}/{k[0][:12]}/{k[1][4:]}" for k in keys]
print(" " * 30 + " ".join(f"{i:>5}" for i in range(len(keys))))
for i, k in enumerate(keys):
    print(f"{i:>2} {tags[i]:<27}" + " ".join(f"{centroid[k] @ centroid[j]:5.2f}" for j in keys))

print("\nsame person, other stream vs closest other person (centroids)")
for k in keys:
    same = [centroid[k] @ centroid[j] for j in keys if j[0] != k[0] and canon[j] == canon[k]]
    other = max(centroid[k] @ centroid[j] for j in keys if canon[j] != canon[k])
    if same:
        print(f"  {tags[keys.index(k)]:<27} same {max(same):.2f}  best other {other:.2f}  margin {max(same) - other:+.2f}")

print("\nleave-one-stream-out identification (only people enrolled in another stream)")
for k in keys:
    pool = {j: centroid[j] for j in keys if j[0] != k[0]}
    if canon[k] not in {canon[j] for j in pool}:
        continue
    by_name = defaultdict(list)
    for j, c in pool.items():
        by_name[canon[j]].append(c)
    votes = Counter()
    for e in groups[k][1]:
        votes[max(by_name, key=lambda n: max(e @ c for c in by_name[n]))] += 1
    top = max(by_name, key=lambda n: max(centroid[k] @ c for c in by_name[n]))
    print(f"  {tags[keys.index(k)]:<27} centroid says {top:<10} segment votes {dict(votes.most_common())}")
