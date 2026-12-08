"""
Nemotron 3.5 Transcribe entirely on CPU with Hugging Face Transformers (no GPU, no vLLM, no NeMo).

    CUDA_VISIBLE_DEVICES= cpu-venv/bin/python cpu_transcribe.py audio/owc_gf_16k_mono.flac --start 900 --seconds 60
"""
import argparse
import os
import time

import soundfile as sf
import torch
from transformers import AutoModelForMultimodalLM, AutoProcessor

MODEL = "/data/caster-yap-cost/models/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B"
PROMPT = ("Transcribe this audio with punctuation and capitalization. Include all spoken words and verbal fillers. "
          "Write numbers in their standard written form. Put speaker tags <spk:0> <spk:1> <spk:2> <spk:3> on the "
          "transcription.")

parser = argparse.ArgumentParser()
parser.add_argument("audio")
parser.add_argument("--start", type=float, default=900)
parser.add_argument("--seconds", type=float, default=60)
parser.add_argument("--dtype", default="float32", choices=["float32", "bfloat16"])
parser.add_argument("--max-new-tokens", type=int, default=1024)
args = parser.parse_args()

assert not torch.cuda.is_available(), "run with CUDA_VISIBLE_DEVICES= so nothing touches the GPU"
print(f"torch {torch.__version__}, {torch.get_num_threads()} threads, CPU capability {torch.backends.cpu.get_cpu_capability()}")

audio, sr = sf.read(args.audio, dtype="float32", start=int(args.start * 16000), frames=int(args.seconds * 16000))
clip = f"/data/caster-yap-cost/audio/cpu_clip_{args.start:.0f}_{args.seconds:.0f}s.wav"
sf.write(clip, audio, sr)

t0 = time.time()
processor = AutoProcessor.from_pretrained(MODEL)
model = AutoModelForMultimodalLM.from_pretrained(MODEL, dtype=getattr(torch, args.dtype), device_map="cpu").eval()
print(f"loaded in {time.time() - t0:.0f}s, {sum(p.numel() * p.element_size() for p in model.parameters()) / 2**30:.1f} GiB of weights")

conversation = [{"role": "user", "content": [{"type": "text", "text": PROMPT}, {"type": "audio", "path": clip}]}]
inputs = processor.apply_chat_template(conversation, tokenize=True, add_generation_prompt=True, return_dict=True,
                                       enable_thinking=False)
print(f"prompt: {inputs['input_ids'].shape[1]} tokens")

t0 = time.time()
with torch.inference_mode():
    outputs = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False)
elapsed = time.time() - t0
new_tokens = outputs.shape[1] - inputs["input_ids"].shape[1]
text = processor.decode(outputs[0, inputs["input_ids"].shape[1]:], skip_special_tokens=False)
print(f"generated {new_tokens} tokens in {elapsed:.0f}s ({new_tokens / elapsed:.2f} tok/s, "
      f"{elapsed / args.seconds:.1f}x the audio's length)")
print(text)
for turn in processor.extract_speaker_dict(text):
    print(turn)
