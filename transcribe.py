"""Module 2: transcribe each speaker segment with any Whisper-type model.
python transcribe.py out/diarization.json --model openai/whisper-large-v3 --out out/large.json
"""
import argparse
from pathlib import Path
import numpy as np
import torch
from transformers import AutoProcessor, GenerationConfig, WhisperForConditionalGeneration
from common import SR, load_audio, load_json, save_json, stamp

MIN_S = 0.3   # shorter clips tend to produce hallucinated text
MAX_S = 28    # Whisper's window is 30 s


def split_long(clip):
    """Cut long clips at the quietest 200 ms within the last 5 s of each window."""
    max_n, win = int(MAX_S * SR), int(0.2 * SR)
    while len(clip) > max_n:
        lo = max_n - int(5 * SR)
        energy = [np.square(clip[i:i + win]).mean() for i in range(lo, max_n - win, win)]
        cut = lo + int(np.argmin(energy)) * win + win // 2
        yield clip[:cut]
        clip = clip[cut:]
    yield clip


def main():
    p = argparse.ArgumentParser()
    p.add_argument("diarization")
    p.add_argument("--model", default="openai/whisper-large-v3")
    p.add_argument("--base", default="openai/whisper-medium",
                   help="generation config source for fine-tunes with an outdated one")
    p.add_argument("--language", default="auto", help="auto, en or ml")
    p.add_argument("--audio", help="override the audio path stored in the JSON")
    p.add_argument("--out", default="out/transcript.json")
    a = p.parse_args()

    data = load_json(a.diarization)
    audio = np.asarray(load_audio(a.audio or data["audio"]))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32

    processor = AutoProcessor.from_pretrained(a.model)
    model = WhisperForConditionalGeneration.from_pretrained(a.model, torch_dtype=dtype).to(device).eval()
    if not hasattr(model.generation_config, "lang_to_id"):
        print(f"Outdated generation config, using the one from {a.base}")
        model.generation_config = GenerationConfig.from_pretrained(a.base)

    gen = {"task": "transcribe"}
    if a.language != "auto":
        gen["language"] = a.language

    def transcribe(clip):
        inputs = processor(clip, sampling_rate=SR, return_tensors="pt")
        features = inputs.input_features.to(device, dtype)
        with torch.no_grad():
            ids = model.generate(features, **gen)
        return processor.batch_decode(ids, skip_special_tokens=True)[0].strip()

    segments = []
    for i, seg in enumerate(data["segments"], 1):
        clip = audio[int(seg["start"] * SR):int(seg["end"] * SR)]
        text = ""
        if len(clip) >= MIN_S * SR:
            text = " ".join(t for t in map(transcribe, split_long(clip)) if t)
        segments.append({**seg, "text": text})
        print(f"[{i}/{len(data['segments'])}] {seg['speaker']}: {text}")

    save_json(a.out, {"model": a.model, "language": a.language, "segments": segments})
    lines = [f"[{stamp(s['start'])}] {s['speaker']}: {s['text']}" for s in segments if s["text"]]
    Path(a.out).with_suffix(".txt").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
