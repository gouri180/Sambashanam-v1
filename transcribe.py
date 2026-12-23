"""Module 2: transcribe each speaker segment with any Whisper-type model.
python transcribe.py out/diarization.json --model openai/whisper-large-v3 --out out/large.json
"""
import argparse
from pathlib import Path
import torch
from transformers import AutoProcessor, WhisperForConditionalGeneration
from common import SR, load_audio, load_json, save_json, stamp

def main():
    p = argparse.ArgumentParser()
    p.add_argument("diarization")
    p.add_argument("--model", default="openai/whisper-large-v3")
    p.add_argument("--language", default="auto", help="auto, en or ml")
    p.add_argument("--audio", help="override the audio path stored in the JSON")
    p.add_argument("--out", default="out/transcript.json")
    a = p.parse_args()

    data = load_json(a.diarization)
    audio = load_audio(a.audio or data["audio"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32

    processor = AutoProcessor.from_pretrained(a.model)
    model = WhisperForConditionalGeneration.from_pretrained(a.model, torch_dtype=dtype).to(device).eval()

    gen = {"task": "transcribe"}
    if a.language != "auto":
        gen["language"] = a.language

    segments = []
    for i, seg in enumerate(data["segments"], 1):
        clip = audio[int(seg["start"] * SR):int(seg["end"] * SR)]
        inputs = processor(clip, sampling_rate=SR, return_tensors="pt")
        features = inputs.input_features.to(device, dtype)
        with torch.no_grad():
            ids = model.generate(features, **gen)
        text = processor.batch_decode(ids, skip_special_tokens=True)[0].strip()
        segments.append({**seg, "text": text})
        print(f"[{i}/{len(data['segments'])}] {seg['speaker']}: {text}")

    save_json(a.out, {"model": a.model, "language": a.language, "segments": segments})
    lines = [f"[{stamp(s['start'])}] {s['speaker']}: {s['text']}" for s in segments if s["text"]]
    Path(a.out).with_suffix(".txt").write_text("\n".join(lines), encoding="utf-8")

if __name__ == "__main__":
    main()
