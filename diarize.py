"""Module 1: VAD (Silero) + diarization (pyannote Community-1).
python diarize.py test.wav --speakers 3
"""
import argparse, os
from pathlib import Path
import torch
from pyannote.audio import Pipeline
from silero_vad import load_silero_vad, get_speech_timestamps
from common import SR, load_audio, save_json

def merge_turns(turns, max_gap, max_len):
    merged = []
    for t in turns:
        last = merged[-1] if merged else None
        if (last and last["speaker"] == t["speaker"]
                and t["start"] - last["end"] <= max_gap
                and t["end"] - last["start"] <= max_len):
            last["end"] = t["end"]
        else:
            merged.append(dict(t))
    return merged

def main():
    p = argparse.ArgumentParser()
    p.add_argument("audio")
    p.add_argument("--out", default="out/diarization.json")
    p.add_argument("--speakers", type=int, help="exact speaker count, if known")
    p.add_argument("--vad-threshold", type=float, default=0.4)
    p.add_argument("--no-vad", action="store_true", help="compare results without VAD filtering")
    a = p.parse_args()

    wav = torch.from_numpy(load_audio(a.audio))
    speech = get_speech_timestamps(wav, load_silero_vad(), sampling_rate=SR,
                                   threshold=a.vad_threshold, speech_pad_ms=200,
                                   return_seconds=True)

    pipe = Pipeline.from_pretrained("pyannote/speaker-diarization-community-1",
                                    token=os.environ["HF_TOKEN"])
    pipe.to(torch.device("cuda" if torch.cuda.is_available() else "cpu"))
    kwargs = {"num_speakers": a.speakers} if a.speakers else {}
    result = pipe({"waveform": wav.unsqueeze(0), "sample_rate": SR}, **kwargs)

    turns = [{"start": s.start, "end": s.end, "speaker": spk}
             for s, _, spk in result.exclusive_speaker_diarization.itertracks(yield_label=True)]

    if not a.no_vad:  # keep only the parts of each turn that VAD also marks as speech
        turns = [{"start": max(t["start"], v["start"]), "end": min(t["end"], v["end"]),
                  "speaker": t["speaker"]}
                 for t in turns for v in speech
                 if min(t["end"], v["end"]) > max(t["start"], v["start"])]
        turns.sort(key=lambda t: t["start"])

    segments = merge_turns(turns, max_gap=1.0, max_len=28.0)
    segments = [s for s in segments if s["end"] - s["start"] >= 0.3]
    for s in segments:
        s["start"], s["end"] = round(s["start"], 2), round(s["end"], 2)

    save_json(a.out, {"audio": str(Path(a.audio).resolve()), "vad": speech, "segments": segments})
    print(f"{len(segments)} segments, {len({s['speaker'] for s in segments})} speakers -> {a.out}")

if __name__ == "__main__":
    main()
