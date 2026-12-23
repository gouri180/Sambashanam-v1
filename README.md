# Setup
1. Install ffmpeg and Ollama.
2. `pip install -r requirements.txt`
3. Accept the terms for pyannote/speaker-diarization-community-1 on Hugging Face, then `export HF_TOKEN=...`
4. `ollama pull qwen3:8b`

# Run, checking each output before the next step
    python diarize.py test.wav --speakers 3
    python transcribe.py out/diarization.json --model openai/whisper-large-v3 --out out/large.json
    python transcribe.py out/diarization.json --model jona276/whisper-small-manglish --out out/manglish.json
    python summarize.py out/large.txt --type casual

You can hand-edit out/*.txt before summarizing, to separate ASR errors from LLM errors.
If a fine-tuned model rejects the language setting, leave --language as auto.
IndicConformer is not a Whisper model, so it needs its own script.
