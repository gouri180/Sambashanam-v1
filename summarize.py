"""Module 3: summarize a transcript with a local LLM served by Ollama.
python summarize.py out/transcript.txt --type casual
"""
import argparse, json, urllib.request
from pathlib import Path

PROMPTS = {
    "meeting": "Give: overview, key points, decisions, action items with owners.",
    "casual": "Give: overview, topics discussed, plans made, memorable moments.",
}
RULES = ("The transcript may mix English, Malayalam and Manglish and may contain "
         "recognition errors. Use only what it says. Do not invent names, facts or "
         "decisions. Keep speaker labels and timestamps. Write in English.")

def ask(model, system, user):
    body = {"model": model, "stream": False, "think": False,
            "options": {"temperature": 0.2, "num_ctx": 16384},
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": user}]}
    req = urllib.request.Request("http://localhost:11434/api/chat",
                                 json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=900) as r:
        return json.load(r)["message"]["content"].strip()

def chunks(text, limit=6000):
    buf = ""
    for line in text.splitlines(keepends=True):
        if buf and len(buf) + len(line) > limit:
            yield buf
            buf = ""
        buf += line
    if buf:
        yield buf

def main():
    p = argparse.ArgumentParser()
    p.add_argument("transcript")
    p.add_argument("--model", default="qwen3:8b")
    p.add_argument("--type", choices=PROMPTS, default="casual")
    p.add_argument("--out", default="out/summary.md")
    a = p.parse_args()

    parts = list(chunks(Path(a.transcript).read_text(encoding="utf-8")))
    if not parts:
        raise SystemExit("Transcript is empty")
    if len(parts) > 1:
        notes = [ask(a.model, RULES, "Take detailed notes on this part:\n\n" + c) for c in parts]
        source = "\n\n".join(notes)
    else:
        source = parts[0]
    summary = ask(a.model, RULES + " " + PROMPTS[a.type], source)

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(summary, encoding="utf-8")
    print(summary)

if __name__ == "__main__":
    main()
