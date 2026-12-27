"""generate_ai_samples.py - builds the real vs AI speech test set for Module 2.

  * ai_test/real/ : 4 clips of genuine human speech, 4 different speakers
                    (LibriSpeech dev-clean, CC BY 4.0, fetched through the
                    Hugging Face datasets-server HTTP API - no local
                    `datasets`/pyarrow needed)
  * ai_test/ai/   : 4 clips synthesised with a commercial neural text-to-
                    speech system (Google Translate TTS through gTTS)

Run:  python generate_ai_samples.py
"""

import io
import json
import os
import urllib.request

import numpy as np
import soundfile as sf

BASE = os.path.dirname(os.path.abspath(__file__))
REAL_DIR = os.path.join(BASE, "ai_test", "real")
AI_DIR = os.path.join(BASE, "ai_test", "ai")

# offsets into LibriSpeech validation -> 4 different speakers
# (the validation split holds ~2700 utterances)
REAL_OFFSETS = [0, 700, 1400, 2100]
MAX_SECONDS = 6.0

TEXTS = [
    "The weather forecast predicts light rain this afternoon across the "
    "northern coast.",
    "Our team will present the final results of the project next Monday "
    "morning.",
    "Please remember to save your work before closing the application "
    "window.",
    "The library opens at nine o'clock and closes at six every weekday "
    "evening.",
]


def _normalise(y):
    y = np.asarray(y, dtype=np.float32)
    peak = np.max(np.abs(y)) or 1.0
    return 0.9 * y / peak


def _hf_rows(dataset: str, config: str, split: str, offset: int,
             length: int = 1):
    url = ("https://datasets-server.huggingface.co/rows"
           f"?dataset={dataset}&config={config}&split={split}"
           f"&offset={offset}&length={length}")
    with urllib.request.urlopen(url, timeout=60) as r:
        return json.load(r)["rows"]


def _fetch_rows(offset: int, length: int = 1):
    return _hf_rows("openslr/librispeech_asr", "clean", "validation",
                    offset, length)


def generate_real():
    """Download 4 real utterances from 4 different LibriSpeech speakers."""
    print("[1/2] real human speech (LibriSpeech dev-clean) ...")
    credits = []
    for i, offset in enumerate(REAL_OFFSETS):
        row = _fetch_rows(offset)[0]["row"]
        src = row["audio"][0]["src"]
        with urllib.request.urlopen(src, timeout=60) as r:
            data = r.read()
        y, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=False)
        y = y[: int(MAX_SECONDS * sr)]
        path = os.path.join(REAL_DIR, f"real_{i + 1:02d}.wav")
        sf.write(path, _normalise(y), sr)
        print(f"  saved {os.path.basename(path)}  ({len(y) / sr:.1f} s, "
              f"speaker {row['speaker_id']})")
        credits.append(f"real_{i + 1:02d}.wav | LibriSpeech dev-clean | "
                       f"speaker {row['speaker_id']} | {row['id']}\n"
                       f"    text: {row['text']}\n")
    with open(os.path.join(BASE, "ai_test", "CREDITS.txt"), "w",
              encoding="utf-8") as f:
        f.write("Real speech samples - LibriSpeech dev-clean (CC BY 4.0)\n"
                "https://www.openslr.org/12\n"
                "fetched via https://huggingface.co/datasets/openslr/librispeech_asr\n\n"
                + "".join(credits))
    print("  wrote ai_test/CREDITS.txt")


def generate_ai():
    """N sentences spoken by a commercial neural TTS (Google Translate)."""
    from gtts import gTTS

    print("[2/2] AI-generated speech (Google neural TTS via gTTS) ...")
    for i, text in enumerate(TEXTS):
        buf = io.BytesIO()
        gTTS(text, lang="en").write_to_fp(buf)
        buf.seek(0)
        y, sr = sf.read(buf, dtype="float32", always_2d=False)
        path = os.path.join(AI_DIR, f"ai_{i + 1:02d}.wav")
        sf.write(path, _normalise(y), sr)
        print(f"  saved {os.path.basename(path)}  ({len(y) / sr:.1f} s)")
    with open(os.path.join(BASE, "ai_test", "CREDITS.txt"), "a",
              encoding="utf-8") as f:
        f.write("\nAI-generated speech samples - Google Translate neural TTS\n"
                "generated with the gTTS library (https://gtts.readthedocs.io)\n")
    print("  appended ai_test/CREDITS.txt")


def main():
    os.makedirs(REAL_DIR, exist_ok=True)
    os.makedirs(AI_DIR, exist_ok=True)
    generate_real()
    generate_ai()
    print("done.")


if __name__ == "__main__":
    main()
