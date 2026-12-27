"""ai_detector.py - AudioGuard Module 2: AI-generated / deepfake voice detection.

Uses a pretrained wav2vec2 audio-classification model from Hugging Face
(Vansh180/deepfake-audio-wav2vec2) to estimate whether an uploaded clip is
real human speech or synthetic / manipulated speech.

Like any classifier, the output is a probabilistic prediction and NOT
proof of an audio's origin.
"""

from functools import lru_cache
from typing import Dict, List

import numpy as np
import soundfile as sf

DEFAULT_MODEL = "Vansh180/deepfake-audio-wav2vec2"
FALLBACK_MODEL = "mo-thecreator/Deepfake-audio-detection"
TARGET_SR = 16_000        # wav2vec2 operating sample rate


def _load_audio(path: str) -> np.ndarray:
    """Read any audio file as mono float32 at its native sample rate."""
    y, sr = sf.read(path, dtype="float32", always_2d=False)
    if y.ndim > 1:
        y = y.mean(axis=1)
    return y, sr


@lru_cache(maxsize=2)
def _pipeline(model_id: str):
    """Load (and cache) the Hugging Face audio-classification pipeline."""
    from transformers import pipeline

    try:
        return pipeline("audio-classification", model=model_id)
    except Exception as exc:                       # pragma: no cover
        if model_id == DEFAULT_MODEL:
            print(f"model {model_id} failed ({exc}); trying fallback ...")
            return pipeline("audio-classification", model=FALLBACK_MODEL)
        raise


def predict(path: str, model_id: str = DEFAULT_MODEL, top_k: int = 2
            ) -> List[Dict[str, float]]:
    """Return the model's label/score predictions for one audio file."""
    y, sr = _load_audio(path)
    pipe = _pipeline(model_id)
    # the pipeline resamples to the model's sampling rate by itself
    results = pipe(y, sampling_rate=sr, top_k=top_k)
    return [
        {"label": r["label"], "score": float(r["score"])}
        for r in (results if isinstance(results, list) else [results])
    ]


def is_ai(path: str, model_id: str = DEFAULT_MODEL) -> Dict:
    """Convenience wrapper: verdict + full ranking for the UI."""
    preds = predict(path, model_id)
    top = preds[0]
    label = top["label"].lower()
    ai_like = any(k in label for k in ("fake", "spoof", "ai", "synth", "generated",
                                       "deepfake", "fraud"))
    return {
        "prediction": top["label"],
        "confidence": top["score"],
        "is_ai": ai_like,
        "scores": preds,
    }


if __name__ == "__main__":                         # quick smoke test
    import sys

    for p in sys.argv[1:]:
        print(p, "->", is_ai(p))
