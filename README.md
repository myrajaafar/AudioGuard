# AudioGuard 🎵

Audio plagiarism detection + AI-generated (deepfake) voice detection —
the audio chapter of the text → image → audio series
(Plagiarism Detector · ImageGuard · **AudioGuard**).

## What it does

**Module 1 — Audio plagiarism.** Compares an uploaded clip against a local
reference library using acoustic fingerprints:

1. every clip is cut into overlapping 2 s windows (1 s hop);
2. each window gets a 256-bit perceptual hash of its log-mel spectrogram
   (64×64 grid → 2D DCT → sign bits vs. median) plus a 50-dim MFCC/chroma
   feature vector;
3. window score = `0.5 · hash similarity + 0.5 · cosine similarity`;
4. segments scoring ≥ threshold (default **0.75**) are flagged, and the
   query's *coverage* = share of its timeline covered by flagged segments
   (overlapping segments merged).

**Module 2 — AI voice detection.** Runs a pretrained wav2vec2
audio-classification model (`Vansh180/deepfake-audio-wav2vec2`, Hugging Face)
on a speech clip and reports the `real` / `fake` probability.

## Layout

```
audioguard/
├── app.py                 # Streamlit UI (both modules)
├── fingerprint.py         # Module 1 core
├── ai_detector.py         # Module 2 (HF pipeline)
├── generate_dataset.py    # builds database/ + test_queries/
├── generate_ai_samples.py # builds ai_test/ (real vs AI speech)
├── evaluate.py            # Module 1 results table (report numbers)
├── evaluate_ai.py         # Module 2 results table (report numbers)
├── database/audio/        # 5 reference clips (6 s each)
├── test_queries/          # 6 queries: offset, noise, quiet, speed, lowpass, unrelated
└── ai_test/               # 4 real (LibriSpeech) + 4 AI (neural TTS) speech clips
```

## Run

```bash
pip install -r requirements.txt
python generate_dataset.py        # regenerate the audio dataset
python generate_ai_samples.py     # regenerate the speech test set (needs network)
streamlit run app.py
```

The first Module 2 run downloads the model weights (~360 MB) from Hugging Face.

## Evaluation (report numbers)

```bash
python evaluate.py      # module 1: 6/6 correct at threshold 0.75
python evaluate_ai.py   # module 2: 7/8 correct
```

## Dataset & ethics

All Module 1 clips are **synthesised programmatically** (numpy/scipy) —
no copyrighted audio is redistributed. The real speech samples are 4
utterances of LibriSpeech dev-clean (CC BY 4.0, see `ai_test/CREDITS.txt`);
the AI samples are neural TTS output generated with gTTS. The deepfake
model's output is a probabilistic prediction, **not proof** of an audio's
origin.
