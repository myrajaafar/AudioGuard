"""generate_dataset.py

Builds AudioGuard's local audio corpus (same spirit as ImageGuard's
generate_dataset.py):

Part 1 - audio plagiarism dataset
  * 5 original clips  -> database/audio/
  * 5 modified copies -> test_queries/   (one transformation each)
  * 1 unrelated clip  -> test_queries/   (must NOT be flagged)

Part 2 - real vs AI-generated speech samples for the deepfake module
  are produced by generate_ai_samples.py

Run:  python generate_dataset.py
"""

import json
import os

import numpy as np
import soundfile as sf
from scipy.signal import butter, lfilter

SR = 22050
BASE = os.path.dirname(os.path.abspath(__file__))
DB_DIR = os.path.join(BASE, "database", "audio")
QRY_DIR = os.path.join(BASE, "test_queries")

rng = np.random.default_rng(42)


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def save(path, y, sr=SR):
    """Normalize to 90 % of full scale and write a mono WAV."""
    y = np.asarray(y, dtype=np.float64)
    peak = np.max(np.abs(y)) or 1.0
    y = (0.9 * y / peak).astype(np.float32)
    sf.write(path, y, sr)
    print(f"  saved {os.path.basename(path)}  ({len(y) / sr:.1f} s)")


def tone(freq, dur, sr=SR, harmonics=(1.0, 0.5, 0.25)):
    """A harmonic tone with a short attack / decay envelope."""
    n = int(dur * sr)
    t = np.arange(n) / sr
    y = np.zeros(n)
    for k, amp in enumerate(harmonics, start=1):
        y += amp * np.sin(2 * np.pi * freq * k * t)
    env = np.ones(n)
    a, d = max(int(0.01 * sr), 1), max(int(0.05 * sr), 1)
    env[:a] = np.linspace(0, 1, a)
    env[-d:] = np.linspace(1, 0, d)
    return y * env


def lowpass(y, cutoff, sr=SR, order=4):
    b, a = butter(order, cutoff / (sr / 2), btype="low")
    return lfilter(b, a, y)


def add_noise(y, snr_db=10.0):
    sig_p = np.mean(np.square(y))
    noise_p = sig_p / 10 ** (snr_db / 10)
    return y + rng.standard_normal(len(y)) * np.sqrt(noise_p)


# --------------------------------------------------------------------------
# the five originals
# --------------------------------------------------------------------------
def make_melody():
    """A short diatonic melody played with a soft synth timbre."""
    scale = [261.63, 293.66, 329.63, 349.23, 392.00, 440.00, 493.88, 523.25]
    pattern = [0, 2, 4, 5, 4, 2, 0, 3, 5, 7, 5, 3, 1, 4, 6, 4]
    return np.concatenate([tone(scale[i], 0.375) for i in pattern])


def make_rhythm():
    """A kick + hi-hat percussion loop."""
    dur = 6.0
    n = int(dur * SR)
    y = np.zeros(n)
    # kick: pitch-dropping sine burst on every beat
    for beat in np.arange(0.0, dur, 0.5):
        i = int(beat * SR)
        L = int(0.15 * SR)
        t = np.arange(L) / SR
        f = 120 * np.exp(-t * 8) + 40
        y[i:i + L] += np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 18)
    # hi-hat: short noise burst on every off-beat
    for beat in np.arange(0.25, dur, 0.5):
        i = int(beat * SR)
        L = int(0.05 * SR)
        y[i:i + L] += (
            rng.standard_normal(L) * np.exp(-np.arange(L) / (0.01 * SR)) * 0.5
        )
    return y


def make_chords():
    """A four-chord progression, one chord per 1.5 s."""
    prog = [
        [261.63, 329.63, 392.00],   # C major
        [220.00, 277.18, 329.63],   # A minor
        [174.61, 220.00, 261.63],   # F major
        [196.00, 246.94, 293.66],   # G major
    ]
    return np.concatenate(
        [sum(tone(f, 1.5, harmonics=(1.0, 0.3, 0.1)) for f in chord)
         for chord in prog]
    )


def make_chirps():
    """A sequence of rising frequency sweeps ('radar' like)."""
    parts = []
    for i in range(12):
        n = int(0.4 * SR)
        f0 = 800 + (i % 4) * 400
        f = np.linspace(f0, f0 + 1200, n)
        y = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.hanning(n)
        parts += [y, np.zeros(int(0.1 * SR))]
    return np.concatenate(parts)


def make_bass():
    """A low-frequency bass groove (odd harmonics for a hollow timbre)."""
    seq = [82.41, 82.41, 98.00, 82.41, 73.42, 73.42, 110.00, 98.00]
    return np.concatenate(
        [tone(f, 0.75, harmonics=(1.0, 0.6, 0.3, 0.15)) for f in seq]
    )


def make_voiced():
    """Unrelated content: a speech-like voiced signal (glottal source +
    formant shaping + pitch glide + syllabic pauses) - nothing in the
    reference database sounds like it."""
    n = int(6.0 * SR)
    t = np.arange(n) / SR
    # pitch contour (a speaker's intonation) with jitter
    f0 = 115 + 35 * np.sin(2 * np.pi * 0.6 * t) + rng.standard_normal(n) * 1.5
    phase = 2 * np.pi * np.cumsum(f0) / SR

    def formant_gain(freq):
        """Spectral envelope with three formants (F1/F2/F3)."""
        return sum(
            np.exp(-((freq - fc) ** 2) / (2 * bw ** 2))
            for fc, bw in ((700, 250), (1220, 200), (2600, 350))
        )

    y = np.zeros(n)
    for k in range(1, 60):                      # harmonic stack
        y += (1.0 / k) * formant_gain(k * f0) * np.sin(k * phase)
    # syllabic envelope with pauses, plus a longer mid-sentence break
    env = np.clip(np.sin(2 * np.pi * 1.1 * t) * 1.6, 0.05, 1.0)
    env[int(3.0 * SR):int(3.5 * SR)] = 0.03
    return y * env


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------
def main():
    os.makedirs(DB_DIR, exist_ok=True)
    os.makedirs(QRY_DIR, exist_ok=True)

    print("[1/2] generating the 5 original reference clips ...")
    originals = {
        "ref_01_melody.wav": make_melody(),
        "ref_02_rhythm.wav": make_rhythm(),
        "ref_03_chords.wav": make_chords(),
        "ref_04_chirps.wav": make_chirps(),
        "ref_05_bass.wav": make_bass(),
    }
    for name, y in originals.items():
        save(os.path.join(DB_DIR, name), y)

    print("[2/2] generating the 6 test queries ...")
    melody, rhythm, chords, chirps, bass = (
        originals["ref_01_melody.wav"],
        originals["ref_02_rhythm.wav"],
        originals["ref_03_chords.wav"],
        originals["ref_04_chirps.wav"],
        originals["ref_05_bass.wav"],
    )

    queries = {
        # name: (audio, source file in the database, transformation)
        "query_01_offset.wav": (
            melody[int(1.5 * SR):], "ref_01_melody.wav", "time offset (+1.5 s)"),
        "query_02_noise.wav": (
            add_noise(rhythm, snr_db=10), "ref_02_rhythm.wav",
            "added white noise (SNR 10 dB)"),
        "query_03_quiet.wav": (
            chords * 0.25, "ref_03_chords.wav", "volume reduced (x0.25)"),
        "query_04_speed.wav": (
            np.interp(
                np.arange(int(len(chirps) / 1.15)),
                np.arange(len(chirps)),
                chirps,
            ),
            "ref_04_chirps.wav", "playback speed x1.15"),
        "query_05_lowpass.wav": (
            lowpass(bass, cutoff=400), "ref_05_bass.wav",
            "low-pass filter (400 Hz)"),
        "query_06_unrelated.wav": (
            make_voiced(), None,
            "unrelated content: speech-like voiced signal"),
    }

    manifest = {}
    for name, (y, source, transform) in queries.items():
        save(os.path.join(QRY_DIR, name), y)
        manifest[name] = {"source": source, "transformation": transform}

    with open(os.path.join(QRY_DIR, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(f"  wrote manifest.json ({len(manifest)} queries)")
    print("done.")


if __name__ == "__main__":
    main()
