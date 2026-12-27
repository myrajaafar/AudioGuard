"""fingerprint.py - AudioGuard Module 1: acoustic fingerprints & similarity.

How it works
------------
1. Every clip (reference or query) is cut into overlapping 2 s windows
   (1 s hop) - the audio equivalent of splitting a document into sentences.
2. Each window gets two descriptors:
   * a 256-bit perceptual hash of its log-mel spectrogram
     (64x64 mel grid -> 2D DCT -> 16x16 sign bits vs. median),
     like pHash for images;
   * a 50-dim feature vector (MFCC statistics without c0 + chroma mean),
     which is robust to gain and noise.
3. A query window matches a reference window with a combined score:
   score = W_HASH * (1 - hamming/256) + W_FEAT * cosine(features)
   The best window of each reference clip is kept.
4. A segment is flagged when its best score >= threshold.
"""

import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import librosa
from scipy.fft import dctn
from scipy.ndimage import zoom

# --- configuration ---------------------------------------------------------
SR = 22050
WINDOW_S = 2.0          # segment length (s)
HOP_S = 1.0             # segment hop (s)
N_MELS = 64
GRID = 64               # spectrogram resize target (GRID x GRID)
HASH_SIDE = 16          # 16 x 16 = 256 hash bits
N_MFCC = 20
W_HASH = 0.5            # weight of the hash similarity
W_FEAT = 0.5            # weight of the feature similarity


# --- low level helpers -----------------------------------------------------
def load_audio(path: str, sr: int = SR) -> np.ndarray:
    """Load any audio file as a mono float array at `sr` Hz."""
    y, _ = librosa.load(path, sr=sr, mono=True)
    return y


def _logmel(y: np.ndarray) -> np.ndarray:
    S = librosa.feature.melspectrogram(
        y=y, sr=SR, n_mels=N_MELS, n_fft=2048, hop_length=512
    )
    # ref=np.max normalises the whole clip -> invariant to volume
    return librosa.power_to_db(S, ref=np.max)


def _spectrogram_hash(logmel: np.ndarray) -> np.ndarray:
    """256-bit perceptual hash of a log-mel spectrogram."""
    grid = zoom(logmel, (GRID / logmel.shape[0], GRID / logmel.shape[1]), order=1)
    coeffs = dctn(grid, type=2, norm="ortho")[:HASH_SIDE, :HASH_SIDE]
    return (coeffs > np.median(coeffs)).flatten().astype(np.uint8)


def _feature_vector(y: np.ndarray) -> np.ndarray:
    """L2-normalised MFCC statistics + chroma mean (c0 dropped: gain invariant)."""
    mfcc = librosa.feature.mfcc(y=y, sr=SR, n_mfcc=N_MFCC)
    chroma = librosa.feature.chroma_stft(y=y, sr=SR)
    feats = np.concatenate(
        [mfcc[1:].mean(axis=1), mfcc[1:].std(axis=1), chroma.mean(axis=1)]
    )
    norm = np.linalg.norm(feats)
    return feats / norm if norm else feats


def _segments(y: np.ndarray) -> List[Tuple[float, np.ndarray]]:
    """Split a signal into overlapping windows; always covers the tail."""
    n, h = int(WINDOW_S * SR), int(HOP_S * SR)
    if len(y) < n:
        y = np.pad(y, (0, n - len(y)))
    starts = list(range(0, len(y) - n + 1, h))
    if starts[-1] != len(y) - n:
        starts.append(len(y) - n)
    return [(s / SR, y[s:s + n]) for s in starts]


# --- public API ------------------------------------------------------------
@dataclass
class WindowFP:
    start: float
    hash: np.ndarray
    feat: np.ndarray


@dataclass
class ClipFP:
    name: str
    path: str
    duration: float
    windows: List[WindowFP]


@dataclass
class SegmentResult:
    index: int
    start: float
    end: float
    match: str            # best matching reference clip
    score: float          # 0..1
    match_at: float       # offset inside the reference clip
    flagged: bool


@dataclass
class QueryResult:
    query: str
    duration: float
    segments: List[SegmentResult]
    per_clip: Dict[str, float]          # best score reached per reference clip
    coverage: float                     # share of flagged duration
    best_match: str
    best_score: float
    threshold: float

    @property
    def flagged_count(self) -> int:
        return sum(s.flagged for s in self.segments)


def fingerprint_clip(path: str) -> ClipFP:
    """Pre-compute the fingerprints of a reference clip."""
    y = load_audio(path)
    wins = [
        WindowFP(t, _spectrogram_hash(_logmel(seg)), _feature_vector(seg))
        for t, seg in _segments(y)
    ]
    return ClipFP(os.path.basename(path), path, len(y) / SR, wins)


def build_database(db_dir: str) -> List[ClipFP]:
    files = sorted(
        os.path.join(db_dir, f)
        for f in os.listdir(db_dir)
        if f.lower().endswith((".wav", ".mp3", ".flac", ".ogg", ".m4a"))
    )
    if not files:
        raise FileNotFoundError(f"no audio files found in {db_dir}")
    return [fingerprint_clip(p) for p in files]


def _score(a: WindowFP, b: WindowFP) -> Tuple[float, float]:
    """Combined similarity of two windows -> (score, window offset in b)."""
    hamming = int(np.count_nonzero(a.hash != b.hash))
    hash_sim = 1.0 - hamming / a.hash.size
    feat_sim = float(np.dot(a.feat, b.feat))
    return W_HASH * hash_sim + W_FEAT * feat_sim, b.start


def analyze_query(
    query_path: str, db: List[ClipFP], threshold: float = 0.75
) -> QueryResult:
    """Compare a query clip against the reference database."""
    y = load_audio(query_path)
    duration = len(y) / SR
    per_clip = {c.name: 0.0 for c in db}
    segments: List[SegmentResult] = []

    for i, (t0, seg_y) in enumerate(_segments(y)):
        seg = WindowFP(
            t0, _spectrogram_hash(_logmel(seg_y)), _feature_vector(seg_y)
        )
        best_name, best_score, best_at = None, -1.0, 0.0
        for clip in db:
            score, at = max(_score(seg, w) for w in clip.windows)
            per_clip[clip.name] = max(per_clip[clip.name], score)
            if score > best_score:
                best_name, best_score, best_at = clip.name, score, at
        segments.append(
            SegmentResult(
                index=i,
                start=t0,
                end=min(t0 + WINDOW_S, duration),
                match=best_name,
                score=best_score,
                match_at=best_at,
                flagged=best_score >= threshold,
            )
        )

    # coverage = share of the query's timeline covered by a flagged segment
    # (overlapping segments are merged, never counted twice)
    mask = np.zeros(int(np.ceil(duration * SR)), dtype=bool)
    for s in segments:
        if s.flagged:
            mask[int(s.start * SR):min(int(s.end * SR), mask.size)] = True
    coverage = float(mask.mean()) if mask.size else 0.0
    overall = max(per_clip, key=per_clip.get)
    return QueryResult(
        query=os.path.basename(query_path),
        duration=duration,
        segments=segments,
        per_clip=per_clip,
        coverage=coverage,
        best_match=overall,
        best_score=per_clip[overall],
        threshold=threshold,
    )
