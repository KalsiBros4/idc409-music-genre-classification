"""
audio_features.py
-----------------
Audio loading, 57-feature GTZAN extraction, and visual/musical clip metadata
for Genre Lens.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from typing import Any, Dict, List, Tuple

import librosa
import numpy as np
import soundfile as sf

FEATURE_COLS: List[str] = [
    "chroma_stft_mean",
    "chroma_stft_var",
    "rms_mean",
    "rms_var",
    "spectral_centroid_mean",
    "spectral_centroid_var",
    "spectral_bandwidth_mean",
    "spectral_bandwidth_var",
    "rolloff_mean",
    "rolloff_var",
    "zero_crossing_rate_mean",
    "zero_crossing_rate_var",
    "harmony_mean",
    "harmony_var",
    "perceptr_mean",
    "perceptr_var",
    "tempo",
] + [
    col
    for k in range(1, 21)
    for col in (f"mfcc{k}_mean", f"mfcc{k}_var")
]

_PITCH_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
_MAJOR_PROFILE = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
_MINOR_PROFILE = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])


def find_ffmpeg_executable() -> str | None:
    """Locate ffmpeg from PATH or imageio-ffmpeg if installed."""
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg  # type: ignore

        exe = imageio_ffmpeg.get_ffmpeg_exe()
        if exe and os.path.exists(exe):
            return exe
    except Exception:
        pass
    return None


def _decode_with_ffmpeg(path: str, sr: int) -> Tuple[np.ndarray, int]:
    ffmpeg_exe = find_ffmpeg_executable()
    if not ffmpeg_exe:
        raise RuntimeError(
            "Unable to decode audio file; neither soundfile/audioread nor ffmpeg could open it."
        )
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp_wav = tmp.name
    try:
        cmd = [
            ffmpeg_exe,
            "-y",
            "-v",
            "error",
            "-i",
            path,
            "-ac",
            "1",
            "-ar",
            str(sr),
            tmp_wav,
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"ffmpeg failed to decode '{os.path.basename(path)}': {proc.stderr.strip()}")
        y, loaded_sr = sf.read(tmp_wav, dtype="float32", always_2d=False)
        if y.ndim > 1:
            y = np.mean(y, axis=1)
        return np.asarray(y, dtype=np.float32), int(loaded_sr)
    finally:
        if os.path.exists(tmp_wav):
            os.remove(tmp_wav)


def load_audio_clip(
    path: str,
    sr: int = 22050,
    max_duration: float | None = 30.0,
) -> Tuple[np.ndarray, int, float]:
    """
    Load an audio file as mono float32 at *sr*.

    If *max_duration* is set and the clip is longer than *max_duration*,
    extract the centered *max_duration* window for representative analysis.
    Returns (samples, sample_rate, full_duration_sec).
    """
    full_duration: float | None = None
    offset = 0.0
    try:
        info = sf.info(path)
        if getattr(info, "duration", 0.0) and info.duration > 0.0:
            full_duration = float(info.duration)
            if max_duration is not None and full_duration > max_duration:
                offset = max(0.0, (full_duration - max_duration) / 2.0)
    except Exception:
        full_duration = None

    try:
        if max_duration is not None and full_duration is not None and full_duration > max_duration:
            y, loaded_sr = librosa.load(path, sr=sr, mono=True, offset=offset, duration=max_duration)
        else:
            y, loaded_sr = librosa.load(path, sr=sr, mono=True)
    except Exception:
        y, loaded_sr = _decode_with_ffmpeg(path, sr=sr)

    y = np.asarray(y, dtype=np.float32)
    if y.size == 0:
        raise ValueError("Audio clip contains no samples.")

    if full_duration is None:
        full_duration = float(len(y) / loaded_sr)
    if max_duration is not None and len(y) > int(round(max_duration * loaded_sr)):
        target_len = int(round(max_duration * loaded_sr))
        start = max(0, (len(y) - target_len) // 2)
        y = y[start : start + target_len]

    return y, int(loaded_sr), full_duration


def extract_gtzan_57(y: np.ndarray, sr: int = 22050) -> Dict[str, float]:
    """Extract the 57 numerical GTZAN features from a mono audio signal."""
    y = np.asarray(y, dtype=np.float32)
    cur_rms = float(np.sqrt(np.mean(np.square(y))))
    if cur_rms > 1e-6:
        peak = max(float(np.max(np.abs(y))), 1e-6)
        scale = min(0.12 / cur_rms, 0.99 / peak)
        y = y * np.float32(scale)
    chroma = librosa.feature.chroma_stft(y=y, sr=sr)
    rms = librosa.feature.rms(y=y)
    cent = librosa.feature.spectral_centroid(y=y, sr=sr)
    bw = librosa.feature.spectral_bandwidth(y=y, sr=sr)
    rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)
    zcr = librosa.feature.zero_crossing_rate(y=y)
    y_harm, y_perc = librosa.effects.hpss(y)
    tempo_val, _ = librosa.beat.beat_track(y=y, sr=sr)
    tempo_scalar = float(np.asarray(tempo_val).reshape(-1)[0])
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20)

    feats: Dict[str, float] = {
        "chroma_stft_mean": float(np.mean(chroma)),
        "chroma_stft_var": float(np.var(chroma)),
        "rms_mean": float(np.mean(rms)),
        "rms_var": float(np.var(rms)),
        "spectral_centroid_mean": float(np.mean(cent)),
        "spectral_centroid_var": float(np.var(cent)),
        "spectral_bandwidth_mean": float(np.mean(bw)),
        "spectral_bandwidth_var": float(np.var(bw)),
        "rolloff_mean": float(np.mean(rolloff)),
        "rolloff_var": float(np.var(rolloff)),
        "zero_crossing_rate_mean": float(np.mean(zcr)),
        "zero_crossing_rate_var": float(np.var(zcr)),
        "harmony_mean": float(np.mean(y_harm)),
        "harmony_var": float(np.var(y_harm)),
        "perceptr_mean": float(np.mean(y_perc)),
        "perceptr_var": float(np.var(y_perc)),
        "tempo": tempo_scalar,
    }
    for idx in range(20):
        feats[f"mfcc{idx + 1}_mean"] = float(np.mean(mfcc[idx]))
        feats[f"mfcc{idx + 1}_var"] = float(np.var(mfcc[idx]))

    return feats


def _estimate_key(chroma_means: np.ndarray) -> str:
    if float(np.std(chroma_means)) < 1e-8:
        return "Unknown"
    best_score = -2.0
    best_label = "C Major"
    for shift, name in enumerate(_PITCH_NAMES):
        maj_corr = float(np.corrcoef(chroma_means, np.roll(_MAJOR_PROFILE, shift))[0, 1])
        min_corr = float(np.corrcoef(chroma_means, np.roll(_MINOR_PROFILE, shift))[0, 1])
        if maj_corr > best_score:
            best_score = maj_corr
            best_label = f"{name} Major"
        if min_corr > best_score:
            best_score = min_corr
            best_label = f"{name} Minor"
    return best_label


def extract_features_and_visuals(path: str) -> Dict[str, Any]:
    """Extract 57 GTZAN features plus clip info, pitch classes, waveform, and mel spectrogram."""
    y, sr, full_duration = load_audio_clip(path, sr=22050, max_duration=30.0)
    feats = extract_gtzan_57(y, sr=sr)

    chroma = librosa.feature.chroma_stft(y=y, sr=sr)
    chroma_means = np.mean(chroma, axis=1)
    y_harm, y_perc = librosa.effects.hpss(y)
    harm_energy = float(np.sum(y_harm ** 2))
    perc_energy = float(np.sum(y_perc ** 2))
    total_hp = harm_energy + perc_energy
    percussive_pct = round(100.0 * perc_energy / total_hp, 1) if total_hp > 1e-12 else 0.0

    rms = librosa.feature.rms(y=y)[0]
    rms_mean = max(float(np.mean(rms)), 1e-9)
    loudness_dbfs = round(20.0 * float(np.log10(rms_mean)), 1)
    p95 = max(float(np.percentile(rms, 95)), 1e-9)
    p10 = max(float(np.percentile(rms, 10)), 1e-9)
    dynamic_range_db = round(20.0 * float(np.log10(p95 / p10)), 1)

    # Downsampled waveform envelope for UI
    n_bins = 160
    chunks = np.array_split(np.abs(y), n_bins)
    waveform = [round(float(np.max(c)) if c.size else 0.0, 4) for c in chunks]

    # Compact mel spectrogram (40 bands x <= 80 frames) in dB
    mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=40, fmax=8000)
    mel_db = librosa.power_to_db(mel, ref=np.max)
    step = max(1, mel_db.shape[1] // 80)
    mel_small = mel_db[:, ::step][:, :80]

    clip_info = {
        "duration_sec": round(full_duration, 2),
        "analyzed_window_sec": round(len(y) / sr, 2),
        "sample_rate": sr,
        "tempo_bpm": round(feats["tempo"], 1),
        "estimated_key": _estimate_key(chroma_means),
        "loudness_dbfs": loudness_dbfs,
        "dynamic_range_db": dynamic_range_db,
        "brightness_hz": round(feats["spectral_centroid_mean"], 1),
        "percussive_share_pct": percussive_pct,
        "pitch_classes": [
            {"note": name, "value": round(float(val), 4)}
            for name, val in zip(_PITCH_NAMES, chroma_means)
        ],
        "waveform": waveform,
        "mel_spectrogram": np.round(mel_small, 1).tolist(),
    }

    return {"features": feats, "clip_info": clip_info}

