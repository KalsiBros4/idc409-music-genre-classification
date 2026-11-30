"""
clap_features.py
----------------
Semantic music embedding extraction using local cached LAION CLAP
(`laion/clap-htsat-unfused`) for robust multi-genre classification across
vocal, instrumental, vintage, and modern recordings.
"""

from __future__ import annotations

import os
import threading
from typing import List, Sequence

import numpy as np
import torch
from transformers import ClapModel, ClapProcessor

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
HF_CACHE_DIR = os.path.join(PROJECT_ROOT, "models", "hf_cache")
MODEL_ID = "laion/clap-htsat-unfused"
CLAP_DIM = 512

_LOCK = threading.Lock()
_CACHE = {"processor": None, "model": None}


def get_clap_components():
    """Load and cache CLAP processor + model (preferring offline local cache)."""
    with _LOCK:
        if _CACHE["model"] is None:
            os.makedirs(HF_CACHE_DIR, exist_ok=True)
            try:
                proc = ClapProcessor.from_pretrained(MODEL_ID, cache_dir=HF_CACHE_DIR, local_files_only=True)
                mdl = ClapModel.from_pretrained(MODEL_ID, cache_dir=HF_CACHE_DIR, local_files_only=True)
            except Exception:
                proc = ClapProcessor.from_pretrained(MODEL_ID, cache_dir=HF_CACHE_DIR)
                mdl = ClapModel.from_pretrained(MODEL_ID, cache_dir=HF_CACHE_DIR)
            mdl.eval()
            _CACHE["processor"] = proc
            _CACHE["model"] = mdl
        return _CACHE["processor"], _CACHE["model"]


def _split_10s_windows(y: np.ndarray, sr: int = 48000, n_crops: int = 3) -> List[np.ndarray]:
    win = 10 * sr
    y = np.asarray(y, dtype=np.float32)
    if len(y) <= win:
        return [y]
    if n_crops <= 1:
        start = max(0, (len(y) - win) // 2)
        return [y[start : start + win]]
    max_start = len(y) - win
    starts = [int(round(max_start * i / (n_crops - 1))) for i in range(n_crops)]
    return [y[s : s + win] for s in starts]


def _extract_tensor(out) -> torch.Tensor:
    if isinstance(out, torch.Tensor):
        return out
    if hasattr(out, "pooler_output") and out.pooler_output is not None:
        return out.pooler_output
    return out[0]


def extract_clap_embedding(y_48k: np.ndarray, sr: int = 48000, n_crops: int = 3) -> np.ndarray:
    """Compute an L2-normalized 512-dim CLAP audio embedding averaged across up to 3 windows."""
    proc, mdl = get_clap_components()
    windows = _split_10s_windows(y_48k, sr=sr, n_crops=n_crops)
    inputs = proc(audio=windows, sampling_rate=sr, return_tensors="pt", padding=True)
    with torch.no_grad():
        feats = _extract_tensor(mdl.get_audio_features(**inputs))
        feats = feats / feats.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        pooled = feats.mean(dim=0)
        pooled = pooled / pooled.norm().clamp(min=1e-8)
    return pooled.cpu().numpy().astype(np.float32)


def extract_clap_batch(audio_arrays: Sequence[np.ndarray], sr: int = 48000) -> np.ndarray:
    """Batch-extract 512-dim L2-normalized CLAP embeddings for pre-sliced 10s windows."""
    proc, mdl = get_clap_components()
    inputs = proc(audio=[np.asarray(a, dtype=np.float32) for a in audio_arrays], sampling_rate=sr, return_tensors="pt", padding=True)
    with torch.no_grad():
        feats = _extract_tensor(mdl.get_audio_features(**inputs))
        feats = feats / feats.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    return feats.cpu().numpy().astype(np.float32)
