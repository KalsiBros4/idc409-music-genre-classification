"""
genre_explainer.py
------------------
Genre profile statistics, multi-model inference, out-of-distribution checks,
musical trait explanations, and cosine-similarity track recommendations.
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

_FEATURE_GROUPS: List[Tuple[str, List[Tuple[str, str]]]] = [
    ("Rhythm", [("tempo", "Tempo (BPM)"), ("perceptr_var", "Percussive dynamics")]),
    (
        "Brightness",
        [
            ("spectral_centroid_mean", "Spectral centroid (Hz)"),
            ("spectral_bandwidth_mean", "Spectral bandwidth (Hz)"),
            ("rolloff_mean", "Spectral rolloff (Hz)"),
            ("zero_crossing_rate_mean", "Zero-crossing rate"),
        ],
    ),
    ("Loudness", [("rms_mean", "RMS loudness"), ("rms_var", "Loudness variance")]),
    ("Harmony", [("chroma_stft_mean", "Chroma energy"), ("harmony_var", "Harmonic variance")]),
    (
        "Timbre",
        [
            ("mfcc1_mean", "MFCC 1 (overall timbre)"),
            ("mfcc2_mean", "MFCC 2 (spectral slope)"),
            ("mfcc3_mean", "MFCC 3 (timbre shape)"),
            ("mfcc4_mean", "MFCC 4 (timbre detail)"),
        ],
    ),
]


def compute_genre_profiles(
    df: pd.DataFrame, feature_cols: List[str]
) -> Dict[str, Dict[str, Dict[str, float]]]:
    """Compute per-genre mean and standard deviation for every feature column."""
    profiles: Dict[str, Dict[str, Dict[str, float]]] = {}
    for genre, group in df.groupby("label"):
        g_stats: Dict[str, Dict[str, float]] = {}
        for col in feature_cols:
            vals = group[col].astype(float).values
            g_stats[col] = {
                "mean": float(np.mean(vals)),
                "std": float(max(np.std(vals, ddof=1) if len(vals) > 1 else 0.0, 1e-6)),
            }
        profiles[str(genre)] = g_stats
    return profiles


def _sorted_prob_pairs(classes: List[str], probs: np.ndarray) -> List[Dict[str, Any]]:
    pairs = sorted(
        ((str(cls), float(prob)) for cls, prob in zip(classes, probs)),
        key=lambda item: item[1],
        reverse=True,
    )
    return [{"genre": cls, "probability": round(prob * 100.0, 2)} for cls, prob in pairs]


def _sorted_probs(model: Any, classes: List[str], X_clip: np.ndarray) -> List[Dict[str, Any]]:
    probs = model.predict_proba(X_clip)[0]
    model_classes = list(getattr(model, "classes_", classes))
    return _sorted_prob_pairs(model_classes, probs)


def analyze_clip_with_bundle(
    features: Dict[str, float],
    bundle: Dict[str, Any],
    clap_embedding: np.ndarray | None = None,
) -> Dict[str, Any]:
    """Run prediction, model comparison, trait explanation, and closest-track lookup."""
    feature_cols: List[str] = bundle["feature_cols"]
    classes: List[str] = bundle["classes"]
    primary_model = bundle["primary_model"]
    primary_name: str = bundle.get("primary_model_name", "SVM (RBF)")
    extra_models: Dict[str, Any] = bundle.get("extra_models", {})

    X_clip = np.array([[float(features[c]) for c in feature_cols]], dtype=float)
    use_clap = bool(bundle.get("clap_enabled")) and clap_embedding is not None

    model_votes: List[Dict[str, Any]] = []
    if use_clap:
        c_classes: List[str] = bundle["clap_classes"]
        c_ens = bundle["clap_ensemble"]
        c_bank: Dict[str, np.ndarray] = bundle["clap_prompt_bank"]
        w_sup = float(bundle.get("clap_weight_sup", 0.50))
        temp = float(bundle.get("clap_temp", 25.0))
        emb_2d = np.asarray(clap_embedding, dtype=np.float32).reshape(1, -1)

        p_sup = c_ens.predict_proba(emb_2d)[0]
        zs_logits = np.array([float(np.max(emb_2d @ c_bank[c].T)) for c in c_classes]) * temp
        zs_exp = np.exp(zs_logits - np.max(zs_logits))
        p_zs = zs_exp / np.sum(zs_exp)

        p_hyb = w_sup * p_sup + (1.0 - w_sup) * p_zs
        ranked = _sorted_prob_pairs(c_classes, p_hyb)
        sup_top = _sorted_prob_pairs(c_classes, p_sup)[0]
        zs_top = _sorted_prob_pairs(c_classes, p_zs)[0]
        model_votes.append({
            "model": primary_name,
            "genre": ranked[0]["genre"],
            "confidence_pct": ranked[0]["probability"],
            "is_primary": True,
        })
        model_votes.append({
            "model": "CLAP Supervised (SVM+LR+MLP)",
            "genre": sup_top["genre"],
            "confidence_pct": sup_top["probability"],
            "is_primary": False,
        })
        model_votes.append({
            "model": "CLAP Semantic Prompt",
            "genre": zs_top["genre"],
            "confidence_pct": zs_top["probability"],
            "is_primary": False,
        })
    else:
        ranked = _sorted_probs(primary_model, classes, X_clip)

    top = ranked[0]
    runner_up = ranked[1] if len(ranked) > 1 else {"genre": top["genre"], "probability": 0.0}

    for m_name, model in extra_models.items():
        try:
            m_ranked = _sorted_probs(model, classes, X_clip)
            model_votes.append({
                "model": m_name,
                "genre": m_ranked[0]["genre"],
                "confidence_pct": m_ranked[0]["probability"],
                "is_primary": (not use_clap) and (m_name == primary_name),
            })
        except Exception:
            continue

    # Out-of-distribution check against global database feature distribution
    global_mean = np.asarray(bundle["global_mean"], dtype=float)
    global_std = np.maximum(np.asarray(bundle["global_std"], dtype=float), 1e-6)
    z_global = np.abs((X_clip[0] - global_mean) / global_std)
    mean_abs_z = float(np.mean(z_global))
    ood_flag = mean_abs_z > 2.5

    warnings_list: List[str] = []
    if bundle.get("is_synthetic", False):
        warnings_list.append(
            "Currently using the synthetic demo model. Train on real GTZAN features_30_sec.csv or genres_original audio for accurate real-world predictions."
        )
    if top["probability"] < 35.0:
        warnings_list.append(
            f"Low confidence ({top['probability']:.1f}%): this clip sits near genre boundaries."
        )
    elif (top["probability"] - runner_up["probability"]) < 10.0:
        warnings_list.append(
            f"Close call between {top['genre']} ({top['probability']:.1f}%) and {runner_up['genre']} ({runner_up['probability']:.1f}%)."
        )
    if ood_flag:
        warnings_list.append(
            f"Out-of-distribution signal (avg |z| = {mean_abs_z:.2f}): audio profile differs noticeably from the training dataset."
        )

    summary = (
        f"{primary_name} predicts {top['genre']} ({top['probability']:.1f}% confidence), "
        f"ahead of {runner_up['genre']} ({runner_up['probability']:.1f}%)."
    )

    verdict = {
        "predicted_genre": top["genre"],
        "confidence_pct": top["probability"],
        "runner_up": runner_up["genre"],
        "runner_up_pct": runner_up["probability"],
        "primary_model_name": primary_name,
        "summary": summary,
        "ood_detected": ood_flag,
        "mean_abs_z": round(mean_abs_z, 2),
        "warnings": warnings_list,
        "probabilities": ranked,
        "model_votes": model_votes,
    }

    # Explain across 5 musical categories comparing top genre vs runner-up
    profiles = bundle.get("genre_profiles", {})
    top_prof = profiles.get(top["genre"], {})
    run_prof = profiles.get(runner_up["genre"], {})

    categories: List[Dict[str, Any]] = []
    trait_diffs: List[Dict[str, Any]] = []

    for cat_name, items in _FEATURE_GROUPS:
        cat_rows = []
        for col, label in items:
            val = float(features[col])
            t_mean = top_prof.get(col, {}).get("mean", val)
            t_std = max(top_prof.get(col, {}).get("std", 1.0), 1e-6)
            r_mean = run_prof.get(col, {}).get("mean", val)
            r_std = max(run_prof.get(col, {}).get("std", 1.0), 1e-6)

            z_top = abs(val - t_mean) / t_std
            z_run = abs(val - r_mean) / r_std
            advantage = z_run - z_top  # positive => closer to winning genre than runner-up

            row = {
                "feature": col,
                "label": label,
                "clip_value": round(val, 4),
                "winner_mean": round(t_mean, 4),
                "runner_up_mean": round(r_mean, 4),
                "supports_winner": advantage >= 0,
                "score": round(float(advantage), 3),
            }
            cat_rows.append(row)
            trait_diffs.append(row)

        categories.append({"category": cat_name, "traits": cat_rows})

    supporting = sorted([t for t in trait_diffs if t["supports_winner"]], key=lambda x: x["score"], reverse=True)[:4]
    opposing = sorted([t for t in trait_diffs if not t["supports_winner"]], key=lambda x: x["score"])[:4]

    explanation = {
        "winner": top["genre"],
        "runner_up": runner_up["genre"],
        "categories": categories,
        "supporting_traits": supporting,
        "opposing_traits": opposing,
    }

    # Closest 5 clips in standardized 57-feature space
    scaler = bundle["similarity_scaler"]
    db_matrix = bundle["db_scaled_matrix"]
    db_meta = bundle["db_metadata"]

    clip_scaled = scaler.transform(X_clip)
    tab_sims = cosine_similarity(clip_scaled, db_matrix)[0]
    if use_clap and bundle.get("clap_embeddings_matrix") is not None:
        c_mat = np.asarray(bundle["clap_embeddings_matrix"], dtype=np.float32)
        c_vec = np.asarray(clap_embedding, dtype=np.float32).reshape(-1)
        clap_sims = c_mat @ c_vec
        sims = 0.70 * clap_sims + 0.30 * tab_sims
    else:
        sims = tab_sims
    top_indices = np.argsort(sims)[::-1][:5]
    closest_clips = []
    for idx in top_indices:
        meta = dict(db_meta[int(idx)])
        meta["similarity_pct"] = round(float(sims[int(idx)]) * 100.0, 1)
        closest_clips.append(meta)

    return {
        "verdict": verdict,
        "explanation": explanation,
        "closest_clips": closest_clips,
    }

