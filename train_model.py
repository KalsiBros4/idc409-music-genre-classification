"""
train_model.py
--------------
Builds the Genre Lens model bundle and populates the IDC409 SQLite database.

Usage:
    python train_model.py --csv data/features_30_sec.csv
    python train_model.py --audio path/to/genres_original
    python train_model.py --csv data/features_30_sec.csv --model your_model.pkl
"""

from __future__ import annotations

import argparse
import os
import pickle
import sys
from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold, train_test_split, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
SRC_DIR = os.path.join(PROJECT_ROOT, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

import database_utils as dbu
import model_utils as mu
from src.audio_features import FEATURE_COLS, extract_gtzan_57, load_audio_clip
from src.genre_explainer import compute_genre_profiles

RANDOM_STATE = 42
AUDIO_EXTS = {".wav", ".mp3", ".m4a", ".au", ".flac", ".ogg", ".aac", ".opus"}
DEFAULT_BUNDLE_PATH = os.path.join(PROJECT_ROOT, "models", "genre_lens_bundle.joblib")
DEFAULT_DB_PATH = os.path.join(PROJECT_ROOT, "data", "music_genre.db")


def load_dataframe_from_audio_dir(audio_dir: str) -> pd.DataFrame:
    """Scan a GTZAN-style directory (one subfolder per genre) and extract 57 features."""
    if not os.path.isdir(audio_dir):
        raise FileNotFoundError(f"Audio directory not found: '{audio_dir}'")

    rows: List[Dict[str, Any]] = []
    genre_dirs = sorted(
        d for d in os.listdir(audio_dir)
        if os.path.isdir(os.path.join(audio_dir, d))
    )
    if not genre_dirs:
        raise ValueError(f"No genre subdirectories found inside '{audio_dir}'.")

    for genre in genre_dirs:
        g_path = os.path.join(audio_dir, genre)
        files = sorted(
            f for f in os.listdir(g_path)
            if os.path.splitext(f)[1].lower() in AUDIO_EXTS
        )
        print(f"[{genre}] Found {len(files)} audio files...")
        for fname in files:
            fpath = os.path.join(g_path, fname)
            try:
                y, sr, _ = load_audio_clip(fpath, sr=22050, max_duration=30.0)
                feats = extract_gtzan_57(y, sr=sr)
                row: Dict[str, Any] = {"filename": fname, "length": len(y)}
                row.update(feats)
                row["label"] = genre
                rows.append(row)
            except Exception as exc:
                print(f"  Skipping {fname}: {exc}")

    if not rows:
        raise ValueError(f"No readable audio clips found in '{audio_dir}'.")

    df = pd.DataFrame(rows)
    extracted_csv = os.path.join(PROJECT_ROOT, "data", "extracted_features_30_sec.csv")
    os.makedirs(os.path.dirname(extracted_csv), exist_ok=True)
    df.to_csv(extracted_csv, index=False)
    print(f"Saved extracted features CSV: {extracted_csv}")
    return df


def _load_custom_model(model_path: str):
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Custom model file not found: '{model_path}'")
    try:
        model = joblib.load(model_path)
    except Exception:
        with open(model_path, "rb") as f:
            model = pickle.load(f)
    if not hasattr(model, "predict_proba"):
        raise ValueError(
            "Custom model must implement predict_proba(X) accepting the 57 features in order."
        )
    return model


def build_and_save_bundle(
    df_raw: pd.DataFrame,
    source_desc: str,
    bundle_path: str = DEFAULT_BUNDLE_PATH,
    db_path: str = DEFAULT_DB_PATH,
    custom_model_path: str | None = None,
    is_synthetic: bool = False,
) -> Dict[str, Any]:
    """Train IDC409 pipelines, sync SQLite DB, compute genre profiles, and save bundle."""
    missing_cols = [c for c in FEATURE_COLS + ["label"] if c not in df_raw.columns]
    if missing_cols:
        raise ValueError(f"Dataset is missing required columns: {missing_cols[:8]}")

    df = df_raw.copy()
    if "filename" not in df.columns:
        df["filename"] = [f"track_{i:05d}.wav" for i in range(len(df))]
    df = df.dropna(subset=FEATURE_COLS + ["label"]).reset_index(drop=True)

    X = np.asarray(df[FEATURE_COLS], dtype=float)
    y = np.asarray(df["label"].astype(str).tolist(), dtype=object)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    candidate_models = {
        "SVM (RBF)": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", SVC(kernel="rbf", C=10, gamma="scale", random_state=RANDOM_STATE, probability=True)),
        ]),
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=2000, random_state=RANDOM_STATE, solver="lbfgs", C=1.0)),
        ]),
        "Random Forest": Pipeline([
            ("clf", RandomForestClassifier(n_estimators=200, max_depth=None, random_state=RANDOM_STATE, n_jobs=-1)),
        ]),
        "KNN (k=7)": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", KNeighborsClassifier(n_neighbors=7, weights="distance", n_jobs=-1)),
        ]),
    }

    cv_results: Dict[str, Dict[str, float]] = {}
    metrics_summary: Dict[str, Dict[str, float]] = {}

    for name, pipe in candidate_models.items():
        scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="f1_macro", n_jobs=-1)
        cv_results[name] = {"mean_f1": float(scores.mean()), "std_f1": float(scores.std())}
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        acc = float(accuracy_score(y_test, y_pred))
        f1 = float(f1_score(y_test, y_pred, average="macro"))
        metrics_summary[name] = {
            "cv_macro_f1": round(float(scores.mean()), 4),
            "cv_std": round(float(scores.std()), 4),
            "test_accuracy": round(acc, 4),
            "test_macro_f1": round(f1, 4),
        }
        print(f"{name:22s} CV-F1={scores.mean():.4f}  Test-Acc={acc:.4f}  Test-F1={f1:.4f}")

    # Refit all pipelines on the full database for live single-clip inference
    fitted_models: Dict[str, Any] = {}
    for name, pipe in candidate_models.items():
        pipe.fit(X, y)
        fitted_models[name] = pipe

    if custom_model_path:
        primary_model = _load_custom_model(custom_model_path)
        primary_model_name = f"Custom ({os.path.basename(custom_model_path)})"
        fitted_models[primary_model_name] = primary_model
    else:
        primary_model_name = mu.select_best_model(cv_results)
        primary_model = fitted_models[primary_model_name]

    print(f"Primary model: {primary_model_name}")

    # Similarity recommender scaler (Section 7 of repo notebook)
    similarity_scaler = StandardScaler()
    X_db_scaled = similarity_scaler.fit_transform(X)

    db_metadata = [
        {
            "filename": str(row["filename"]),
            "label": str(row["label"]),
            "tempo": float(row["tempo"]),
            "spectral_centroid_mean": float(row["spectral_centroid_mean"]),
            "rms_mean": float(row["rms_mean"]),
        }
        for _, row in df.iterrows()
    ]

    genre_profiles = compute_genre_profiles(df, FEATURE_COLS)
    global_mean = np.mean(X, axis=0).tolist()
    global_std = np.std(X, axis=0, ddof=1).tolist()
    classes = sorted(df["label"].astype(str).unique().tolist())

    # Sync SQLite database via src/database_utils.py
    os.makedirs(os.path.dirname(db_path), exist_ok=True)
    if os.path.exists(db_path):
        os.remove(db_path)
    conn = dbu.get_connection(db_path)
    try:
        dbu.create_tables(conn)
        db_df = df.rename(columns={"label": "genre"})[dbu.SONGS_COLUMNS].copy()
        inserted = dbu.write_songs(conn, db_df)
        for m_name, m_stats in metrics_summary.items():
            dbu.write_model_result(
                conn,
                m_name,
                "full",
                m_stats["test_accuracy"],
                m_stats["test_macro_f1"],
                notes=f"Genre Lens ({'synthetic demo' if is_synthetic else source_desc})",
            )
        print(f"SQLite database synced: {db_path} ({inserted} tracks)")
    finally:
        conn.close()

    bundle = {
        "feature_cols": FEATURE_COLS,
        "classes": classes,
        "primary_model_name": primary_model_name,
        "primary_model": primary_model,
        "extra_models": fitted_models,
        "metrics_summary": metrics_summary,
        "similarity_scaler": similarity_scaler,
        "db_scaled_matrix": X_db_scaled,
        "db_metadata": db_metadata,
        "genre_profiles": genre_profiles,
        "global_mean": global_mean,
        "global_std": global_std,
        "track_count": int(len(df)),
        "genre_counts": df["label"].value_counts().to_dict(),
        "source_desc": source_desc,
        "is_synthetic": bool(is_synthetic),
    }

    os.makedirs(os.path.dirname(bundle_path), exist_ok=True)
    joblib.dump(bundle, bundle_path, compress=3)
    print(f"Saved model bundle: {bundle_path}")
    return bundle


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Genre Lens model bundle for IDC409.")
    parser.add_argument("--csv", type=str, default=None, help="Path to GTZAN features_30_sec.csv")
    parser.add_argument("--audio", type=str, default=None, help="Path to GTZAN genres_original folder")
    parser.add_argument("--model", type=str, default=None, help="Optional pre-trained scikit-learn .pkl model")
    parser.add_argument("--bundle", type=str, default=DEFAULT_BUNDLE_PATH, help="Output bundle path")
    args = parser.parse_args()

    if args.audio:
        df_raw = load_dataframe_from_audio_dir(args.audio)
        source_desc = f"Audio folder: {os.path.abspath(args.audio)}"
        is_synthetic = False
    else:
        csv_path = args.csv or os.path.join(PROJECT_ROOT, "data", "features_30_sec.csv")
        if not os.path.exists(csv_path):
            raise FileNotFoundError(
                f"CSV not found at '{csv_path}'. Download features_30_sec.csv or pass --audio genres_original."
            )
        df_raw = pd.read_csv(csv_path)
        source_desc = f"CSV: {os.path.basename(csv_path)}"
        is_synthetic = False

    build_and_save_bundle(
        df_raw=df_raw,
        source_desc=source_desc,
        bundle_path=args.bundle,
        custom_model_path=args.model,
        is_synthetic=is_synthetic,
    )


if __name__ == "__main__":
    main()
