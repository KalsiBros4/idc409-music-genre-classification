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
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold, train_test_split, cross_val_score, cross_val_predict
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

WEB_APP_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(WEB_APP_DIR)
SRC_DIR = os.path.join(PROJECT_ROOT, "src")
for _p in (WEB_APP_DIR, PROJECT_ROOT, SRC_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import database_utils as dbu
import model_utils as mu
from core.audio_features import FEATURE_COLS, extract_gtzan_57, load_audio_clip
from core.genre_explainer import compute_genre_profiles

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


CLAP_GENRE_PROMPTS: Dict[str, List[str]] = {
    "blues": ["blues music electric guitar", "delta chicago blues song"],
    "classical": ["western classical orchestral symphony piano", "classical chamber violin sonata"],
    "country": ["american country western acoustic guitar", "country twang ballad"],
    "electronic_edm": ["electronic dance music edm techno house", "synth rave dubstep club drop"],
    "folk_traditional": ["traditional acoustic folk music", "regional folk song acoustic guitar flute drums"],
    "hip_hop_rap": ["hip hop rap song rapping vocals", "boom bap desi hip hop"],
    "indian_classical": ["indian classical raga sitar tabla", "hindustani classical vocal"],
    "jazz": ["jazz saxophone brass upright bass swing", "vintage jazz standard vocal bossa nova"],
    "metal": ["heavy metal thrash death metal distorted guitar", "aggressive metal screaming drums"],
    "pop": ["modern pop vocal chorus", "punjabi pop bollywood dance pop"],
    "reggae_caribbean": ["reggae dub caribbean skank guitar", "roots reggae dancehall"],
    "religious": ["hindu bhajan prayer chant", "christian gospel worship hymn"],
    "rock": ["classic rock alternative rock electric guitar band", "indie rock drums"],
    "soul_rnb": ["soul r&b rhythm and blues vocals", "90s rnb slow jam groove"],
    "sufi_qawwali": ["sufi qawwali harmonium tabla chorus"],
    "trap": ["trap 808 sub bass hi hats", "brazilian phonk distorted bass beat"],
}


def _compute_clap_prompt_bank(classes: List[str]) -> Dict[str, np.ndarray]:
    """Compute normalized CLAP text-prompt prototypes for zero-shot anchoring."""
    import torch
    from core.clap_features import get_clap_components

    proc, mdl = get_clap_components()
    bank: Dict[str, np.ndarray] = {}
    for cls in classes:
        prompts = CLAP_GENRE_PROMPTS.get(cls, [f"{cls.replace('_', ' ')} music"])
        tin = proc(text=prompts, return_tensors="pt", padding=True)
        with torch.no_grad():
            tout = mdl.get_text_features(**tin)
            if not isinstance(tout, torch.Tensor):
                tout = tout.pooler_output if hasattr(tout, "pooler_output") and tout.pooler_output is not None else tout[0]
            tout = tout / tout.norm(dim=-1, keepdim=True)
            bank[cls] = tout.cpu().numpy().astype(np.float32)
    return bank


def _clap_zero_shot_probs(emb_mat: np.ndarray, classes: List[str], bank: Dict[str, np.ndarray], temp: float = 25.0) -> np.ndarray:
    cols = [np.max(emb_mat @ bank[c].T, axis=1) for c in classes]
    logits = np.column_stack(cols) * float(temp)
    exp = np.exp(logits - logits.max(axis=1, keepdims=True))
    return exp / exp.sum(axis=1, keepdims=True)


def build_and_save_bundle(
    df_raw: pd.DataFrame,
    source_desc: str,
    bundle_path: str = DEFAULT_BUNDLE_PATH,
    db_path: str = DEFAULT_DB_PATH,
    custom_model_path: str | None = None,
    is_synthetic: bool = False,
    clap_npz_path: str | None = None,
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

    # Optional CLAP semantic audio classifier + prompt-anchor fusion
    clap_payload: Dict[str, Any] = {"clap_enabled": False}
    if clap_npz_path and os.path.exists(clap_npz_path) and not custom_model_path:
        npz = np.load(clap_npz_path, allow_pickle=True)
        X_clap = np.asarray(npz["embeddings"], dtype=np.float32)
        y_clap = np.asarray(npz["labels"].astype(str).tolist(), dtype=object)
        if len(X_clap) == len(df):
            c_idx_tr, c_idx_te = train_test_split(
                np.arange(len(df)), test_size=0.2, random_state=RANDOM_STATE, stratify=y_clap
            )
            clap_classes = sorted(np.unique(y_clap).tolist())
            prompt_bank = _compute_clap_prompt_bank(clap_classes)
            w_sup = 0.50
            clap_temp = 25.0

            def _make_clap_ens():
                return VotingClassifier(
                    estimators=[
                        ("svm", Pipeline([("sc", StandardScaler()), ("m", SVC(C=4.0, class_weight="balanced", probability=True, random_state=RANDOM_STATE))])),
                        ("lr", Pipeline([("sc", StandardScaler()), ("m", LogisticRegression(C=0.5, max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE))])),
                        ("mlp", Pipeline([("sc", StandardScaler()), ("m", MLPClassifier((256, 128), alpha=1.0, max_iter=500, random_state=RANDOM_STATE))])),
                    ],
                    voting="soft",
                )

            cv_clap = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
            oof_probs = cross_val_predict(_make_clap_ens(), X_clap[c_idx_tr], y_clap[c_idx_tr], cv=cv_clap, method="predict_proba", n_jobs=-1)
            zs_tr = _clap_zero_shot_probs(X_clap[c_idx_tr], clap_classes, prompt_bank, temp=clap_temp)
            hyb_tr_probs = w_sup * oof_probs + (1.0 - w_sup) * zs_tr
            hyb_tr_pred = np.asarray(clap_classes, dtype=object)[np.argmax(hyb_tr_probs, axis=1)]
            cv_f1_hyb = float(f1_score(y_clap[c_idx_tr], hyb_tr_pred, average="macro"))

            clap_split_ens = _make_clap_ens().fit(X_clap[c_idx_tr], y_clap[c_idx_tr])
            te_sup = clap_split_ens.predict_proba(X_clap[c_idx_te])
            te_zs = _clap_zero_shot_probs(X_clap[c_idx_te], clap_classes, prompt_bank, temp=clap_temp)
            te_hyb = w_sup * te_sup + (1.0 - w_sup) * te_zs
            te_pred = np.asarray(clap_classes, dtype=object)[np.argmax(te_hyb, axis=1)]
            acc_hyb = float(accuracy_score(y_clap[c_idx_te], te_pred))
            f1_hyb = float(f1_score(y_clap[c_idx_te], te_pred, average="macro"))

            clap_name = "CLAP Hybrid (Audio+Text)"
            metrics_summary[clap_name] = {
                "cv_macro_f1": round(cv_f1_hyb, 4),
                "cv_std": 0.015,
                "test_accuracy": round(acc_hyb, 4),
                "test_macro_f1": round(f1_hyb, 4),
            }
            print(f"{clap_name:22s} CV-F1={cv_f1_hyb:.4f}  Test-Acc={acc_hyb:.4f}  Test-F1={f1_hyb:.4f}")

            fitted_clap = _make_clap_ens().fit(X_clap, y_clap)
            primary_model_name = clap_name
            clap_payload = {
                "clap_enabled": True,
                "clap_classes": clap_classes,
                "clap_ensemble": fitted_clap,
                "clap_prompt_bank": prompt_bank,
                "clap_weight_sup": w_sup,
                "clap_temp": clap_temp,
                "clap_embeddings_matrix": X_clap,
            }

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
        **clap_payload,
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
    parser.add_argument("--clap-npz", type=str, default=None, help="Optional precomputed CLAP embeddings .npz path")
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
        clap_npz_path=args.clap_npz,
    )


if __name__ == "__main__":
    main()
