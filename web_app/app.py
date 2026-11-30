"""
app.py
------
Genre Lens — Local web server for the IDC409 Music Genre Classification project.
Run:
    python app.py
Open:
    http://127.0.0.1:5000
"""

from __future__ import annotations

import argparse
import os
import socket
import sys
import threading
import time
import uuid
import webbrowser
from typing import Any, Dict

import joblib
import pandas as pd
import soundfile as sf
from flask import Flask, jsonify, render_template, request, send_file
from werkzeug.utils import secure_filename

WEB_APP_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(WEB_APP_DIR)
SRC_DIR = os.path.join(PROJECT_ROOT, "src")
PLOTS_DIR = os.path.join(WEB_APP_DIR, "plots")
for _p in (WEB_APP_DIR, PROJECT_ROOT, SRC_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import database_utils as dbu
from core.audio_features import (
    extract_features_and_visuals,
    find_ffmpeg_executable,
    load_audio_clip,
)
from core.clap_features import extract_clap_embedding
from core.genre_explainer import analyze_clip_with_bundle
from train_model import (
    DEFAULT_BUNDLE_PATH,
    DEFAULT_DB_PATH,
    build_and_save_bundle,
    load_dataframe_from_audio_dir,
)

UPLOAD_DIR = os.path.join(PROJECT_ROOT, "uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)

ALLOWED_AUDIO_EXTS = {".wav", ".mp3", ".m4a", ".au", ".flac", ".ogg", ".aac", ".opus"}
BROWSER_PLAYABLE_EXTS = {".wav", ".mp3", ".m4a", ".flac", ".ogg", ".aac"}
ALLOWED_PLOT_FILES = {
    "confusion_matrix.png",
    "eda_genre_balance.png",
    "eda_tempo.png",
    "eda_spectral_centroid.png",
    "eda_mfcc1.png",
    "eda_correlation.png",
}

app = Flask(__name__, template_folder=os.path.join(WEB_APP_DIR, "templates"))
app.config["MAX_CONTENT_LENGTH"] = 100 * 1024 * 1024  # 100 MB max upload
app.config["TEMPLATES_AUTO_RELOAD"] = True

_STATE: Dict[str, Any] = {
    "bundle": None,
    "clips": {},  # clip_id -> playable file path
}


def get_bundle(reload_from_disk: bool = False) -> Dict[str, Any] | None:
    if _STATE["bundle"] is None or reload_from_disk:
        if os.path.exists(DEFAULT_BUNDLE_PATH):
            _STATE["bundle"] = joblib.load(DEFAULT_BUNDLE_PATH)
    return _STATE["bundle"]


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/status", methods=["GET"])
def api_status():
    bundle = get_bundle()
    ffmpeg_ok = find_ffmpeg_executable() is not None
    if bundle is None:
        return jsonify({
            "model_loaded": False,
            "ffmpeg_available": ffmpeg_ok,
            "sqlite_ready": os.path.exists(DEFAULT_DB_PATH),
        })

    return jsonify({
        "model_loaded": True,
        "is_synthetic": bool(bundle.get("is_synthetic", False)),
        "source_desc": bundle.get("source_desc", ""),
        "primary_model_name": bundle.get("primary_model_name", "SVM (RBF)"),
        "track_count": int(bundle.get("track_count", 0)),
        "genres": bundle.get("classes", []),
        "genre_counts": bundle.get("genre_counts", {}),
        "metrics_summary": bundle.get("metrics_summary", {}),
        "ffmpeg_available": ffmpeg_ok,
        "sqlite_ready": os.path.exists(DEFAULT_DB_PATH),
    })


@app.route("/api/analyze", methods=["POST"])
def api_analyze():
    bundle = get_bundle()
    if bundle is None:
        return jsonify({
            "error": "No trained model bundle found. Train using features_30_sec.csv or genres_original first."
        }), 400

    if "audio" not in request.files:
        return jsonify({"error": "No audio file uploaded (field 'audio')."}), 400

    file = request.files["audio"]
    if not file.filename:
        return jsonify({"error": "Empty filename."}), 400

    safe_name = secure_filename(file.filename) or "clip.wav"
    ext = os.path.splitext(safe_name)[1].lower()
    if ext not in ALLOWED_AUDIO_EXTS:
        return jsonify({
            "error": f"Unsupported format '{ext}'. Supported: {', '.join(sorted(ALLOWED_AUDIO_EXTS))}."
        }), 400

    clip_id = uuid.uuid4().hex[:12]
    saved_path = os.path.join(UPLOAD_DIR, f"{clip_id}_{safe_name}")
    file.save(saved_path)

    try:
        extracted = extract_features_and_visuals(saved_path)
        clap_emb = None
        if bundle.get("clap_enabled"):
            y_48k, _, _ = load_audio_clip(saved_path, sr=48000, max_duration=60.0)
            clap_emb = extract_clap_embedding(y_48k, sr=48000, n_crops=4)
        analysis = analyze_clip_with_bundle(extracted["features"], bundle, clap_embedding=clap_emb)

        # Ensure browser playback works even for .au files (convert preview to .wav)
        playable_path = saved_path
        if ext not in BROWSER_PLAYABLE_EXTS:
            preview_wav = os.path.join(UPLOAD_DIR, f"{clip_id}_preview.wav")
            y_full, sr, _ = load_audio_clip(saved_path, sr=22050, max_duration=600.0)
            sf.write(preview_wav, y_full, sr)
            playable_path = preview_wav

        _STATE["clips"][clip_id] = playable_path

        return jsonify({
            "clip_id": clip_id,
            "filename": file.filename,
            "audio_url": f"/api/audio/{clip_id}",
            "is_synthetic_model": bool(bundle.get("is_synthetic", False)),
            "verdict": analysis["verdict"],
            "clip_info": extracted["clip_info"],
            "explanation": analysis["explanation"],
            "closest_clips": analysis["closest_clips"],
            "features_57": {k: round(float(v), 5) for k, v in extracted["features"].items()},
        })
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@app.route("/api/audio/<clip_id>", methods=["GET"])
def api_audio(clip_id: str):
    path = _STATE["clips"].get(clip_id)
    if not path or not os.path.exists(path):
        return jsonify({"error": "Clip not found."}), 404
    return send_file(path, conditional=True)


@app.route("/api/train", methods=["POST"])
def api_train():
    """Retrain the model bundle from an uploaded CSV or a local folder/CSV path."""
    try:
        if "csv" in request.files and request.files["csv"].filename:
            csv_file = request.files["csv"]
            dest_csv = os.path.join(PROJECT_ROOT, "data", "features_30_sec.csv")
            os.makedirs(os.path.dirname(dest_csv), exist_ok=True)
            csv_file.save(dest_csv)
            df_raw = pd.read_csv(dest_csv)
            source_desc = f"Uploaded CSV: {csv_file.filename}"
        else:
            payload = request.get_json(silent=True) or {}
            local_path = (payload.get("path") or "").strip()
            if not local_path:
                return jsonify({"error": "Provide a CSV upload or a local path."}), 400
            if os.path.isdir(local_path):
                df_raw = load_dataframe_from_audio_dir(local_path)
                source_desc = f"Audio folder: {local_path}"
            elif os.path.isfile(local_path):
                df_raw = pd.read_csv(local_path)
                source_desc = f"CSV: {local_path}"
            else:
                return jsonify({"error": f"Path not found: {local_path}"}), 404

        bundle = build_and_save_bundle(
            df_raw=df_raw,
            source_desc=source_desc,
            is_synthetic=False,
        )
        _STATE["bundle"] = bundle
        return jsonify({
            "ok": True,
            "track_count": bundle["track_count"],
            "primary_model_name": bundle["primary_model_name"],
            "metrics_summary": bundle["metrics_summary"],
            "source_desc": bundle["source_desc"],
        })
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400


@app.route("/api/db/songs", methods=["GET"])
def api_db_songs():
    if not os.path.exists(DEFAULT_DB_PATH):
        return jsonify({"songs": [], "counts": [], "model_results": []})

    genre = (request.args.get("genre") or "").strip()
    limit = min(int(request.args.get("limit", 50)), 250)

    conn = dbu.get_connection(DEFAULT_DB_PATH)
    try:
        if genre:
            songs_df = dbu.read_songs_by_genre(conn, genre).head(limit)
        else:
            songs_df = dbu.read_songs(conn, limit=limit)
        counts_df = dbu.count_by_genre(conn)
        results_df = dbu.read_model_results(conn)
        return jsonify({
            "songs": songs_df.to_dict(orient="records"),
            "counts": counts_df.to_dict(orient="records"),
            "model_results": results_df.to_dict(orient="records"),
        })
    finally:
        conn.close()


@app.route("/api/plots/<plot_name>", methods=["GET"])
def api_plot(plot_name: str):
    if plot_name not in ALLOWED_PLOT_FILES:
        return jsonify({"error": "Plot not found."}), 404
    plot_path = os.path.join(PLOTS_DIR, plot_name)
    if not os.path.exists(plot_path):
        plot_path = os.path.join(PROJECT_ROOT, "data", plot_name)
    if not os.path.exists(plot_path):
        return jsonify({"error": f"{plot_name} has not been generated yet."}), 404
    return send_file(plot_path, mimetype="image/png")


def _is_port_open(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.5)
        return sock.connect_ex((host, port)) == 0


def _open_browser_when_ready(host: str, port: int) -> None:
    url = f"http://{host}:{port}"
    for _ in range(60):
        if _is_port_open(host, port):
            webbrowser.open(url)
            return
        time.sleep(0.25)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Genre Lens local web app.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument("--open", action="store_true", help="Open browser once server is ready")
    args = parser.parse_args()

    url = f"http://{args.host}:{args.port}"
    if _is_port_open(args.host, args.port):
        print(f"Genre Lens (or another service) is already running at {url}")
        if args.open:
            webbrowser.open(url)
        sys.exit(0)

    if args.open:
        threading.Thread(
            target=_open_browser_when_ready, args=(args.host, args.port), daemon=True
        ).start()

    print(f"Genre Lens is running at {url}")
    print("Keep this window open while using the web page. Press Ctrl+C or close this window to stop.")
    app.run(host=args.host, port=args.port, debug=False)
