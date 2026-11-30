# Genre Lens — Web App & CLAP Hybrid Classifier (`web_app/`)

Interactive local web application and extended 16-genre / CLAP Hybrid (`Audio+Text`) classification pipeline built on top of the IDC409 Music Genre Classification project.

## Contents

- `app.py` — Flask server (`/`, `/api/status`, `/api/analyze`, `/api/audio/<id>`, `/api/train`, `/api/db/songs`, `/api/plots/<name>`)
- `train_model.py` — Trains `KNN (k=7)`, `Logistic Regression`, `SVM (RBF)`, `Random Forest`, and the **CLAP Hybrid (`Audio+Text`)** classifier bundle
- `core/audio_features.py` — Centered 30-second RMS-normalized (`target_rms = 0.12`) 57-feature GTZAN extraction + spectrogram/chromagram visuals
- `core/clap_features.py` — Cached `laion/clap-htsat-unfused` `512`-dim semantic audio embeddings
- `core/genre_explainer.py` — Multi-model voting, 5-category trait explanations, out-of-distribution detection, and `70/30` CLAP + tabular cosine-similarity clip recommendations
- `templates/index.html` — Web UI with waveform playback, collapsible **Decision Graphs**, collapsible **Pipeline Evaluation Graphs**, and click-to-zoom lightbox
- `plots/` — Generated 16-genre evaluation & EDA PNG plots (`confusion_matrix.png`, `eda_*.png`)
- `requirements-web.txt` — Additional web, audio, CLAP, and presentation dependencies

## Setup & Run (from repository root)

```bash
pip install -r requirements.txt -r web_app/requirements-web.txt

# Train bundle on GTZAN CSV or extended 16-genre audio/CSV (+ optional --clap-npz)
python web_app/train_model.py --csv data/features_30_sec.csv

# Start local web server
python web_app/app.py --open
```

Or double-click `web_app/start_genre_lens.bat` on Windows.
