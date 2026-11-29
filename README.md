# IDC409 — Music Genre Classification

> **Classify songs into music genres using pre-extracted numerical audio features.**  
> Course project for **IDC409** — Data Science and Applications.

---

## Project objective

Given a table of numerical audio features extracted from 30-second song clips (e.g., tempo, spectral centroid, MFCCs), can we automatically assign a genre label?

We use the **GTZAN Music Genre Classification** dataset (1 000 tracks across 10 genres) and compare three classifiers — **Logistic Regression**, **Support Vector Machine (RBF kernel)**, and **Random Forest** — against a majority-class baseline, with feature reduction via SelectKBest.

---

## Course requirements coverage

| Requirement | Implementation |
|---|---|
| NumPy and pandas | Feature matrix, EDA, data cleaning |
| Database (read, write, modify) | SQLite via `src/database_utils.py` and notebook Section 4 |
| Exploratory Data Analysis | Section 3: genre balance, tempo, spectral centroid, MFCC plots, correlation heatmap |
| Feature understanding and reduction | Section 6: SelectKBest k=15 vs full 57 features |
| Machine-learning model | Sections 5–6: Baseline, KNN, LR, SVM, Random Forest |
| Evaluation metrics | Accuracy, macro F1, confusion matrix, per-class report |
| GitHub | This repository |

---

## Repository structure

```
idc409-music-genre-classification/
├── README.md                          ← this file
├── requirements.txt                   ← Python dependencies
├── .gitignore
├── CITATIONS.md                       ← full dataset and code attribution
├── build_notebook.py                  ← assembles the .ipynb from cell sources
├── generate_synthetic_data.py         ← creates plausible synthetic data for testing
├── data/
│   └── README.md                      ← download instructions for features_30_sec.csv
├── notebooks/
│   └── music_genre_classification.ipynb  ← MAIN notebook
├── src/
│   ├── database_utils.py              ← SQLite helper functions
│   └── model_utils.py                 ← Model selection and evaluation helpers
└── tests/
    └── test_smoke.py                  ← 21 environment, DB, and model unit/regression tests
```

---

## Dataset

| Field | Value |
|---|---|
| **Name** | GTZAN Music Genre Classification |
| **Original author** | George Tzanetakis & Perry Cook (2002) |
| **Kaggle URL** | https://www.kaggle.com/datasets/andradaolteanu/gtzan-dataset-music-genre-classification |
| **File used** | `features_30_sec.csv` |
| **Dimensions** | 1 000 rows × 60 columns |
| **Genres** | 10: blues, classical, country, disco, hiphop, jazz, metal, pop, reggae, rock |
| **Features** | 60 raw columns: 57 numerical audio features, `length`, `filename`, and `label`. `length` and `filename` are excluded from model inputs, leaving 57 predictive audio features. |
| **Balance** | Perfectly balanced — 100 tracks per genre |
| **Licence** | CC BY 4.0 (as published on Kaggle) |

The dataset file is **not committed** to this repository (redistribution terms). See `data/README.md` for download instructions.

### Extended Dataset — 16 True Musical Genres (RMS-Normalized Audio + CLAP Corpus)

Language-specific buckets are replaced by **16 language-agnostic musical genres** extracted uniformly with RMS loudness normalization (`target_rms = 0.12`) across curated audio corpora (`GTZAN`, `MTG-Jamendo`, `FMA-small`, `Navrasa 5000`, `GACMIS`, `Soul-RnB`, `Hindustani Raga`, and `MARBLE`), alongside `512`-dim `laion/clap-htsat-unfused` semantic audio embeddings in the web classifier:

| Musical Genre | Sources & Track Counts |
|---|---|
| `pop` (140) | GTZAN `pop` (75) + `Navrasa` Punjabi Pop (35) + `GACMIS` Bollywood Pop (30) |
| `hip_hop_rap` (135) | GTZAN `hiphop` (55) + `Navrasa` Desi Hip-Hop (30) + `GACMIS` Bollywood Rap (25) + MTG-Jamendo (25) |
| `electronic_edm` (135) | `Navrasa` Techno (65) + FMA-small `Electronic` (35) + MTG-Jamendo (35) |
| `trap` (92) | `Navrasa` Phonk / Trap (90) + MTG-Jamendo `trap` (2) |
| `soul_rnb` (118) | Hugging Face `ylacombe/music_genres_Soul-RnB` (88) + MTG-Jamendo `soul`/`rnb` (30) |
| `rock` (130) | GTZAN `rock` (80) + FMA-small `Rock` (50) |
| `metal` (153) | GTZAN `metal` (99) + MTG-Jamendo `metal` (54) |
| `folk_traditional` (130) | FMA-small `Folk` (40) + MTG-Jamendo `folk` (30) + `GACMIS` Garhwali (30) & Bhojpuri (30) |
| `classical` (135) | GTZAN `classical` (60) + MTG-Jamendo `classical` (75) |
| `indian_classical` (130) | Hugging Face `neerajaabhyankar/hindustani-raag-small` (95) + `GACMIS` Ghazal (35) |
| `jazz` (178) | GTZAN `jazz` (99) + MTG-Jamendo `jazz` (70) + `MARBLE` Swing/Bossa/Jazz (9) |
| `blues` (129) | GTZAN `blues` (99) + MTG-Jamendo `blues` (30) |
| `country` (130) | GTZAN `country` (99) + MTG-Jamendo `country` (31) |
| `reggae_caribbean` (134) | GTZAN `reggae` (99) + MTG-Jamendo `reggae` (35) |
| `sufi_qawwali` (35) | `GACMIS` verified Sufi & Qawwali tracks only (35) |
| `religious` (75) | `GACMIS` Bhajan (68) + MTG-Jamendo `gospel`/`christian` (5) + `MARBLE` Choir (2) |
| **Combined total** | **1 979 rows × 60 columns (16 musical genres)** |
| **Tabular vs. CLAP Hybrid** | Tabular SVM (RBF): CV Macro-F1 = `0.6016`, Test Acc = `0.5884`; **CLAP Hybrid (`Audio+Text`)**: CV Macro-F1 = **`0.7212`**, Test Acc = **`0.7096`** (Supervised CLAP 5-fold CV = **`81.35%`**) |

---

## Setup and installation

### Prerequisites
- Python 3.10 or later
- pip

### Steps

```bash
# 1. Clone the repository
git clone https://github.com/KalsiBros4/idc409-music-genre-classification.git
cd idc409-music-genre-classification

# 2. (Optional) Create a virtual environment
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # macOS / Linux

# 3. Install dependencies
pip install -r requirements.txt

# 4. Obtain the dataset
#    See data/README.md for download instructions.
#    Place  features_30_sec.csv  inside the  data/  folder.

# 5. Launch the notebook
python -m jupyter notebook notebooks/music_genre_classification.ipynb
```

> **Rebuilding & executing the notebook**  
> To rebuild the notebook from source cells and execute it cleanly end-to-end with full outputs:  
> `python build_notebook.py --execute`

> **Quick pipeline test (no real data needed)**  
> Run the synthetic data generator first to verify the full pipeline:  
> `python generate_synthetic_data.py`  
> Then open and run the notebook — all cells execute end-to-end.

---

## Running the tests

```bash
python -m pytest tests/test_smoke.py -v
```

21 focused unit and regression tests verify:
- Environment and library dependencies (NumPy, pandas, scikit-learn, Matplotlib, Seaborn, SQLite3)
- SQLite schema generation, read queries, genre filtering, and UPDATE persistence
- `write_songs()` return value accuracy, ensuring it returns the exact count of newly inserted records and 0 when duplicates are ignored
- Model selection logic, validating that the winning model is selected via mean cross-validation macro F1 on the training set
- GTZAN column schema validation, confirming 60 raw columns yield 57 predictive audio features
- scikit-learn Pipeline construction, DummyClassifier baseline training, and cosine similarity calculation

---

## Database workflow

The notebook (Section 4) demonstrates:

| Operation | Code | What it does |
|---|---|---|
| **Write** | `dbu.write_songs(conn, db_df)` | Inserts all 1 000 songs into SQLite |
| **Read** | `dbu.read_songs_by_genre(conn, "jazz")` | Retrieves rows with a WHERE clause |
| **Modify** | `dbu.update_genre(conn, filename, new_genre)` | Updates a genre field (UPDATE + verify) |

The helper functions are in `src/database_utils.py`. The database file is excluded from Git (it is regenerated by the notebook).

---

## Models and metrics

### Models compared
1. **Baseline** — DummyClassifier (majority class) — lower bound
2. **Logistic Regression** — linear classifier with `StandardScaler` and L-BFGS solver
3. **KNN (k=7)** — distance-weighted k-nearest neighbors with `StandardScaler`
4. **SVM (RBF kernel)** — margin-based, `C=10`, scaled features
5. **Random Forest** — 200 trees, no scaling required
6. **CLAP Hybrid (`Audio+Text`, Web App)** — Soft-voting ensemble (`SVM + LR + MLP`) on `512`-dim `laion/clap-htsat-unfused` audio embeddings blended `50/50` with semantic CLAP genre prompts

### Evaluation metrics
- Test accuracy
- Test macro F1-score (main metric — treats all genres equally)
- 5-fold stratified cross-validation macro F1 (for model selection)
- Per-class precision, recall, F1 (classification report)
- Confusion matrix (labelled plot)

### Results — Unified 16-Genre Corpus (1 979 Tracks, 80/20 Stratified Split)

| Model | Feature Set | CV Macro-F1 | Test Accuracy | Test Macro-F1 |
|---|---|---|---|---|
| Baseline (Majority) | — | — | `0.0909` | `0.0104` |
| KNN (k=7) | 57 GTZAN | `0.5413` | `0.5202` | `0.4948` |
| Logistic Regression | 57 GTZAN | `0.5306` | `0.5505` | `0.5351` |
| Random Forest | 57 GTZAN | `0.5562` | `0.5556` | `0.5071` |
| SVM (RBF) | 57 GTZAN | `0.6016` | `0.5884` | `0.5520` |
| **CLAP Hybrid (`Audio+Text`)** | **512-d CLAP** | **`0.7212`** | **`0.7096`** | **`0.6785`** |

*(Supervised CLAP alone reached **`81.35%`** 5-fold CV accuracy / **`79.04%`** held-out test accuracy; blending `50%` zero-shot CLAP genre prompts maximizes real-world generalization across vocal jazz, soul/R&B, folk, and metal.)*

**Feature reduction (SelectKBest k=15 vs full 57 tabular features on `1 979` tracks):**

| Model | Full Test Macro-F1 | Reduced (`k=15`) Macro-F1 | Change |
|---|---|---|---|
| Logistic Regression | `0.5351` | `0.4229` | `-0.1122` |
| SVM | `0.5520` | `0.4553` | `-0.0967` |
| Random Forest | `0.5071` | `0.4523` | `-0.0548` |
| KNN (k=7) | `0.4948` | `0.4202` | `-0.0746` |

> Across all four tabular classifiers, reducing features **decreased** performance — the full 57-feature set carries useful signal that SelectKBest with 15 features discards.

---

## Feature reduction findings

- **Original feature count**: 57 (from 60 raw CSV columns, excluding `length`, `filename`, `label`)
- **Reduced feature count**: 15 (SelectKBest, ANOVA F-score)
- **Result**: reducing features from 57 to 15 caused macro-F1 to decline across all four classifiers (LR: -0.1566, SVM: -0.1227, KNN: -0.0913, RF: -0.0827), showing that non-linear decision boundaries and distance metrics benefit from the full 57-dimensional acoustic representation.

---

## Genre confusion (audio/AI reflection)

Evidence from the executed confusion matrix on the 16-genre held-out test set (`SVM (RBF)`):
- **Strong separation**: **Metal**, **Classical**, **Blues**, and **Jazz** separate reliably once RMS loudness normalization removes era mastering bias between 2002 GTZAN masters and modern streaming recordings (`GaspardNW/Metal_RAW_AUDIO`).
- **Top pairwise confusions**: **Reggae → Hip-Hop** (4), **Pop → Electronic/EDM** (4), **Sufi & Qawwali → Pop** (3), **Soul & R&B → Rock** (3), **Rock → Blues** (3), **Religious (Bhajan) → Sufi & Qawwali** (3), **Country → Rock** (3), and **Trap → Hip-Hop** (2).
- **Acoustic explanation**: Reggae/Hip-Hop and Pop/Electronic share drum grooves and synth basslines; Rock shares guitar riffs with Blues and Country; Indian devotional vocals (`Bhajan`) share harmonic phrasing and traditional percussion with `Sufi & Qawwali`.

---

## Limitations

- Combining vintage 2002 GTZAN recordings with modern FMA, Jamendo, YouTube, and regional recordings introduces subtle codec/mastering differences despite RMS normalization.
- Feature extraction relies on fixed 30-second summary statistics; sequential spectrogram CNNs could better capture temporal structure.
- The song-similarity recommender uses cosine similarity on standardised features — musical similarity in the human sense is not guaranteed.

---

## Possible extensions

- Use Librosa to extract features directly from WAV files.
- Apply a CNN on mel-spectrogram images.
- Tune hyperparameters with GridSearchCV.
- Extend with a modern, larger dataset.

---

## References

See `CITATIONS.md` for full attribution.

- Tzanetakis & Cook (2002). *Musical genre classification of audio signals.* IEEE TSA 10(5).
- scikit-learn: Pedregosa et al., JMLR 12, 2011.
- GTZAN Kaggle page: https://www.kaggle.com/datasets/andradaolteanu/gtzan-dataset-music-genre-classification
