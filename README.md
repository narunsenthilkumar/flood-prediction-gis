# Flood Prediction and GIS Using Machine Learning

> **Educational prototype.** This system estimates flood *susceptibility*
> (how likely a place is to flood, based on past events). It is **not** a
> scientifically validated real-time flood forecasting or operational
> disaster warning system, and must not be presented as one.

A machine-learning system that predicts flood susceptibility across India
from real historical flood observations, and shows the results on an
interactive map. Built for the LockTruth 72-hour assessment
(Flood Prediction and GIS Using Machine Learning).

## What it does

1. Takes **2,490 real locations** from **12 historical flood events**
   in India (2000–2017) — each location is labelled flooded (1) or not
   flooded (0) by analysts who checked satellite images.
2. Enriches every location with real terrain and weather data:
   elevation and slope from NASA's SRTM elevation model, 7-day
   pre-event rainfall from NASA POWER, and distance to the nearest
   major river from Natural Earth.
3. Trains and compares two models — **Logistic Regression** and
   **Random Forest** — and tests them on whole flood events the models
   have never seen.
4. Turns the best model's probabilities into risk levels
   (Low ≤ 0.33, Moderate 0.33–0.66, High > 0.66) and shows them on an
   interactive Folium map, joined to real Indian district boundaries.
5. Shows everything in a Streamlit dashboard.

## Results (real test-set results — no placeholders)

Test set = 3 whole flood events the models never trained on
(E1641, E4179, E4188), 749 locations. Train set = 1,741 locations
from the other 9 events.

| Model | Accuracy | Precision | Recall | F1-score |
|---|---|---|---|---|
| **Logistic Regression** (best, by F1) | 0.6542 | 0.6959 | 0.8560 | **0.7677** |
| Random Forest | 0.6729 | 0.7707 | 0.7260 | 0.7477 |

Confusion matrices (test set, [[not-flooded correct, false alarms],
[missed floods, flooded correct]]):

- Logistic Regression: [[62, 187], [72, 428]] — catches 86% of floods,
  but also raises many false alarms.
- Random Forest: [[141, 108], [137, 363]] — more balanced, but misses
  more real floods.

Predicted risk for all 2,490 locations (Logistic Regression):
**Low 408, Moderate 1,059, High 1,023.**

### What the data showed (EDA)

- Flooded places are lower and closer to rivers: mean elevation
  195 m (flooded) vs 392 m (not flooded); mean distance to a river
  20.2 km vs 42.1 km; median distance 5.7 km vs 27.4 km.
- Flooded places are slightly flatter: mean slope 0.57° vs 0.89°.
- Rainfall matters less than expected here (correlation with flooding
  only +0.04) because rainfall is measured per event, not per point.
- Strongest single signal is distance to the river (correlation −0.30
  with flooding). Random Forest agrees: feature importance —
  distance to river 0.41, elevation 0.30, slope 0.21, rainfall 0.09.
- Districts with the most high-risk points: Bhagalpur (251),
  Bandipore (102), Katihar (72), Sonitpur (61).

Full charts: `plots/` and `notebooks/eda.ipynb`.

## Dataset

All data is real and documented. Nothing is synthetic or randomly
generated. Full source notes, download commands and the sources that
were tried and rejected are in `data/raw/SOURCES.md`.

| Data | Source | File |
|---|---|---|
| Flood labels (flooded 0/1) | Global Flood Database validation points (Tellman et al. 2021, Cloud to Street / Dartmouth Flood Observatory) — analyst-classified Landsat points for 123 flood events | `data/raw/gfd_validation_points_2018_12_17.csv` |
| Event dates / causes | GFD quality-control database (same release) | `data/raw/gfd_qcdatabase_2019_08_01.csv` |
| Elevation + slope | NASA SRTM 90 m DEM via OpenTopoData API (free, no key) | fetched by `src/build_dataset.py` |
| Rainfall (7-day, before each event) | NASA POWER, PRECTOTCORR (free, no key) | fetched by `src/build_dataset.py` |
| Rivers | Natural Earth 10 m rivers & lake centerlines (public domain) | `data/raw/rivers/` |
| District boundaries | geoBoundaries India ADM2, 2021 (736 districts, ODbL 1.0) | `data/boundaries.geojson` |

Built dataset: `data/raw/flood_samples.csv` — 2,490 rows, 12 events.

| Column | Meaning |
|---|---|
| event_id | GFD event, e.g. E1641 (2000 Bihar floods) |
| event_date | Event start date |
| latitude, longitude | Real coordinates (EPSG:4326) |
| elevation_m | SRTM elevation in metres |
| slope_deg | Slope from the SRTM DEM around the point |
| rainfall_mm | NASA POWER 7-day rainfall before the event (per event) |
| distance_river_km | Distance to the nearest major river |
| flooded | 0 = not flooded, 1 = flooded (observed) |

Study area: India — Ganges, Brahmaputra and Godavari river basins.
Points are kept only if they fall inside an Indian district polygon,
and events with fewer than 30 points inside India are dropped
(see `src/build_dataset.py`, step 5). The unfiltered enriched file is
kept as `data/raw/flood_samples_all.csv`.

## Project structure

```
flood-prediction-gis/
├── app.py                    # Streamlit dashboard
├── flood_map.html            # Interactive Folium map (standalone)
├── requirements.txt
├── README.md
├── AI_USAGE.md               # AI tools used and where
├── EXPLANATION.md            # Plain-English explanation (for the video / interview)
├── RESULTS.md                # Verification record (real outputs)
├── data/
│   ├── raw/                  # Real downloaded data + SOURCES.md
│   │   ├── flood_samples.csv # Built dataset (2,490 rows)
│   │   └── cache/            # API caches (not committed)
│   ├── processed/            # cleaned_data.csv, predictions.csv,
│   │                         # metrics.json, district_summary.csv
│   └── boundaries.geojson    # India ADM2 districts
├── notebooks/
│   ├── eda.ipynb             # Executed EDA notebook (with outputs)
│   └── make_eda.py           # Builds the notebook
├── plots/                    # EDA charts + confusion matrices
├── src/
│   ├── build_dataset.py      # Downloads/enriches the real dataset
│   ├── data_preprocessing.py # Cleaning
│   ├── train.py              # Trains + compares both models
│   ├── evaluate.py           # Metrics + confusion-matrix plots
│   └── gis.py                # Spatial join + Folium map
├── models/
│   ├── logistic_regression.pkl
│   └── random_forest.pkl
└── docs/
    └── loom-script.md        # 5–7 minute video script
```

## Setup and usage

```bash
# 1. Create a virtual environment and install the packages
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt

# 2. Preprocess the data (the built dataset is already in data/raw/)
python src/data_preprocessing.py

# 3. Train and compare the models
python src/train.py

# 4. Evaluate (re-checks the metrics, draws confusion matrices)
python src/evaluate.py

# 5. GIS: spatial join to districts + interactive map
python src/gis.py

# 6. Run the dashboard (opens at http://localhost:8501)
streamlit run app.py
```

To rebuild the dataset from the raw sources (needs internet; hits the
free OpenTopoData and NASA POWER APIs, results are cached):

```bash
python src/build_dataset.py
```

To rebuild the EDA notebook:

```bash
pip install nbconvert ipykernel
python notebooks/make_eda.py
python -m jupyter nbconvert --to notebook --execute notebooks/eda.ipynb \
    --output eda.ipynb --ExecutePreprocessor.timeout=300
```

## How the models work (short version)

- **Logistic Regression** draws one straight-line boundary through the
  four features and turns the distance from that line into a flood
  probability. Simple, fast, easy to explain.
- **Random Forest** grows 200 decision trees on random subsets of the
  data and features, and averages their votes. Usually more accurate,
  harder to explain.
- Both were tested on **whole unseen flood events** (GroupShuffleSplit
  by `event_id`), not on random points — so the scores measure whether
  the model works on a *new* flood, not whether it memorised the old ones.
- The data is imbalanced (1,679 flooded vs 811 not flooded), so both
  models use `class_weight="balanced"`. Without it, a model can look
  good just by predicting "flooded" almost every time.
- **GIS spatial join:** each prediction point is matched to the district
  polygon it falls inside (`geopandas.sjoin`, predicate `"within"`).
  All 2,490 points matched a district (100%).

See `EXPLANATION.md` for the full plain-English version.

## Limitations (honest ones)

1. **Labels are sample points, not a flood map.** The GFD validation
   points are a few hundred analyst-checked points per event, not every
   flooded place. The model estimates susceptibility; it cannot prove
   a specific house will or will not flood.
2. **Only four features.** Soil type, land cover, drainage and dams are
   not in the model. Distance to the river dominates, so the model is
   weakest in flat areas far from a mapped major river.
3. **Rainfall is per event, not per point.** NASA POWER was too slow
   for 2,490 separate calls (~10–20 s each), so each event has one
   rainfall value at its centre. Real local rain varies within an event.
4. **Old events, clustered points.** Events are from 2000–2017 and
   points cluster around each event's river basin, so the model is
   strongest inside those basins and weaker in regions with no sampled
   event (e.g. much of south and west India).
5. **"Distance to river" uses major rivers only** (Natural Earth 10 m),
   so small streams and canals are missing — some points are up to
   148 km from a mapped major river.
6. **Modest accuracy.** On unseen events the best model scores 0.65
   accuracy and 0.77 F1. It is a useful prototype, not a warning system.

## Future improvements

- Add land cover (e.g. ESA WorldCover) and soil data as features.
- Add recent flood events (2018–2025) from the same GFD source.
- Fetch rainfall per point (or per small grid cell) with a faster
  gridded source such as CHIRPS, instead of one value per event.
- Add smaller rivers / streams to the distance feature.
- Try XGBoost and calibrated probabilities; tune the risk thresholds
  instead of using the guide's fixed 0.33 / 0.66.

## AI tools used

See `AI_USAGE.md`. In short: Muse helped write and debug the code and
docs; all data is real, all results are the real outputs of running
the code, and the student reviewed and tested every step.

## Submission checklist

- [x] Dataset downloaded and verified (2,490 rows, 12 events)
- [x] Data preprocessing completed
- [x] EDA completed with visualisations (`notebooks/eda.ipynb`, `plots/`)
- [x] At least two ML models trained (Logistic Regression + Random Forest)
- [x] Model evaluation completed (real metrics, confusion matrices)
- [x] Flood risk classification implemented (Low / Moderate / High)
- [x] GIS spatial join implemented (2,490/2,490 points matched)
- [x] Interactive map created (`flood_map.html`)
- [x] Dashboard developed and tested (`streamlit run app.py`, verified)
- [x] README file completed
- [ ] Loom video recorded — script ready in `docs/loom-script.md`
- [ ] GitHub repository submitted — repo is ready to push (see below)

## GitHub

```bash
cd flood-prediction-gis
git init
git add .
git commit -m "Flood Prediction and GIS using Machine Learning - LockTruth assessment"
# Create an empty repo on GitHub, then:
git remote add origin https://github.com/<username>/<repo>.git
git branch -M main
git push -u origin main
```
