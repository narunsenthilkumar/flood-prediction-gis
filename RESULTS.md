# Verification record

How this project was checked, and the real numbers it produced.
Run on 15 Dec 2026 on the build machine (Python 3.12, venv in
`~/workspace/locktruth-flood-prediction/venv`).

## 1. Dataset — `python src/build_dataset.py`

- Source files downloaded OK: GFD validation points (33,141 rows),
  GFD QC database (913 events), geoBoundaries India ADM2 simplified
  (735 districts), Natural Earth 10 m rivers.
- Labels: 4,241 India-region validation points, 16 events,
  flooded 2,831 / non-flooded 1,410.
- Elevation: 21,205 OpenTopoData SRTM90m lookups, 0 missing.
- Rainfall: NASA POWER PRECTOTCORR 7-day totals for all 16 events,
  range 4.6–264.7 mm.
  - Note: per-point POWER calls were tried first and abandoned — the
    API takes ~10–20 s per call. Rainfall is therefore one real value
    per event (at the event centroid). Documented in `SOURCES.md`.
- Distance to river: Natural Earth rivers, range 0–165 km.
- India filter (spatial join to ADM2 districts): 2,511 points inside
  India; events with <30 points dropped (E3162, E3696, E4272, E4339).
- **Final dataset: `data/raw/flood_samples.csv` — 2,490 rows, 12 events,
  flooded 1,679 / non-flooded 811, 0 missing values, 0 duplicates.**

## 2. Preprocessing — `python src/data_preprocessing.py`

- Ran clean. Output: `data/processed/cleaned_data.csv`, 2,490 rows.

## 3. Training — `python src/train.py`

- Split: GroupShuffleSplit by `event_id`, test_size 0.2, seed 42.
- Train: 1,741 locations, 9 events. Test: 749 locations, 3 unseen
  events (E1641, E4179, E4188).
- **Logistic Regression: accuracy 0.6542, precision 0.6959,
  recall 0.8560, F1 0.7677, CM [[62, 187], [72, 428]]**
- **Random Forest: accuracy 0.6729, precision 0.7707, recall 0.7260,
  F1 0.7477, CM [[141, 108], [137, 363]]**
- Best model by F1, then recall: Logistic Regression.
- Risk counts (all 2,490 locations): Low 408, Moderate 1,059, High 1,023.
- Models saved: `models/logistic_regression.pkl`,
  `models/random_forest.pkl` (13 MB).

## 4. Evaluation — `python src/evaluate.py`

- Re-ran both saved models on the identical test split: metrics match
  training exactly (see `data/processed/metrics.json`).
- Confusion-matrix plots saved: `plots/confusion_matrix_*.png`.
- One bug found and fixed during verification: `evaluate.py` was
  overwriting `metrics.json` without the best-model/test-set info.
  Fixed to merge, re-ran, verified the file now contains all keys.

## 5. GIS — `python src/gis.py`

- GeoDataFrame: 2,490 points, CRS EPSG:4326.
- Boundaries: 735 districts, CRS EPSG:4326.
- **Spatial join: 2,490/2,490 points matched to a district (100%).**
- District summary saved: `data/processed/district_summary.csv`.
  Most high-risk points: Bhagalpur 251, Bandipore 102, Katihar 72.
- Map saved: `flood_map.html` (9.7 MB, boundaries + 2,490 markers).

## 6. EDA — `notebooks/eda.ipynb` (executed)

- Notebook executed end-to-end with nbconvert, no errors.
- 9 charts saved in `plots/`: flooded vs non-flooded, elevation and
  slope histograms, elevation/slope/rainfall/distance vs flood,
  correlation heatmap, risk distribution.
- Key findings: flooded mean elevation 195 m vs 392 m; flooded mean
  river distance 20.2 km vs 42.1 km; correlation with flooding:
  distance to river −0.30, elevation −0.15, slope −0.06, rainfall +0.04.

## 7. Dashboard — `streamlit run app.py`

- Server started, root URL returned HTTP 200.
- Headless AppTest run: **no exception**. Title, all 4 metric cards
  (Total 2,490 / Low 408 / Moderate 1,059 / High 1,023) and all 8
  subheaders rendered (map, risk distribution, model comparison,
  prediction results, dataset preview, distributions, flood by event,
  project details).

## 8. Git

- `git init` done in `flood-prediction-gis/`. Ready to push; **not
  pushed** — no GitHub repo/credentials were confirmed.

## Still to do (for Juno)

1. Create the GitHub repo and push (commands in README).
2. Record the 5–7 minute Loom video using `docs/loom-script.md`.
3. Submit the GitHub link + Loom link before **Thu 17 Dec, 3 PM IST**.
