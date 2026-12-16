# Explaining this project — in plain, simple English

Read this before you record the Loom video or answer questions about
the project. Everything here is true about the code in this repo.

## The project in 3 lines

1. I took 2,490 real places from 12 real floods in India, and for each
   place I recorded whether it flooded or not.
2. I trained two machine-learning models to guess "will this place
   flood?" from four things: elevation, slope, rainfall, and distance
   to the nearest river.
3. I put the guesses on an interactive map of India, coloured green,
   orange and red, inside a dashboard anyone can open in a browser.

## What each file does

- `src/build_dataset.py` — builds the dataset from real sources. It
  reads the flood points, then asks free public APIs for the elevation
  (SRTM), the rainfall (NASA POWER) and measures the distance to the
  nearest river. It also keeps only the points inside India.
- `src/data_preprocessing.py` — cleans the data: removes duplicates,
  checks the coordinates are valid, fills any missing value with the
  median of the same flood event.
- `src/train.py` — trains Logistic Regression and Random Forest, tests
  them, picks the best one, and scores every place with a flood
  probability and a risk level.
- `src/evaluate.py` — re-checks both models and draws the confusion
  matrices (the 2×2 tables that show what the model got right and wrong).
- `src/gis.py` — turns the points into a map: it joins each point to
  its district and builds the interactive Folium map.
- `app.py` — the Streamlit dashboard: counts, map, filters, model
  scores, charts and the project details.
- `notebooks/eda.ipynb` — the exploration: charts that show how
  elevation, slope, rainfall and river distance relate to flooding.

## How Logistic Regression works (3 lines)

1. It draws one straight boundary through the four features — on one
   side it predicts "flood", on the other "no flood".
2. How far a place is from that boundary becomes a probability
   between 0 and 1.
3. It is simple and easy to explain, which is why it is the baseline —
   and in this project it actually won, with F1-score 0.77.

## How Random Forest works (3 lines)

1. It grows 200 decision trees. Each tree asks yes/no questions like
   "is the elevation below 100 m?" and "is the river closer than 10 km?"
2. Each tree votes flood or no flood, and the majority wins.
3. It is usually more accurate than one straight line, but here it
   scored slightly lower (F1-score 0.75) and is harder to explain.

## How the spatial join works

1. Every prediction is a point with a latitude and longitude.
2. The district boundaries are polygons — shapes on the map.
3. The spatial join asks, for each point, "which polygon contains this
   point?" and writes that district's name next to the point.
4. All 2,490 points matched a district — 100%.

## What the metrics mean

- **Accuracy (0.65 for the best model):** out of 100 test places, it
  got 65 right. Sounds low — but the test is hard on purpose (see below).
- **Precision (0.70):** when the model says "flood", it is right
  70% of the time. The other 30% are false alarms.
- **Recall (0.86):** out of all the places that really flooded, it
  caught 86%. Missing a flood is worse than a false alarm, so high
  recall matters.
- **F1-score (0.77):** one number that balances precision and recall.
  This is the number I used to pick the best model.
- **Confusion matrix [[62, 187], [72, 428]]:** 62 dry places correctly
  called dry, 187 dry places wrongly called flood, 72 floods missed,
  428 floods correctly caught.

## Why the scores are not higher — and why the test is fair

The test set is three whole flood events the model never saw
(E1641, E4179, E4188). That is much harder than a random split,
because the model cannot just memorise places near the training
points. It has to generalise to a new flood in a new place.
Also, flooded and non-flooded points sit very close together in the
same floodplain, and only four features describe them — so some
places genuinely look alike but flooded anyway. That is the honest
reason the accuracy is 0.65, not 0.95.

## The risk levels

The best model's probability is turned into a colour:
0.00–0.33 = Low (green), 0.33–0.66 = Moderate (orange),
above 0.66 = High (red). Counts: Low 408, Moderate 1,059, High 1,023.

## Two limitations — and what to say if asked

**1. "Why is the accuracy only 0.65?"**
"Because I tested on whole unseen flood events, not random points,
and I only used four features. Flooded and dry points in the same
floodplain look very similar. The model still catches 86% of real
floods, which is the important part for a warning-style tool."

**2. "Is this a real flood warning system?"**
"No — it is an educational prototype. The labels are sample points
from 16 events between 2000 and 2017, rainfall is one value per event,
and only major rivers are mapped. It shows which areas are more
susceptible; it does not predict a specific flood on a specific day."

**If asked about the data:** "The flood labels are analyst-validated
points from the Global Flood Database — real satellite-checked points,
not generated data. Elevation is NASA SRTM, rainfall is NASA POWER,
rivers are Natural Earth, districts are geoBoundaries. The full
sources are in data/raw/SOURCES.md."

**If asked about AI tools:** "I used Muse to help write and debug the
code and the documentation. The data is real, the results are the real
outputs of running the code, and I ran and checked every step myself.
The full declaration is in AI_USAGE.md."
