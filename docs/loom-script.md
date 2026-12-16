# Loom video script — Flood Prediction and GIS (5–7 minutes)

Record in one take if you can, showing the dashboard on screen.
Speak slowly and simply. Times are a guide — aim for about 6 minutes.

## 0:00–1:00 — Problem and objective (show the README / dashboard title)

"Hi, I'm Narun. This is my project: Flood Prediction and GIS using
Machine Learning.

Flooding damages lives, homes, farms and roads. If we can tell in
advance which areas are most likely to flood, people can prepare.

So I built a system that looks at past floods and predicts flood
susceptibility — low, moderate or high — for places across India, and
shows the result on an interactive map. It is an educational
prototype, not a real warning system."

## 1:00–2:00 — Dataset and preprocessing (show flood_samples.csv / SOURCES.md)

"The data is real — nothing is generated. The flood labels come from
the Global Flood Database: analysts checked satellite images for 123
flood events and marked points as flooded or not flooded. I used the
events affecting India — 12 events from 2000 to 2017, 2,490 places,
1,679 flooded and 811 not flooded.

Then I added four features for every place: elevation and slope from
NASA's SRTM elevation model, 7-day rainfall before the event from
NASA POWER, and distance to the nearest major river from Natural Earth.

In preprocessing I removed duplicates, checked every coordinate is
valid, and checked for missing values — there were none. The cleaning
code is in src/data_preprocessing.py."

## 2:00–3:30 — Machine learning and evaluation (show metrics / confusion matrices)

"I trained two models: Logistic Regression, which is a simple baseline,
and Random Forest, which is 200 decision trees voting together.

The important part is how I tested them. I did not split the data
randomly — I split it by flood event. The test set is three whole
flood events the models never saw, 749 places. That tests whether the
model works on a new flood, not whether it memorised old ones.

Logistic Regression won, with an F1-score of 0.77, accuracy 0.65,
precision 0.70 and recall 0.86. Random Forest got F1 0.75.
So the best model catches 86% of real floods — 428 out of 500 in the
test set — but it also gives false alarms, which is why the accuracy
is not higher. Flooded and dry places in the same floodplain look very
similar with only four features.

The code is in src/train.py and the confusion matrices are in plots."

## 3:30–5:30 — GIS and dashboard demo (show the Streamlit dashboard live)

"For GIS, every prediction is a point with latitude and longitude.
I joined each point to its district using a spatial join with real
geoBoundaries district polygons — all 2,490 points matched a district.

Then I turned the model's probability into risk: below 0.33 is Low,
green; 0.33 to 0.66 is Moderate, orange; above 0.66 is High, red.
[Click around the map.] You can zoom, click a point to see its
elevation, slope, rainfall, river distance and probability, and filter
by risk level. [Filter to High only.]

The dashboard shows the counts: 408 low, 1,059 moderate and
1,023 high-risk places. The districts with the most high-risk points
are Bhagalpur, Bandipore and Katihar. The EDA showed flooded places
are lower and closer to rivers — on average 195 metres elevation and
20 kilometres from a river, against 392 metres and 42 kilometres for
places that did not flood."

## 5:30–6:30 — AI tools, challenges, limitations (show AI_USAGE.md / README)

"I used Muse, an AI assistant, to help write and debug the code and
the documentation. The data is real, the results are the real outputs
of running the code, and I ran and checked every step myself.

Two challenges: first, the NASA rainfall API was too slow for one
call per place, so rainfall is one real value per event, measured at
the event centre. Second, some flood events crossed the border, so I
kept only the points inside Indian districts.

Limitations: the labels are sample points, not a complete flood map;
I only used four features — no soil or land-cover data; and the events
are from 2000 to 2017, so the model is strongest in the river basins
it was trained on. In future I would add land cover, recent events
and rainfall per point.

Thank you — the full code, data sources and results are in the GitHub
repo linked with this video."
