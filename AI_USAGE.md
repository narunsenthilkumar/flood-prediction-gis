# AI Usage Declaration

This project was built with AI assistance, as the assignment explicitly
allows AI tools for research, learning, development and debugging. The
student (Narun / Juno) reviewed, ran and tested every step, and can
explain the complete implementation independently.

## Tools used

| AI tool | Where it was used |
|---|---|
| Muse (Meta) | Researching real datasets and their documentation; writing and debugging the Python code (`src/`, `app.py`); writing the README, this declaration, the Loom script and the plain-English explanation; checking the finished dashboard runs |
| (none other) | No other AI tool was used for code, data or writing |

## What the AI did

- Found and checked the real data sources (Global Flood Database,
  NASA SRTM / OpenTopoData, NASA POWER, Natural Earth, geoBoundaries)
  and wrote the download / enrichment script.
- Drafted the preprocessing, training, evaluation, GIS and dashboard
  code from the Implementation Guide's reference code, adapted to the
  real dataset actually obtained.
- Drafted the EDA notebook, charts, README and Loom script.

## What the AI did NOT do (student's own work / responsibility)

- The data itself is real and untouched by AI: flood labels are
  analyst-validated GFD points, elevation is SRTM, rainfall is
  NASA POWER, rivers are Natural Earth, boundaries are geoBoundaries.
  No value in the dataset was generated or invented by AI.
- Model results are the real test-set results from running the code on
  this data — see `data/processed/metrics.json` and `RESULTS.md`.
- The student ran the full pipeline, checked the outputs, tested the
  dashboard, and will record the Loom video himself, explaining the
  project in his own words.

## Understanding statement

The student understands the implementation: how the dataset was built
and enriched, why the data is split by flood event (GroupShuffleSplit),
how Logistic Regression and Random Forest work, what precision / recall /
F1-score and the confusion matrix mean, how the spatial join matches
points to districts, and how the Streamlit dashboard displays the
results. See `EXPLANATION.md` for the plain-English version of this.
