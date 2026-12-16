"""
Flood Prediction & GIS Dashboard (Implementation Guide section 13).

Streamlit dashboard showing:
  - Total / Low / Moderate / High location counts
  - Interactive Folium map with flood susceptibility categories
  - Risk-category filters
  - Model performance comparison (Logistic Regression vs Random Forest)
  - Dataset preview
  - Elevation and slope distributions, flood occurrence charts
  - Project details, limitations, data sources and AI tools used

Run:  streamlit run app.py   (opens at http://localhost:8501)
"""

import json
import os

import folium
import pandas as pd
import streamlit as st
from streamlit_folium import st_folium

BASE = os.path.dirname(os.path.abspath(__file__))
COLOR_MAP = {"Low": "green", "Moderate": "orange", "High": "red"}

st.set_page_config(page_title="Flood Prediction & GIS Dashboard", layout="wide")
st.title("Flood Prediction & GIS Dashboard")
st.markdown(
    "An interactive dashboard for visualising flood susceptibility using "
    "Machine Learning and GIS. Predictions come from a Random Forest / "
    "Logistic Regression model trained on real Global Flood Database "
    "validation points across India, enriched with SRTM elevation, "
    "NASA POWER rainfall and distance to the nearest river.")

df = pd.read_csv(os.path.join(BASE, "data", "processed", "predictions.csv"))
with open(os.path.join(BASE, "data", "processed", "metrics.json")) as f:
    metrics = json.load(f)

# Summary counts -----------------------------------------------------------
col1, col2, col3, col4 = st.columns(4)
col1.metric("Total Locations", len(df))
col2.metric("Low Risk", int((df["risk"] == "Low").sum()))
col3.metric("Moderate Risk", int((df["risk"] == "Moderate").sum()))
col4.metric("High Risk", int((df["risk"] == "High").sum()))

# Filters ------------------------------------------------------------------
st.sidebar.header("Filters")
selected_risk = st.sidebar.multiselect(
    "Select Risk Category", options=["Low", "Moderate", "High"],
    default=["Low", "Moderate", "High"])
selected_events = st.sidebar.multiselect(
    "Select Flood Event", options=sorted(df["event_id"].unique()),
    default=sorted(df["event_id"].unique()))
filtered_df = df[df["risk"].isin(selected_risk)
                 & df["event_id"].isin(selected_events)]

# Interactive map ----------------------------------------------------------
st.subheader("Interactive Flood Susceptibility Map")
if len(filtered_df):
    centre = [filtered_df["latitude"].mean(), filtered_df["longitude"].mean()]
    m = folium.Map(location=centre, zoom_start=5)
    for _, row in filtered_df.iterrows():
        colour = COLOR_MAP[row["risk"]]
        popup = (f"Risk: <b>{row['risk']}</b><br>"
                 f"Probability: {row['flood_probability']:.2f}<br>"
                 f"Elevation: {row['elevation_m']} m<br>"
                 f"Slope: {row['slope_deg']:.2f}°<br>"
                 f"Rainfall (7-day): {row['rainfall_mm']} mm<br>"
                 f"Distance to river: {row['distance_river_km']} km<br>"
                 f"Observed: {'Flooded' if row['flooded'] == 1 else 'Not flooded'}"
                 f" (event {row['event_id']})")
        folium.CircleMarker(location=[row["latitude"], row["longitude"]],
                            radius=5, color=colour, fill=True,
                            fill_color=colour, fill_opacity=0.8,
                            popup=popup).add_to(m)
    st_folium(m, width=700, height=500)
else:
    st.info("No locations match the selected filters.")

st.warning("This is an educational prototype for flood susceptibility "
           "estimation. It is not an official flood warning system.")

# Risk distribution ---------------------------------------------------------
st.subheader("Risk Distribution")
st.bar_chart(df["risk"].value_counts().reindex(["Low", "Moderate", "High"]))

# Model performance ---------------------------------------------------------
st.subheader("Model Performance Comparison")
perf_rows = []
for key, label in [("logistic_regression", "Logistic Regression"),
                   ("random_forest", "Random Forest")]:
    if key in metrics:
        perf_rows.append({"Model": label, **metrics[key]})
perf = pd.DataFrame(perf_rows)
cols = ["Model", "accuracy", "precision", "recall", "f1_score"]
st.dataframe(perf[[c for c in cols if c in perf.columns]], hide_index=True)
if "best_model" in metrics:
    best_label = {"logistic_regression": "Logistic Regression",
                  "random_forest": "Random Forest"}[metrics["best_model"]]
    st.markdown(f"**Best model (by F1-score, then recall): {best_label}** "
                f"- its probabilities drive the risk map above.")
st.markdown("Test set = whole flood events the models never saw during "
            "training (GroupShuffleSplit by event_id), so these scores "
            "measure generalisation to a new flood, not memorisation.")

# Dataset preview -----------------------------------------------------------
st.subheader("Prediction Results")
st.dataframe(filtered_df)
st.subheader("Dataset Preview")
st.dataframe(df.head(20))

# Distributions --------------------------------------------------------------
st.subheader("Elevation and Slope Distributions")
st.markdown("**Elevation (m) by observed flood outcome**")
st.bar_chart(df.groupby("flooded")["elevation_m"].mean())
st.markdown("**Slope (degrees) by observed flood outcome**")
st.bar_chart(df.groupby("flooded")["slope_deg"].mean())
st.subheader("Flood Occurrence by Event")
st.bar_chart(df.groupby("event_id")["flooded"].sum())

# Project details -------------------------------------------------------------
st.subheader("Project Details")
st.markdown("""
- **Data sources:** Global Flood Database validation points (Tellman et al.
  2021, Cloud to Street / Dartmouth Flood Observatory); elevation and slope
  from NASA SRTM via OpenTopoData; rainfall from NASA POWER (PRECTOTCORR,
  7-day total before each event); rivers from Natural Earth 10m;
  districts from geoBoundaries India ADM2 (2021).
- **Models:** Logistic Regression and Random Forest, compared on accuracy,
  precision, recall, F1-score and confusion matrix.
- **GIS:** points in EPSG:4326, spatial join to district polygons,
  Folium interactive map (green Low / orange Moderate / red High).
- **AI tools used:** Muse (code generation, debugging and explanation),
  with the student reviewing and testing every step. See AI_USAGE.md.
- **Limitations:**
  1. Flood labels are analyst-validated sample points from 16 flood
     events (2000-2018), not a complete map of every flooded place, so
     the model estimates susceptibility, it does not prove a place
     will flood.
  2. Rainfall is the NASA POWER value for the point's 0.25-degree grid
     cell, not a rain gauge at the exact spot, and only four terrain /
     weather features are used - soil, land cover and drainage are
     not in the model.
  3. Validation points cluster around each event, so the model is
     strongest inside those river basins and weaker in regions with
     no sampled event.
- **Future improvements:** add land cover and soil data, more recent
  flood events, and live rainfall from a weather API.
""")
