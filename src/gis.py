"""
GIS implementation (Implementation Guide section 12).

  1. Turns the model predictions into a GeoDataFrame (points with
     latitude/longitude, CRS EPSG:4326 - the standard lat/lon system).
  2. Loads the real administrative boundaries: geoBoundaries India
     ADM2 districts, data/boundaries.geojson (736 districts, 2021,
     ODbL 1.0, source: lgdirectory.gov.in).
  3. Performs the spatial join: each prediction point is matched to
     the district polygon it falls inside (predicate="within").
     This is the required GIS spatial operation.
  4. Builds the interactive Folium map (flood_map.html): district
     boundaries, plus a colour-coded circle for every location -
     green Low, orange Moderate, red High - with a popup showing
     risk, model probability, elevation, slope, rainfall and
     distance to the nearest river.
  5. Prints a per-district summary (how many high-risk points each
     district has) to data/processed/district_summary.csv.

Run:  python src/gis.py
"""

import os

import folium
import geopandas as gpd
import pandas as pd
from shapely.geometry import Point

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COLOR_MAP = {"Low": "green", "Moderate": "orange", "High": "red"}


def main():
    df = pd.read_csv(os.path.join(BASE, "data", "processed", "predictions.csv"))
    geometry = [Point(xy) for xy in zip(df["longitude"], df["latitude"])]
    gdf = gpd.GeoDataFrame(df, geometry=geometry, crs="EPSG:4326")
    print(f"Predictions as GeoDataFrame: {len(gdf)} points, CRS {gdf.crs}")

    boundaries = gpd.read_file(os.path.join(BASE, "data", "boundaries.geojson"))
    print(f"Boundaries loaded: {len(boundaries)} districts, CRS {boundaries.crs}")
    print(f"Boundary columns: {list(boundaries.columns)}")

    # Spatial join: which district is each point inside?
    joined = gpd.sjoin(gdf, boundaries, how="left", predicate="within")
    matched = int(joined["shapeName"].notna().sum())
    print(f"Spatial join: {matched}/{len(joined)} points matched to a district "
          f"({matched / len(joined) * 100:.1f}%)")
    unmatched = joined[joined["shapeName"].isna()]
    if len(unmatched):
        print("Points with no district match (outside the ADM2 polygons, "
              "e.g. border river basins):", len(unmatched))

    district_col = "shapeName"
    summary = (joined.dropna(subset=[district_col])
               .groupby(district_col)["risk"]
               .value_counts().unstack(fill_value=0))
    for col in ["Low", "Moderate", "High"]:
        if col not in summary.columns:
            summary[col] = 0
    summary["Total"] = summary[["Low", "Moderate", "High"]].sum(axis=1)
    summary = summary.sort_values("High", ascending=False)
    summary.to_csv(os.path.join(BASE, "data", "processed", "district_summary.csv"))
    print("\nTop 10 districts by high-risk points:")
    print(summary.head(10).to_string())

    joined.to_csv(os.path.join(BASE, "data", "processed", "predictions_with_district.csv"),
                  index=False)

    # Interactive map.
    centre = [df["latitude"].mean(), df["longitude"].mean()]
    flood_map = folium.Map(location=centre, zoom_start=5)
    folium.GeoJson(boundaries, name="Administrative Boundaries (Districts)",
                   style_function=lambda x: {"fillOpacity": 0, "weight": 0.5,
                                             "color": "grey"}).add_to(flood_map)
    for _, row in df.iterrows():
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
                            popup=popup).add_to(flood_map)
    out = os.path.join(BASE, "flood_map.html")
    flood_map.save(out)
    print(f"\nMap created successfully! Saved to {out}")


if __name__ == "__main__":
    main()
