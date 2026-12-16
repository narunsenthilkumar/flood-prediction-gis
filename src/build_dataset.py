"""
Build the project dataset from REAL, documented sources (no synthetic data).

Step 1 - Flood labels (real, analyst-validated):
    Global Flood Database (GFD) validation points
    (Tellman et al. 2021, Cloud to Street / Dartmouth Flood Observatory).
    File: data/raw/gfd_validation_points_2018_12_17.csv
    Each row is a point an analyst classified from Landsat imagery for one
    of 123 GFD flood events: validation = 1 means the point was flooded,
    validation = 0 means it was not flooded. Points coded -99 / 99 / blank
    (cloud / unsure) are dropped.
    We keep the 16 events whose validation points fall inside India
    (lat 17.1-36.7, lon 68.0-93.9). Event dates / causes come from the GFD
    quality-control database: data/raw/gfd_qcdatabase_2019_08_01.csv
    (same GFD release, DFO event IDs match on `ID` / `dfoID`).

Step 2 - Elevation + slope (real SRTM digital elevation model):
    OpenTopoData API, dataset srtm90m (NASA SRTM 90 m DEM).
    Elevation is read at the point itself. Slope is derived from the same
    real DEM: elevation is also read 0.01 degrees (~1.1 km) north, south,
    east and west of the point, and slope is the steepest gradient
    (arctan of rise over horizontal distance). No random numbers anywhere.

Step 3 - Rainfall (real NASA POWER satellite/reanalysis data):
    NASA POWER Daily API, parameter PRECTOTCORR (precipitation, corrected).
    For each flood event we take the 7-day rainfall total ending on the
    event's start (Began) date - the pre-event rain that drives the flood.
    Rainfall is an EVENT-level feature: one real POWER value per event,
    measured at the event centroid (the mean latitude/longitude of that
    event's validation points). Per-point POWER calls were tried first
    and abandoned: the API takes ~10-20 s per point, so 4,241 points
    would have taken many hours. The event-level value is the real
    measured rainfall for that flood; it varies between events, while
    elevation, slope and river distance vary between points.

Step 4 - Distance to river (real river lines):
    Natural Earth 10m rivers & lake centerlines (public domain).
    Distance from each point to the nearest river line, computed in metres
    (EPSG:3857) with GeoPandas and converted to kilometres.

Step 5 - Study area (India only):
    The GFD validation file covers the whole world, and the events
    affecting India include floods that crossed the border from
    Bangladesh, Nepal and Pakistan. A point is kept only if it falls
    inside an Indian district polygon (geoBoundaries India ADM2,
    data/boundaries.geojson) - this is itself a spatial join, done
    here so the study area is exactly India. Events left with fewer
    than 30 points inside India are dropped. The unfiltered enriched
    file is kept as data/raw/flood_samples_all.csv for transparency;
    data/raw/flood_samples.csv is the India-only file used by the
    rest of the project.

Output: data/raw/flood_samples.csv with exactly the columns in the
Implementation Guide:
    event_id, event_date, latitude, longitude, elevation_m, slope_deg,
    rainfall_mm, distance_river_km, flooded

API results are cached in data/raw/cache/ so re-running this script does
not re-download anything. If an API call fails after retries, the script
stops with an error instead of inventing a value.
"""

import json
import math
import os
import time
from datetime import datetime, timedelta

import geopandas as gpd
import pandas as pd
import requests
from shapely.geometry import Point

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(BASE, "data", "raw")
CACHE = os.path.join(RAW, "cache")
OPENTOPO_URL = "https://api.opentopodata.org/v1/srtm90m"
POWER_URL = "https://power.larc.nasa.gov/api/temporal/daily/point"

os.makedirs(CACHE, exist_ok=True)


def load_json_cache(name):
    path = os.path.join(CACHE, name)
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return {}


def save_json_cache(name, data):
    with open(os.path.join(CACHE, name), "w") as f:
        json.dump(data, f)


# ---------------------------------------------------------------- labels
def build_labels():
    """Real flooded / non-flooded points from the GFD validation file."""
    val = pd.read_csv(os.path.join(RAW, "gfd_validation_points_2018_12_17.csv"))
    val = val[val["validation"].isin([0.0, 1.0])].copy()
    # Keep points inside India (the GFD events affecting India).
    val = val[(val["point_lat"] >= 8) & (val["point_lat"] <= 37)
              & (val["point_lon"] >= 68) & (val["point_lon"] <= 97)].copy()
    qc = pd.read_csv(os.path.join(RAW, "gfd_qcdatabase_2019_08_01.csv"))
    qc = qc.set_index("ID")[["Began", "Ended", "Country", "MainCause", "Severity"]]
    rows = []
    for _, r in val.iterrows():
        event_id = int(r["dfoID"])
        if event_id not in qc.index:
            continue
        info = qc.loc[event_id]
        rows.append({
            "event_id": f"E{event_id}",
            "event_date": pd.to_datetime(info["Began"]).strftime("%Y-%m-%d"),
            "event_end": pd.to_datetime(info["Ended"]).strftime("%Y-%m-%d"),
            "event_country": info["Country"],
            "event_cause": info["MainCause"],
            "latitude": float(r["point_lat"]),
            "longitude": float(r["point_lon"]),
            "flooded": int(r["validation"]),
        })
    df = pd.DataFrame(rows).drop_duplicates(subset=["latitude", "longitude"])
    df.to_csv(os.path.join(RAW, "gfd_india_validation_points.csv"), index=False)
    print(f"Labels: {len(df)} points, {len(df['event_id'].unique())} events, "
          f"flooded={int(df['flooded'].sum())}, non-flooded={int((df['flooded'] == 0).sum())}")
    return df


# ------------------------------------------------------- elevation + slope
def fetch_elevations(locations):
    """OpenTopoData SRTM90m, batched 100 locations per request, with cache."""
    cache = load_json_cache("elevation.json")
    todo = [loc for loc in locations if f"{loc[0]:.5f},{loc[1]:.5f}" not in cache]
    print(f"Elevation: {len(locations)} locations, {len(todo)} to fetch "
          f"({len(cache)} cached)")
    for i in range(0, len(todo), 100):
        batch = todo[i:i + 100]
        loc_str = "|".join(f"{la:.5f},{lo:.5f}" for la, lo in batch)
        for attempt in range(3):
            try:
                resp = requests.get(OPENTOPO_URL,
                                    params={"locations": loc_str}, timeout=60)
                resp.raise_for_status()
                for res in resp.json()["results"]:
                    key = f"{res['location']['lat']:.5f},{res['location']['lng']:.5f}"
                    cache[key] = res["elevation"]
                break
            except Exception as e:  # noqa: BLE001 - retry, then fail loudly
                print(f"  elevation batch {i} attempt {attempt + 1} failed: {e}")
                time.sleep(5)
        else:
            raise RuntimeError("OpenTopoData failed after 3 attempts - stopping "
                               "instead of inventing elevations.")
        save_json_cache("elevation.json", cache)
        if (i // 100) % 10 == 0:
            print(f"  elevation batches done: {i // 100 + 1}")
    save_json_cache("elevation.json", cache)
    return [cache[f"{la:.5f},{lo:.5f}"] for la, lo in locations]


def add_elevation_slope(df):
    """Elevation at each point + slope from the real DEM around the point."""
    offset = 0.01  # ~1.1 km
    locs, index = [], []
    for i, r in df.iterrows():
        lat, lon = r["latitude"], r["longitude"]
        for dlat, dlon in [(0, 0), (offset, 0), (-offset, 0),
                           (0, offset), (0, -offset)]:
            locs.append((round(lat + dlat, 5), round(lon + dlon, 5)))
            index.append(i)
    elevs = fetch_elevations(locs)
    elev_map = {}
    for idx, e in zip(index, elevs):
        elev_map.setdefault(idx, []).append(e)
    elevations, slopes = [], []
    for i, r in df.iterrows():
        c, n, s, e_, w = elev_map[i]
        elevations.append(c)
        if c is None:
            slopes.append(None)
            continue
        # Horizontal distance of the 0.01-degree step, in metres.
        dy = 111320 * offset
        dx = 111320 * math.cos(math.radians(r["latitude"])) * offset
        gradients = []
        for other, dist in [(n, dy), (s, dy), (e_, dx), (w, dx)]:
            if other is not None:
                gradients.append(abs(other - c) / dist)
        slopes.append(math.degrees(math.atan(max(gradients))) if gradients else 0.0)
    df["elevation_m"] = elevations
    df["slope_deg"] = slopes
    missing = int(df["elevation_m"].isna().sum())
    print(f"Elevation done. Missing elevations: {missing} "
          f"(filled with the event median in preprocessing, if any)")
    return df


# -------------------------------------------------------------- rainfall
def fetch_rainfall(event_date, lat_cell, lon_cell):
    """NASA POWER 7-day PRECTOTCORR total ending on the event start date."""
    cache = load_json_cache("rainfall.json")
    key = f"{event_date}|{lat_cell:.2f}|{lon_cell:.2f}"
    if key in cache:
        return cache[key]
    end = datetime.strptime(event_date, "%Y-%m-%d")
    start = end - timedelta(days=6)
    params = {
        "parameters": "PRECTOTCORR", "community": "RE",
        "longitude": lon_cell, "latitude": lat_cell,
        "start": start.strftime("%Y%m%d"), "end": end.strftime("%Y%m%d"),
        "format": "JSON",
    }
    for attempt in range(3):
        try:
            resp = requests.get(POWER_URL, params=params, timeout=60)
            resp.raise_for_status()
            series = resp.json()["properties"]["parameter"]["PRECTOTCORR"]
            total = sum(v for v in series.values() if v is not None and v >= 0)
            cache[key] = round(float(total), 2)
            save_json_cache("rainfall.json", cache)
            return cache[key]
        except Exception as e:  # noqa: BLE001
            print(f"  rainfall {key} attempt {attempt + 1} failed: {e}")
            time.sleep(5)
    raise RuntimeError(f"NASA POWER failed for {key} after 3 attempts - "
                       "stopping instead of inventing rainfall.")


def add_rainfall(df):
    """7-day pre-event rainfall, one real NASA POWER value per event
    (measured at the event centroid)."""
    events = df.groupby("event_id").agg(
        event_date=("event_date", "first"),
        lat=("latitude", "mean"), lon=("longitude", "mean")).reset_index()
    print(f"Rainfall: {len(events)} events to fetch (one POWER call each)")
    rain = {}
    for _, r in events.iterrows():
        rain[r["event_id"]] = fetch_rainfall(
            r["event_date"], round(float(r["lat"]), 2), round(float(r["lon"]), 2))
        print(f"  {r['event_id']} ({r['event_date']}, "
              f"{r['lat']:.2f}, {r['lon']:.2f}): {rain[r['event_id']]} mm")
    df["rainfall_mm"] = df["event_id"].map(rain)
    print(f"Rainfall done. Range: {df['rainfall_mm'].min():.1f}-"
          f"{df['rainfall_mm'].max():.1f} mm (7-day total)")
    return df


# --------------------------------------------------------- distance river
def add_distance_river(df):
    """Distance (km) to the nearest Natural Earth river centerline."""
    rivers = gpd.read_file(os.path.join(
        RAW, "rivers", "ne_10m_rivers_lake_centerlines.shp"))
    points = gpd.GeoDataFrame(
        df, geometry=[Point(xy) for xy in zip(df["longitude"], df["latitude"])],
        crs="EPSG:4326")
    points_m = points.to_crs("EPSG:3857")
    rivers_m = rivers.to_crs("EPSG:3857")
    nearest = gpd.sjoin_nearest(points_m, rivers_m, how="left",
                                distance_col="dist_m")
    # sjoin_nearest can return two rows for one point when two rivers
    # are exactly tied for nearest - keep the smallest distance per point.
    dist = nearest["dist_m"].groupby(level=0).min().reindex(df.index)
    df["distance_river_km"] = (dist.values / 1000.0).round(2)
    print(f"Distance to river done. Range: {df['distance_river_km'].min():.2f}-"
          f"{df['distance_river_km'].max():.2f} km")
    return df


def restrict_to_india(df):
    """Keep only points inside an Indian district (spatial join with
    geoBoundaries ADM2), and drop events with <30 points left inside
    India. The full enriched file is saved first for transparency."""
    out_cols = ["event_id", "event_date", "latitude", "longitude",
                "elevation_m", "slope_deg", "rainfall_mm",
                "distance_river_km", "flooded"]
    df[out_cols].to_csv(os.path.join(RAW, "flood_samples_all.csv"), index=False)
    boundaries = gpd.read_file(os.path.join(BASE, "data", "boundaries.geojson"))
    points = gpd.GeoDataFrame(
        df, geometry=[Point(xy) for xy in zip(df["longitude"], df["latitude"])],
        crs="EPSG:4326")
    joined = gpd.sjoin(points, boundaries, how="inner", predicate="within")
    kept = joined.drop(columns=["index_right", "shapeName", "shapeISO",
                                "shapeID", "shapeGroup", "shapeType"])
    print(f"India filter: {len(kept)}/{len(df)} points fall inside an "
          f"Indian district")
    counts = kept["event_id"].value_counts()
    small = counts[counts < 30].index.tolist()
    if small:
        print(f"Dropping events with <30 points inside India: {small}")
        kept = kept[~kept["event_id"].isin(small)]
    return kept


def main():
    df = build_labels()
    df = add_elevation_slope(df)
    df = add_rainfall(df)
    df = add_distance_river(df)
    df = restrict_to_india(df)
    out_cols = ["event_id", "event_date", "latitude", "longitude",
                "elevation_m", "slope_deg", "rainfall_mm",
                "distance_river_km", "flooded"]
    df[out_cols].to_csv(os.path.join(RAW, "flood_samples.csv"), index=False)
    print(f"\nSaved data/raw/flood_samples.csv: {len(df)} rows")
    print(df[out_cols].describe().round(2).to_string())
    print("\nFlooded by event:")
    print(df.groupby("event_id")["flooded"].agg(["size", "sum"]).to_string())


if __name__ == "__main__":
    main()
