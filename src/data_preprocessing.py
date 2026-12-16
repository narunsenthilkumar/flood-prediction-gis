"""
Data preprocessing (Implementation Guide section 7).

Reads the raw dataset built by src/build_dataset.py
(data/raw/flood_samples.csv - real GFD validation points enriched with
real SRTM elevation/slope, NASA POWER rainfall and Natural Earth
river distance) and produces a clean file for modelling:
data/processed/cleaned_data.csv

Steps:
  1. Report shape, column types, missing values and duplicates.
  2. Drop exact duplicate rows.
  3. Convert numeric columns to numbers (bad values become NaN).
  4. Drop rows with no coordinates or no flood label.
  5. Keep only valid coordinates (latitude -90..90, longitude -180..180)
     and valid labels (flooded is 0 or 1).
  6. Fill the few missing elevations / slopes with the median of the
     same flood event (points from one event share the same floodplain,
     so the event median is the honest fill - nothing is invented
     from outside the data).
  7. Save the cleaned data and print a short summary.

Run:  python src/data_preprocessing.py
"""

import os

import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_PATH = os.path.join(BASE, "data", "raw", "flood_samples.csv")
OUT_PATH = os.path.join(BASE, "data", "processed", "cleaned_data.csv")

NUMERIC_COLUMNS = [
    "latitude", "longitude", "elevation_m", "slope_deg",
    "rainfall_mm", "distance_river_km", "flooded",
]


def main():
    df = pd.read_csv(RAW_PATH)
    print("Raw data:")
    print(df.head())
    print(df.info())
    print(df.describe())
    print("\nMissing values per column:")
    print(df.isnull().sum())
    print(f"\nDuplicate rows: {int(df.duplicated().sum())}")

    df = df.drop_duplicates()

    for col in NUMERIC_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=["latitude", "longitude", "flooded"])
    df = df[(df["latitude"] >= -90) & (df["latitude"] <= 90)]
    df = df[(df["longitude"] >= -180) & (df["longitude"] <= 180)]
    df = df[df["flooded"].isin([0, 1])]

    # Fill missing terrain values with the median of the same flood event.
    for col in ["elevation_m", "slope_deg", "rainfall_mm", "distance_river_km"]:
        missing_before = int(df[col].isna().sum())
        if missing_before:
            df[col] = df.groupby("event_id")[col].transform(
                lambda s: s.fillna(s.median()))
            df[col] = df[col].fillna(df[col].median())
            print(f"Filled {missing_before} missing values in {col} "
                  f"(event median, then overall median).")

    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    df.to_csv(OUT_PATH, index=False)
    print("\nData preprocessing completed successfully!")
    print(f"Total records: {len(df)}")
    print(f"Flooded locations: {len(df[df['flooded'] == 1])}")
    print(f"Non-flooded locations: {len(df[df['flooded'] == 0])}")
    print(f"Events: {df['event_id'].nunique()}")
    print(f"Saved to: {OUT_PATH}")


if __name__ == "__main__":
    main()
