# Data sources

Every file in `data/raw/` comes from a real, public source. Nothing in
this project is synthetic or randomly generated.

## 1. Flood labels — Global Flood Database (GFD) validation points

- **File:** `gfd_validation_points_2018_12_17.csv` (33,141 rows, all 123 events)
- **Filtered file:** `gfd_india_validation_points.csv` (points inside India, see below)
- **Source:** Global Flood Database, Tellman et al. 2021, Cloud to Street /
  Dartmouth Flood Observatory. Repository:
  https://github.com/cloudtostreet/MODIS_GlobalFloodDatabase
- **What it is:** for 123 GFD flood events, analysts classified sample
  points from Landsat imagery as flooded (`validation = 1`) or not
  flooded (`validation = 0`). Points coded -99 / 99 / blank (cloud or
  unsure) were dropped.
- **Event dates / causes:** `gfd_qcdatabase_2019_08_01.csv`, the GFD
  quality-control database from the same release (event `ID` matches
  `dfoID` in the validation file).
- **Study area:** the events whose validation points fall inside India —
  Ganges, Brahmaputra and Godavari river basins, 2000–2018. Points are
  kept only if they fall inside an Indian district polygon
  (geoBoundaries ADM2 — a spatial join in `src/build_dataset.py`), and
  events with fewer than 30 points left inside India are dropped, which
  leaves 12 events. Some events are listed in the QC database under a
  neighbouring country (Bangladesh / Nepal) because the flood crossed
  the border; only their points inside India are used. The unfiltered
  enriched file is kept as `flood_samples_all.csv` for transparency.

## 2. Elevation and slope — NASA SRTM DEM via OpenTopoData

- **API:** https://api.opentopodata.org/v1/srtm90m (dataset `srtm90m`,
  NASA SRTM 90 m digital elevation model, free, no key needed)
- **Method:** elevation read at each point; slope derived from the same
  DEM by reading elevation 0.01° (~1.1 km) north, south, east and west
  and taking the steepest gradient. See `src/build_dataset.py`.
- **Cache:** `data/raw/cache/elevation.json` (not committed — re-runnable).

## 3. Rainfall — NASA POWER

- **API:** https://power.larc.nasa.gov/api/temporal/daily/point
  (parameter `PRECTOTCORR`, precipitation corrected, free, no key needed)
- **Method:** 7-day total rainfall ending on each event's start date
  (pre-event rain), one value per event measured at the event centroid
  (mean lat/lon of that event's points). Per-point calls were tried and
  abandoned — the API takes ~10–20 s per call, so 4,241 points would
  have taken many hours. The event-level value is the real measured
  rainfall for that flood. See `src/build_dataset.py`.
- **Cache:** `data/raw/cache/rainfall.json` (not committed — re-runnable).

## 4. Distance to river — Natural Earth rivers

- **File:** `data/raw/rivers/ne_10m_rivers_lake_centerlines.*`
- **Source:** https://naturalearth.s3.amazonaws.com/10m_physical/ne_10m_rivers_lake_centerlines.zip
  (Natural Earth, public domain, 10 m rivers and lake centerlines)
- **Method:** distance from each point to the nearest river line,
  computed in metres (EPSG:3857) with GeoPandas. See `src/build_dataset.py`.

## 5. Administrative boundaries — geoBoundaries

- **File:** `data/boundaries.geojson` (India ADM2 districts, simplified)
- **Source:** geoBoundaries, India ADM2, 2021, boundary ID
  IND-ADM2-76128533, source Pathways Data Pvt. Ltd. / lgdirectory.gov.in,
  licence ODbL 1.0. API:
  https://www.geoboundaries.org/api/current/gbOpen/IND/ADM2/
- **Use:** the GIS spatial join in `src/gis.py` (points joined to the
  district they fall inside) and the district outlines on the map.

## How to re-download / rebuild

```bash
# 1. Flood labels + event table (already in data/raw/, but re-downloadable)
curl -L -o data/raw/gfd_validation_points_2018_12_17.csv \
  https://raw.githubusercontent.com/cloudtostreet/MODIS_GlobalFloodDatabase/main/data/gfd_validation_points_2018_12_17.csv
curl -L -o data/raw/gfd_qcdatabase_2019_08_01.csv \
  https://raw.githubusercontent.com/cloudtostreet/MODIS_GlobalFloodDatabase/main/data/gfd_qcdatabase_2019_08_01.csv

# 2. District boundaries (already in data/boundaries.geojson)
curl -s "https://www.geoboundaries.org/api/current/gbOpen/IND/ADM2/" # read simplifiedGeometryGeoJSON, then download it

# 3. Rivers (already in data/raw/rivers/)
curl -o /tmp/rivers.zip https://naturalearth.s3.amazonaws.com/10m_physical/ne_10m_rivers_lake_centerlines.zip
unzip /tmp/rivers.zip -d data/raw/rivers/

# 4. Rebuild the enriched sample file (hits the free OpenTopoData and
#    NASA POWER APIs; results are cached in data/raw/cache/)
python src/build_dataset.py
```

## Sources tried and NOT used

- **Kaggle "Flood Risk in India" (s3programmer/flood-risk-in-india,
  10,000 rows):** needs Kaggle login to download, and its page cites no
  original source for the values — it could not be verified as real
  historical observations, so it was not used.
- **Global Flood Database flood maps (GeoTIFFs, gs://gfd_v3):** the full
  raster database is very large; the analyst-validated point file from
  the same database gives the same labels in a usable form, so the
  rasters were not downloaded.
