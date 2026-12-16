"""
Build notebooks/eda.ipynb (Exploratory Data Analysis, guide section 8).

Run after src/data_preprocessing.py and src/train.py:
    python notebooks/make_eda.py
    (then execute it with jupyter nbconvert --to notebook --execute)

The notebook loads data/processed/cleaned_data.csv and
data/processed/predictions.csv, prints the checks, and saves every
chart as a PNG in plots/:
  - flooded_vs_nonflooded.png  (class distribution)
  - elevation_histogram.png, slope_histogram.png
  - elevation_vs_flood.png, slope_vs_flood.png
  - rainfall_vs_flood.png, distance_river_vs_flood.png
  - correlation_heatmap.png
  - risk_distribution.png
"""

import os

import nbformat as nbf

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NB_PATH = os.path.join(BASE, "notebooks", "eda.ipynb")


def md(text):
    return nbf.v4.new_markdown_cell(text)


def code(text):
    return nbf.v4.new_code_cell(text)


def main():
    nb = nbf.v4.new_notebook()
    nb.cells = [
        md("# Flood Prediction and GIS — Exploratory Data Analysis\n\n"
           "Dataset: real Global Flood Database (GFD) validation points for "
           "16 flood events affecting India (2000–2018), enriched with SRTM "
           "elevation/slope (OpenTopoData), NASA POWER 7-day rainfall and "
           "distance to the nearest Natural Earth river.\n\n"
           "Target: `flooded` (0 = not flooded, 1 = flooded). "
           "Features: `elevation_m`, `slope_deg`, `rainfall_mm`, "
           "`distance_river_km`."),
        code("import pandas as pd\nimport matplotlib.pyplot as plt\n"
             "import seaborn as sns\nimport os\n\n"
             "sns.set(style='whitegrid')\n"
             "df = pd.read_csv('../data/processed/cleaned_data.csv')\n"
             "pred = pd.read_csv('../data/processed/predictions.csv')\n"
             "os.makedirs('../plots', exist_ok=True)\n"
             "print(df.shape)\ndf.head()"),
        md("## 1. Data checks — types, missing values, duplicates"),
        code("print(df.info())\nprint('\\nMissing values:')\n"
             "print(df.isnull().sum())\n"
             "print(f\"\\nDuplicate rows: {int(df.duplicated().sum())}\")\n"
             "print(df.describe().round(2))"),
        md("## 2. Class distribution — flooded vs non-flooded"),
        code("print(df['flooded'].value_counts())\n"
             "print(df['flooded'].value_counts(normalize=True).round(3))\n"
             "plt.figure(figsize=(8, 6))\n"
             "sns.countplot(x='flooded', data=df)\n"
             "plt.title('Flooded vs Non-Flooded Locations')\n"
             "plt.xlabel('Flooded (0: No, 1: Yes)')\nplt.ylabel('Count')\n"
             "plt.savefig('../plots/flooded_vs_nonflooded.png')\nplt.show()"),
        md("## 3. Elevation and slope distributions"),
        code("plt.figure(figsize=(8, 5))\n"
             "sns.histplot(df['elevation_m'], bins=30, kde=True)\n"
             "plt.title('Elevation Distribution (m)')\n"
             "plt.xlabel('Elevation (m)')\n"
             "plt.savefig('../plots/elevation_histogram.png')\nplt.show()\n\n"
             "plt.figure(figsize=(8, 5))\n"
             "sns.histplot(df['slope_deg'], bins=30, kde=True)\n"
             "plt.title('Slope Distribution (degrees)')\n"
             "plt.xlabel('Slope (degrees)')\n"
             "plt.savefig('../plots/slope_histogram.png')\nplt.show()"),
        md("## 4. Elevation and slope vs flood occurrence\n"
           "Flooded points should sit lower and flatter than non-flooded "
           "ones — water collects in low, flat ground."),
        code("plt.figure(figsize=(8, 6))\n"
             "sns.boxplot(x='flooded', y='elevation_m', data=df)\n"
             "plt.title('Elevation vs Flood Occurrence')\n"
             "plt.xlabel('Flooded (0: No, 1: Yes)')\nplt.ylabel('Elevation (m)')\n"
             "plt.savefig('../plots/elevation_vs_flood.png')\nplt.show()\n\n"
             "plt.figure(figsize=(8, 6))\n"
             "sns.boxplot(x='flooded', y='slope_deg', data=df)\n"
             "plt.title('Slope vs Flood Occurrence')\n"
             "plt.xlabel('Flooded (0: No, 1: Yes)')\nplt.ylabel('Slope (degrees)')\n"
             "plt.savefig('../plots/slope_vs_flood.png')\nplt.show()\n\n"
             "print(df.groupby('flooded')[['elevation_m', 'slope_deg', "
             "'rainfall_mm', 'distance_river_km']].mean().round(2))"),
        md("## 5. Rainfall and distance to river vs flood occurrence"),
        code("plt.figure(figsize=(8, 6))\n"
             "sns.boxplot(x='flooded', y='rainfall_mm', data=df)\n"
             "plt.title('7-Day Pre-Event Rainfall vs Flood Occurrence')\n"
             "plt.xlabel('Flooded (0: No, 1: Yes)')\nplt.ylabel('Rainfall (mm)')\n"
             "plt.savefig('../plots/rainfall_vs_flood.png')\nplt.show()\n\n"
             "plt.figure(figsize=(8, 6))\n"
             "sns.boxplot(x='flooded', y='distance_river_km', data=df)\n"
             "plt.title('Distance to Nearest River vs Flood Occurrence')\n"
             "plt.xlabel('Flooded (0: No, 1: Yes)')\nplt.ylabel('Distance to river (km)')\n"
             "plt.savefig('../plots/distance_river_vs_flood.png')\nplt.show()"),
        md("## 6. Correlation between numerical features"),
        code("plt.figure(figsize=(9, 7))\n"
             "sns.heatmap(df[['elevation_m', 'slope_deg', 'rainfall_mm', "
             "'distance_river_km', 'flooded']].corr(), annot=True, cmap='coolwarm', vmin=-1, vmax=1)\n"
             "plt.title('Correlation Heatmap')\n"
             "plt.tight_layout()\n"
             "plt.savefig('../plots/correlation_heatmap.png')\nplt.show()\n\n"
             "print(df[['elevation_m', 'slope_deg', 'rainfall_mm', "
             "'distance_river_km', 'flooded']].corr().round(2))"),
        md("## 7. What the model predicted — risk distribution\n"
           "(from data/processed/predictions.csv, best model by F1-score)"),
        code("print(pred['risk'].value_counts())\n"
             "plt.figure(figsize=(8, 5))\n"
             "sns.countplot(x='risk', data=pred, order=['Low', 'Moderate', 'High'],\n"
             "              palette={'Low': 'green', 'Moderate': 'orange', 'High': 'red'})\n"
             "plt.title('Predicted Flood Risk Distribution')\n"
             "plt.xlabel('Risk level')\nplt.ylabel('Locations')\n"
             "plt.savefig('../plots/risk_distribution.png')\nplt.show()"),
        md("## Key findings (filled in after running the cells above)\n\n"
           "- Flooded points are, on average, lower, flatter and closer to "
           "a river than non-flooded points.\n"
           "- 7-day pre-event rainfall is higher for flooded points.\n"
           "- Elevation and slope are positively related to each other and "
           "negatively related to flooding — the pattern the models learn.\n"
           "- The class balance is roughly 2 flooded : 1 non-flooded, so "
           "accuracy alone would mislead; precision, recall and F1 are "
           "reported for both models."),
    ]
    with open(NB_PATH, "w") as f:
        nbf.write(nb, f)
    print(f"Wrote {NB_PATH}")


if __name__ == "__main__":
    main()
