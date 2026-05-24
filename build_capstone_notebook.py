"""Generate alfido_capstone_zomato.ipynb."""
from pathlib import Path

import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []


def md(text: str) -> None:
    cells.append(nbf.v4.new_markdown_cell(text.strip()))


def code(text: str) -> None:
    cells.append(nbf.v4.new_code_cell(text.strip()))


md(
    """
# Alfido Tech Capstone: Service Demand Forecasting with Zomato Data

## Goal
Build an actionable analytics workflow for Alfido Tech that predicts restaurant demand and recommends high-impact partnership actions.

## Business Use Case
Use restaurant-level attributes (pricing, cuisine, delivery availability, ratings) to estimate expected demand (`votes`) and identify growth opportunities.

Dataset source: `internship/Zomato/data/zomato.csv` (Kaggle-based dataset already available in the workspace).
"""
)

md(
    """
## Workflow
1. Data loading and cleaning
2. Exploratory Data Analysis (missing values, data types, summary stats)
3. Feature engineering
4. Supervised ML modeling and evaluation
5. Actionable recommendations for Alfido Tech
"""
)

code(
    """
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from IPython.display import Image, display

from capstone_pipeline import (
    add_features,
    build_recommendation_tables,
    create_eda_plots,
    create_presentation_pdf,
    default_data_path,
    get_dataset_summary,
    load_and_clean,
    train_and_evaluate,
)

BASE_DIR = Path.cwd()
OUTPUT_DIR = BASE_DIR / "outputs"
FIG_DIR = OUTPUT_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

DATA_PATH = default_data_path(BASE_DIR)
print("Dataset:", DATA_PATH)
"""
)

md("## 1) Load and clean data")

code(
    """
df_raw = load_and_clean(DATA_PATH)
df = add_features(df_raw)

print("Shape:", df.shape)
print("\nColumns:\n", df.columns.tolist())
df.head()
"""
)

md("## 2) Basic EDA checks")

code(
    """
print("Data types:\n")
print(df.dtypes)

print("\nMissing values per column:\n")
print(df.isna().sum().sort_values(ascending=False))

print("\nSummary statistics:\n")
display(df.describe(include="all").T.head(20))

summary = get_dataset_summary(df)
summary
"""
)

md("## 3) Visualizations (at least 4 key charts)")

code(
    """
fig_paths = create_eda_plots(df, FIG_DIR)
fig_paths
"""
)

code(
    """
# Display generated charts
plot_order = [
    "missing_values",
    "rating_distribution",
    "top_cuisines",
    "votes_vs_rating",
    "delivery_vs_votes",
    "correlation_heatmap",
]
for key in plot_order:
    print(key, "->", fig_paths[key])
    display(Image(filename=str(fig_paths[key]), width=850))
"""
)

md("## 4) Supervised ML modeling")

code(
    """
artifacts = train_and_evaluate(df, OUTPUT_DIR)
metrics = artifacts.metrics
metrics
"""
)

code(
    """
print("Best model:", artifacts.best_model_name)
print("\nTop demand drivers:")
display(artifacts.top_features.head(10))

display(Image(filename=str(FIG_DIR / "07_model_comparison_rmse.png"), width=820))
display(Image(filename=str(FIG_DIR / "08_actual_vs_predicted_votes.png"), width=620))
display(Image(filename=str(FIG_DIR / "09_feature_importance.png"), width=820))
"""
)

md("## 5) Recommendation tables for business action")

code(
    """
rec_tables = build_recommendation_tables(df, artifacts, OUTPUT_DIR)

print("Top cuisines by predicted demand:")
display(rec_tables["cuisine_summary"].head(12))

print("\nHigh-potential restaurants without online delivery:")
display(rec_tables["opportunity_restaurants"].head(12))

print("\nUnderserved cuisines (low delivery penetration + demand):")
display(rec_tables["underserved_cuisines"].head(12))
"""
)

md("## 6) Generate PDF summary (presentation deliverable)")

code(
    """
pdf_path = create_presentation_pdf(
    summary=summary,
    metrics=metrics,
    top_features=artifacts.top_features,
    recommendation_tables=rec_tables,
    fig_paths=fig_paths,
    output_pdf=OUTPUT_DIR / "Alfido_Capstone_Findings.pdf",
)

print("Presentation PDF created at:", pdf_path)
"""
)

md(
    """
## Final Recommendations for Alfido Tech
1. Use the best-performing demand model to rank restaurants for partnership outreach.
2. Prioritize cuisines showing high predicted demand but low online-delivery penetration.
3. Create targeted offers for high-demand, high-rating restaurants that currently do not provide delivery.
4. Track actual orders over time and retrain the model periodically for stronger forecasting.

This notebook is fully reproducible and designed as an end-to-end internship capstone submission.
"""
)

nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    },
    "language_info": {
        "name": "python",
        "version": "3.12",
    },
}

out_path = Path(__file__).resolve().parent / "alfido_capstone_zomato.ipynb"
nbf.write(nb, out_path)
print(f"Notebook generated: {out_path}")
