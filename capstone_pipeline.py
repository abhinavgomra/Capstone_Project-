"""Reusable pipeline for Alfido Tech capstone using the Zomato dataset."""
from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-cache")

import matplotlib

matplotlib.use("Agg")
import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.backends.backend_pdf import PdfPages
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RANDOM_STATE = 42
USD_PER_UNIT = {
    "Indian Rupees(Rs.)": 1 / 83.0,
    "Dollar($)": 1.0,
    "Brazilian Real(R$)": 1 / 5.0,
    "Emirati Diram(AED)": 1 / 3.67,
    "Botswana Pula(P)": 1 / 13.5,
}


@dataclass
class ModelArtifacts:
    metrics: pd.DataFrame
    best_model_name: str
    best_pipeline: Pipeline
    features: list[str]
    predictions: pd.DataFrame
    top_features: pd.DataFrame



def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [c.strip() for c in df.columns]
    mapping = {
        "Restaurant ID": "restaurant_id",
        "Restaurant Name": "restaurant_name",
        "Cuisines": "cuisines",
        "Average Cost for two": "avg_cost_two",
        "Currency": "currency",
        "Has Table booking": "has_table_booking",
        "Has Online delivery": "has_online_delivery",
        "Is delivering now": "is_delivering_now",
        "Switch to order menu": "switch_order_menu",
        "Price range": "price_range",
        "Aggregate rating": "aggregate_rating",
        "Rating color": "rating_color",
        "Rating text": "rating_text",
        "Votes": "votes",
    }
    for old, new in mapping.items():
        if old in df.columns:
            df.rename(columns={old: new}, inplace=True)
    return df



def load_and_clean(data_path: Path) -> pd.DataFrame:
    df = pd.read_csv(data_path, encoding="latin-1")
    df = normalize_columns(df)

    text_cols = ["restaurant_name", "cuisines", "currency", "rating_text", "rating_color"]
    for col in text_cols:
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip()

    yn_cols = [
        "has_table_booking",
        "has_online_delivery",
        "is_delivering_now",
        "switch_order_menu",
    ]
    for col in yn_cols:
        if col in df.columns:
            df[col] = (
                df[col]
                .astype(str)
                .str.strip()
                .str.lower()
                .map({"yes": True, "no": False, "true": True, "false": False})
                .fillna(False)
                .astype(bool)
            )

    num_cols = ["avg_cost_two", "price_range", "aggregate_rating", "votes"]
    for col in num_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df["avg_cost_two"] = df["avg_cost_two"].fillna(df["avg_cost_two"].median())
    df["price_range"] = df["price_range"].fillna(df["price_range"].median())
    df["aggregate_rating"] = df["aggregate_rating"].fillna(0.0)
    df["votes"] = df["votes"].fillna(0).clip(lower=0)

    df["cuisines"] = df["cuisines"].replace({"": np.nan, "nan": np.nan}).fillna("Unknown")
    df["rating_text"] = df["rating_text"].replace({"": "Not rated", "nan": "Not rated"})

    df["cost_usd_approx"] = df.apply(
        lambda row: row["avg_cost_two"] * USD_PER_UNIT.get(row["currency"], np.nan),
        axis=1,
    )
    df["cost_usd_approx"] = df["cost_usd_approx"].fillna(df["cost_usd_approx"].median())

    df = df.drop_duplicates(subset=["restaurant_id"], keep="first").reset_index(drop=True)
    return df



def add_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["primary_cuisine"] = out["cuisines"].str.split(",").str[0].str.strip().replace("", "Unknown")
    out["cuisine_count"] = out["cuisines"].str.split(",").apply(lambda xs: len([x for x in xs if x.strip()]))
    out["is_not_rated"] = (out["rating_text"].str.lower() == "not rated").astype(int)
    out["log_votes"] = np.log1p(out["votes"])
    return out



def get_dataset_summary(df: pd.DataFrame) -> dict[str, Any]:
    return {
        "records": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "zero_vote_share": float((df["votes"] == 0).mean()),
        "online_delivery_share": float(df["has_online_delivery"].mean()),
        "table_booking_share": float(df["has_table_booking"].mean()),
        "avg_rating": float(df["aggregate_rating"].mean()),
        "median_votes": float(df["votes"].median()),
        "median_cost_usd": float(df["cost_usd_approx"].median()),
        "not_rated_share": float((df["rating_text"].str.lower() == "not rated").mean()),
    }



def create_eda_plots(df: pd.DataFrame, fig_dir: Path) -> dict[str, Path]:
    fig_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")
    paths: dict[str, Path] = {}

    missing = df.isna().sum().sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.barplot(x=missing.index, y=missing.values, color="#3b82f6", ax=ax)
    ax.set_title("Missing values by column")
    ax.set_ylabel("Missing count")
    ax.tick_params(axis="x", rotation=60)
    plt.tight_layout()
    p = fig_dir / "01_missing_values.png"
    fig.savefig(p, dpi=140)
    plt.close(fig)
    paths["missing_values"] = p

    fig, ax = plt.subplots(figsize=(7, 4))
    sns.histplot(df["aggregate_rating"], bins=24, kde=True, color="#0f766e", ax=ax)
    ax.set_title("Distribution of aggregate ratings")
    ax.set_xlabel("Aggregate rating")
    plt.tight_layout()
    p = fig_dir / "02_rating_distribution.png"
    fig.savefig(p, dpi=140)
    plt.close(fig)
    paths["rating_distribution"] = p

    top_cuisine = df["primary_cuisine"].value_counts().head(12)
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.barplot(x=top_cuisine.values, y=top_cuisine.index, color="#f97316", ax=ax)
    ax.set_title("Top cuisines by number of restaurants")
    ax.set_xlabel("Restaurant count")
    plt.tight_layout()
    p = fig_dir / "03_top_cuisines_count.png"
    fig.savefig(p, dpi=140)
    plt.close(fig)
    paths["top_cuisines"] = p

    fig, ax = plt.subplots(figsize=(7, 4))
    sample = df.sample(min(1200, len(df)), random_state=RANDOM_STATE)
    sns.scatterplot(
        data=sample,
        x="aggregate_rating",
        y="votes",
        hue="has_online_delivery",
        alpha=0.6,
        palette=["#64748b", "#16a34a"],
        ax=ax,
    )
    ax.set_title("Demand proxy (votes) vs rating")
    ax.set_ylabel("Votes")
    ax.set_yscale("log")
    plt.tight_layout()
    p = fig_dir / "04_votes_vs_rating.png"
    fig.savefig(p, dpi=140)
    plt.close(fig)
    paths["votes_vs_rating"] = p

    fig, ax = plt.subplots(figsize=(6, 4))
    sns.boxplot(
        data=df,
        x="has_online_delivery",
        y="votes",
        hue="has_online_delivery",
        palette=["#94a3b8", "#22c55e"],
        dodge=False,
        legend=False,
        ax=ax,
    )
    ax.set_title("Votes by online delivery availability")
    ax.set_yscale("log")
    ax.set_xlabel("Has online delivery")
    plt.tight_layout()
    p = fig_dir / "05_online_delivery_demand.png"
    fig.savefig(p, dpi=140)
    plt.close(fig)
    paths["delivery_vs_votes"] = p

    corr_df = df[["avg_cost_two", "cost_usd_approx", "price_range", "aggregate_rating", "votes", "cuisine_count"]].copy()
    corr_df["has_table_booking"] = df["has_table_booking"].astype(int)
    corr_df["has_online_delivery"] = df["has_online_delivery"].astype(int)
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(corr_df.corr(), cmap="coolwarm", annot=True, fmt=".2f", ax=ax)
    ax.set_title("Correlation heatmap (numeric + binary features)")
    plt.tight_layout()
    p = fig_dir / "06_correlation_heatmap.png"
    fig.savefig(p, dpi=140)
    plt.close(fig)
    paths["correlation_heatmap"] = p

    return paths



def _build_model_pipeline(model: Any, num_cols: list[str], cat_cols: list[str], bool_cols: list[str]) -> Pipeline:
    prep = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
            ("bool", "passthrough", bool_cols),
        ]
    )
    return Pipeline(steps=[("prep", prep), ("model", model)])



def train_and_evaluate(df: pd.DataFrame, output_dir: Path) -> ModelArtifacts:
    output_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = output_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    features = [
        "avg_cost_two",
        "cost_usd_approx",
        "price_range",
        "aggregate_rating",
        "cuisine_count",
        "currency",
        "primary_cuisine",
        "rating_text",
        "has_table_booking",
        "has_online_delivery",
        "is_delivering_now",
        "switch_order_menu",
        "is_not_rated",
    ]

    num_cols = ["avg_cost_two", "cost_usd_approx", "price_range", "aggregate_rating", "cuisine_count"]
    cat_cols = ["currency", "primary_cuisine", "rating_text"]
    bool_cols = [
        "has_table_booking",
        "has_online_delivery",
        "is_delivering_now",
        "switch_order_menu",
        "is_not_rated",
    ]

    X = df[features].copy()
    y = df["log_votes"].copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE
    )

    models = {
        "LinearRegression": LinearRegression(),
        "RandomForest": RandomForestRegressor(
            n_estimators=350,
            min_samples_leaf=2,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "GradientBoosting": GradientBoostingRegressor(random_state=RANDOM_STATE),
    }

    metric_rows: list[dict[str, float | str]] = []
    fitted: dict[str, Pipeline] = {}

    for name, model in models.items():
        pipe = _build_model_pipeline(model, num_cols, cat_cols, bool_cols)
        pipe.fit(X_train, y_train)
        pred_log = pipe.predict(X_test)
        pred_votes = np.expm1(pred_log)
        actual_votes = np.expm1(y_test)

        metric_rows.append(
            {
                "model": name,
                "mae_log": float(mean_absolute_error(y_test, pred_log)),
                "rmse_log": float(np.sqrt(mean_squared_error(y_test, pred_log))),
                "r2_log": float(r2_score(y_test, pred_log)),
                "mae_votes": float(mean_absolute_error(actual_votes, pred_votes)),
                "rmse_votes": float(np.sqrt(mean_squared_error(actual_votes, pred_votes))),
            }
        )
        fitted[name] = pipe

    metrics = pd.DataFrame(metric_rows).sort_values(by="rmse_log").reset_index(drop=True)
    metrics.to_csv(output_dir / "model_metrics.csv", index=False)

    fig, ax = plt.subplots(figsize=(7, 4))
    sns.barplot(data=metrics, x="model", y="rmse_log", color="#0ea5e9", ax=ax)
    ax.set_title("Model comparison (lower RMSE on log(votes) is better)")
    plt.tight_layout()
    fig.savefig(fig_dir / "07_model_comparison_rmse.png", dpi=140)
    plt.close(fig)

    best_model_name = str(metrics.iloc[0]["model"])
    best_pipeline = fitted[best_model_name]

    best_pred_log = best_pipeline.predict(X_test)
    pred_df = pd.DataFrame(
        {
            "actual_votes": np.expm1(y_test).round(2),
            "predicted_votes": np.expm1(best_pred_log).round(2),
        }
    )
    pred_df.to_csv(output_dir / "test_predictions.csv", index=False)

    fig, ax = plt.subplots(figsize=(6, 6))
    sns.scatterplot(data=pred_df, x="actual_votes", y="predicted_votes", alpha=0.5, ax=ax)
    lim = max(pred_df["actual_votes"].max(), pred_df["predicted_votes"].max())
    ax.plot([0, lim], [0, lim], "--", color="black", linewidth=1)
    ax.set_title(f"Actual vs predicted demand ({best_model_name})")
    ax.set_xlabel("Actual votes")
    ax.set_ylabel("Predicted votes")
    plt.tight_layout()
    fig.savefig(fig_dir / "08_actual_vs_predicted_votes.png", dpi=140)
    plt.close(fig)

    prep = best_pipeline.named_steps["prep"]
    model = best_pipeline.named_steps["model"]
    feature_names = prep.get_feature_names_out()

    if hasattr(model, "feature_importances_"):
        importances = pd.Series(model.feature_importances_, index=feature_names)
    else:
        pi = permutation_importance(
            best_pipeline,
            X_test,
            y_test,
            random_state=RANDOM_STATE,
            n_repeats=10,
            n_jobs=-1,
        )
        importances = pd.Series(pi.importances_mean, index=features)

    top_features = (
        importances.sort_values(ascending=False)
        .head(15)
        .rename_axis("feature")
        .reset_index(name="importance")
    )
    top_features.to_csv(output_dir / "feature_importance.csv", index=False)

    fig, ax = plt.subplots(figsize=(8, 5))
    sns.barplot(data=top_features.sort_values("importance"), x="importance", y="feature", color="#14b8a6", ax=ax)
    ax.set_title(f"Top demand drivers from {best_model_name}")
    plt.tight_layout()
    fig.savefig(fig_dir / "09_feature_importance.png", dpi=140)
    plt.close(fig)

    return ModelArtifacts(
        metrics=metrics,
        best_model_name=best_model_name,
        best_pipeline=best_pipeline,
        features=features,
        predictions=pred_df,
        top_features=top_features,
    )



def build_recommendation_tables(
    df: pd.DataFrame,
    model_artifacts: ModelArtifacts,
    output_dir: Path,
) -> dict[str, pd.DataFrame]:
    output_dir.mkdir(parents=True, exist_ok=True)

    scored = df.copy()
    scored["predicted_votes"] = np.expm1(
        model_artifacts.best_pipeline.predict(scored[model_artifacts.features])
    )

    cuisine_summary = (
        scored.groupby("primary_cuisine", as_index=False)
        .agg(
            restaurants=("restaurant_id", "count"),
            avg_votes=("votes", "mean"),
            median_votes=("votes", "median"),
            avg_rating=("aggregate_rating", "mean"),
            online_delivery_rate=("has_online_delivery", "mean"),
            predicted_votes_avg=("predicted_votes", "mean"),
        )
        .sort_values(["predicted_votes_avg", "avg_rating"], ascending=False)
    )
    cuisine_summary.to_csv(output_dir / "cuisine_demand_summary.csv", index=False)

    opportunity_restaurants = scored[
        (scored["has_online_delivery"] == False)
        & (scored["aggregate_rating"] >= 4.0)
        & (scored["predicted_votes"] >= scored["predicted_votes"].quantile(0.75))
    ][
        [
            "restaurant_id",
            "restaurant_name",
            "primary_cuisine",
            "currency",
            "avg_cost_two",
            "aggregate_rating",
            "votes",
            "predicted_votes",
            "has_online_delivery",
        ]
    ].sort_values("predicted_votes", ascending=False)
    opportunity_restaurants.to_csv(output_dir / "opportunity_restaurants.csv", index=False)

    underserved_cuisines = cuisine_summary[
        (cuisine_summary["restaurants"] >= 15)
        & (cuisine_summary["online_delivery_rate"] < 0.35)
    ].head(12)
    underserved_cuisines.to_csv(output_dir / "underserved_cuisines.csv", index=False)

    return {
        "cuisine_summary": cuisine_summary,
        "opportunity_restaurants": opportunity_restaurants,
        "underserved_cuisines": underserved_cuisines,
    }



def create_presentation_pdf(
    summary: dict[str, Any],
    metrics: pd.DataFrame,
    top_features: pd.DataFrame,
    recommendation_tables: dict[str, pd.DataFrame],
    fig_paths: dict[str, Path],
    output_pdf: Path,
) -> Path:
    output_pdf.parent.mkdir(parents=True, exist_ok=True)

    with PdfPages(output_pdf) as pdf:
        fig, ax = plt.subplots(figsize=(11.69, 8.27))
        ax.axis("off")
        ax.text(0.03, 0.92, "Alfido Tech Capstone", fontsize=28, fontweight="bold")
        ax.text(0.03, 0.84, "Business Use Case: Restaurant Service Demand Forecasting", fontsize=16)
        ax.text(
            0.03,
            0.72,
            "Goal: Predict demand using restaurant attributes and propose actions\n"
            "for partnership prioritization, delivery onboarding, and campaign planning.",
            fontsize=13,
        )
        ax.text(0.03, 0.58, "Dataset: Kaggle Zomato dataset (2,198 restaurants)", fontsize=12)
        ax.text(0.03, 0.53, "Prepared for Alfido Tech internship capstone", fontsize=12)
        pdf.savefig(fig)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(11.69, 8.27))
        ax.axis("off")
        lines = [
            "Dataset & EDA Snapshot",
            "",
            f"Records: {summary['records']:,}",
            f"Columns after feature engineering: {summary['columns']}",
            f"Average rating: {summary['avg_rating']:.2f}",
            f"Median votes: {summary['median_votes']:.1f}",
            f"Median cost for two (USD approx): {summary['median_cost_usd']:.2f}",
            f"Online delivery share: {summary['online_delivery_share'] * 100:.1f}%",
            f"Table booking share: {summary['table_booking_share'] * 100:.1f}%",
            f"Zero-vote share: {summary['zero_vote_share'] * 100:.1f}%",
            f"Not-rated share: {summary['not_rated_share'] * 100:.1f}%",
            "",
            "Key interpretation:",
            "Demand is highly skewed; many listings have low engagement while\n"
            "a smaller set captures very high attention.",
        ]
        y = 0.95
        for line in lines:
            size = 22 if line == "Dataset & EDA Snapshot" else 13
            weight = "bold" if line in {"Dataset & EDA Snapshot", "Key interpretation:"} else "normal"
            ax.text(0.04, y, line, fontsize=size, fontweight=weight, va="top")
            y -= 0.06 if line else 0.03
        pdf.savefig(fig)
        plt.close(fig)

        fig, axes = plt.subplots(2, 2, figsize=(11.69, 8.27))
        keys = ["rating_distribution", "top_cuisines", "votes_vs_rating", "delivery_vs_votes"]
        titles = [
            "Ratings distribution",
            "Top cuisines by count",
            "Demand vs rating",
            "Delivery vs demand",
        ]
        for ax, key, title in zip(axes.flat, keys, titles):
            ax.axis("off")
            if key in fig_paths and fig_paths[key].exists():
                img = mpimg.imread(fig_paths[key])
                ax.imshow(img)
            ax.set_title(title, fontsize=11)
        plt.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(11.69, 8.27))
        ax.axis("off")
        ax.text(0.03, 0.93, "Model Performance", fontsize=22, fontweight="bold")
        metrics_text = metrics.copy()
        metrics_text["rmse_log"] = metrics_text["rmse_log"].round(3)
        metrics_text["mae_log"] = metrics_text["mae_log"].round(3)
        metrics_text["r2_log"] = metrics_text["r2_log"].round(3)
        metrics_text["mae_votes"] = metrics_text["mae_votes"].round(1)
        metrics_text["rmse_votes"] = metrics_text["rmse_votes"].round(1)

        table = ax.table(
            cellText=metrics_text.values,
            colLabels=metrics_text.columns,
            loc="upper left",
            cellLoc="center",
            bbox=[0.03, 0.52, 0.94, 0.35],
        )
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        table.scale(1, 1.25)

        top5 = top_features.head(5)
        feature_lines = [f"- {r.feature}: {r.importance:.3f}" for r in top5.itertuples(index=False)]
        ax.text(0.03, 0.44, "Top demand drivers:", fontsize=14, fontweight="bold")
        ax.text(0.03, 0.38, "\n".join(feature_lines), fontsize=12, va="top")
        ax.text(
            0.03,
            0.15,
            "Best model minimizes RMSE on log(votes), suitable for ranking\n"
            "restaurants or cuisines by expected demand.",
            fontsize=12,
        )
        pdf.savefig(fig)
        plt.close(fig)

        under = recommendation_tables["underserved_cuisines"].head(6)
        opp_count = int(recommendation_tables["opportunity_restaurants"].shape[0])

        fig, ax = plt.subplots(figsize=(11.69, 8.27))
        ax.axis("off")
        ax.text(0.03, 0.93, "Recommended Actions for Alfido Tech", fontsize=22, fontweight="bold")
        bullets = [
            "1. Prioritize onboarding campaigns for high-demand cuisines with low delivery penetration.",
            "2. Target top predicted-demand restaurants without online delivery for partnership outreach.",
            "3. Launch cuisine-specific promotions where predicted demand is high but competition is fragmented.",
            "4. Use model score as a lead-ranking signal for sales and account management teams.",
            "5. Track monthly actual orders vs predicted demand to retrain and improve forecasting accuracy.",
        ]
        ax.text(0.03, 0.80, "\n".join(bullets), fontsize=12, va="top")
        ax.text(0.03, 0.44, f"High-potential restaurants identified (no delivery yet): {opp_count}", fontsize=12)

        if not under.empty:
            preview = under[["primary_cuisine", "restaurants", "online_delivery_rate", "predicted_votes_avg"]].copy()
            preview["online_delivery_rate"] = (preview["online_delivery_rate"] * 100).round(1)
            preview["predicted_votes_avg"] = preview["predicted_votes_avg"].round(1)
            tbl = ax.table(
                cellText=preview.values,
                colLabels=["Cuisine", "Restaurants", "Delivery %", "Predicted Votes"],
                loc="lower left",
                cellLoc="center",
                bbox=[0.03, 0.05, 0.94, 0.30],
            )
            tbl.auto_set_font_size(False)
            tbl.set_fontsize(10)
            tbl.scale(1, 1.2)

        pdf.savefig(fig)
        plt.close(fig)

    return output_pdf



def default_data_path(base_dir: Path) -> Path:
    candidates = [
        base_dir / ".." / "Zomato" / "data" / "zomato.csv",
        base_dir / ".." / "Zomato" / "outputs" / "cleaned_zomato.csv",
    ]
    for path in candidates:
        if path.resolve().exists():
            return path.resolve()
    raise FileNotFoundError("Could not find Zomato dataset in expected locations.")



def run_capstone(
    base_dir: Path,
    data_path: Path | None = None,
    output_dir: Path | None = None,
    cleaned_export_name: str = "cleaned_zomato_capstone.csv",
) -> dict[str, Any]:
    base_dir = base_dir.resolve()
    data_path = data_path.resolve() if data_path else default_data_path(base_dir)
    output_dir = output_dir.resolve() if output_dir else (base_dir / "outputs")
    fig_dir = output_dir / "figures"

    df = load_and_clean(data_path)
    df = add_features(df)

    output_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    cleaned_path = output_dir / cleaned_export_name
    df.to_csv(cleaned_path, index=False)

    summary = get_dataset_summary(df)
    fig_paths = create_eda_plots(df, fig_dir)

    model_artifacts = train_and_evaluate(df, output_dir)
    recommendations = build_recommendation_tables(df, model_artifacts, output_dir)

    pdf_path = create_presentation_pdf(
        summary=summary,
        metrics=model_artifacts.metrics,
        top_features=model_artifacts.top_features,
        recommendation_tables=recommendations,
        fig_paths=fig_paths,
        output_pdf=output_dir / "Alfido_Capstone_Findings.pdf",
    )

    return {
        "data_path": data_path,
        "cleaned_path": cleaned_path,
        "output_dir": output_dir,
        "fig_paths": fig_paths,
        "summary": summary,
        "model_artifacts": model_artifacts,
        "recommendations": recommendations,
        "pdf_path": pdf_path,
    }
