"""Compare schedule-only and weather-enriched delay predictions for 2023."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score, f1_score, precision_recall_curve,
    precision_score, recall_score, roc_auc_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from merge_data import merge_flights_weather


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TARGET = "delayed"
SCHEDULE_CATEGORIES = [
    "airline", "origin", "destination", "departure_hour", "day_of_week",
]
SCHEDULE_NUMBERS = [
    "distance", "scheduled_duration", "month_sin", "month_cos",
]
WEATHER_NUMBERS = [
    "temperature_c", "wind_speed_mps", "visibility_m", "precipitation_mm",
    "precipitation_period_hours",
]
C_VALUES = (0.01, 0.1, 1.0)
FOREST_DEPTHS = (10, 18)
SEED = 163
WEATHER_GROUPS = {
    "temperature": ["temperature_c"],
    "wind_speed": ["wind_speed_mps"],
    "visibility": ["visibility_m"],
    "precipitation": ["precipitation_mm", "precipitation_period_hours"],
}


def add_schedule_features(flights):
    """Use the origin's local hour and encode the month as an annual cycle."""
    flights = flights.copy()
    local_time = pd.to_datetime(flights["scheduled_departure_local"])
    flights["departure_hour"] = local_time.dt.hour
    angle = 2 * np.pi * (local_time.dt.month - 1) / 12
    flights["month_sin"] = np.sin(angle)
    flights["month_cos"] = np.cos(angle)
    return flights


def load_model_data():
    """Load checked-in 2023 data and retain flights with missing weather."""
    flights = pd.read_csv(
        PROJECT_ROOT / "data" / "clean_flights_2023.csv",
        usecols=[
            "flight_id", "scheduled_departure_local",
            "scheduled_departure_utc", TARGET, "airline", "origin",
            "destination", "day_of_week",
            "distance", "scheduled_duration",
        ],
    )
    weather = pd.read_csv(
        PROJECT_ROOT / "weather_outputs" / "weather_all_clean.csv",
        usecols=["airport", "weather_time_utc"] + WEATHER_NUMBERS,
    )
    flights = add_schedule_features(flights)
    if not flights["flight_id"].is_unique or flights[TARGET].isna().any():
        raise ValueError("Model data requires unique IDs and complete labels.")
    return merge_flights_weather(flights, weather)


def split_by_time(flights):
    """Split by the UTC prediction cutoff at September 1 and November 1."""
    cutoff = flights["weather_cutoff_utc"]
    validation_start = pd.Timestamp("2023-09-01", tz="UTC")
    test_start = pd.Timestamp("2023-11-01", tz="UTC")
    splits = (
        flights.loc[cutoff < validation_start],
        flights.loc[(cutoff >= validation_start) & (cutoff < test_start)],
        flights.loc[cutoff >= test_start],
    )
    if cutoff.isna().any() or any(split.empty for split in splits):
        raise ValueError("Expected valid dates across all three periods.")
    return splits


def build_pipeline(numeric_features, classifier):
    """Give each classifier the same train-fitted feature transformations."""
    numbers = make_pipeline(
        SimpleImputer(strategy="median", add_indicator=True),
        StandardScaler(),
    )
    preprocessing = ColumnTransformer([
        ("categories", OneHotEncoder(handle_unknown="ignore"),
         SCHEDULE_CATEGORIES),
        ("numbers", numbers, numeric_features),
    ])
    return make_pipeline(preprocessing, classifier)


def select_model(train, validation, numeric_features, candidates):
    """Choose by validation average precision, breaking ties by input order."""
    best_model = None
    best_score = -1.0
    best_parameters = None
    for parameters, classifier in candidates:
        model = build_pipeline(numeric_features, classifier)
        model.fit(train, train[TARGET])
        scores = model.predict_proba(validation)[:, 1]
        average_precision = average_precision_score(validation[TARGET], scores)
        if average_precision > best_score:
            best_model = model
            best_score = average_precision
            best_parameters = parameters
    return best_model, best_parameters


def choose_threshold(labels, scores):
    """Choose the probability threshold with the best validation F1."""
    precision, recall, thresholds = precision_recall_curve(labels, scores)
    # The final precision and recall pair has no associated threshold.
    precision, recall = precision[:-1], recall[:-1]
    total = precision + recall
    f1 = np.divide(2 * precision * recall, total,
                   out=np.zeros_like(total), where=total > 0)
    return thresholds[f1.argmax()]


def evaluate_model(name, model, validation, test, parameters):
    """Choose a threshold on validation and score the same held-out flights."""
    validation_scores = model.predict_proba(validation)[:, 1]
    threshold = choose_threshold(validation[TARGET], validation_scores)
    test_scores = model.predict_proba(test)[:, 1]
    labels = test[TARGET]
    predicted = test_scores >= threshold
    return {
        "model": name,
        **parameters,
        "threshold": threshold,
        "test_flights": len(test),
        "test_delay_rate": labels.mean(),
        "validation_average_precision": average_precision_score(
            validation[TARGET], validation_scores
        ),
        "average_precision": average_precision_score(labels, test_scores),
        "precision": precision_score(labels, predicted, zero_division=0),
        "recall": recall_score(labels, predicted, zero_division=0),
        "f1": f1_score(labels, predicted, zero_division=0),
        "roc_auc": roc_auc_score(labels, test_scores),
    }


def fit_models(train, validation):
    """Fit the baseline and tune both model families on the same flights."""
    dummy = DummyClassifier(strategy="prior")
    dummy.fit(train, train[TARGET])
    models = {"dummy_prior": (dummy, {})}
    for features, numbers in [
        ("schedule", SCHEDULE_NUMBERS),
        ("weather", SCHEDULE_NUMBERS + WEATHER_NUMBERS),
    ]:
        logistic = [
            ({"C": c}, LogisticRegression(C=c, max_iter=500))
            for c in C_VALUES
        ]
        forests = [
            ({"max_depth": depth}, RandomForestClassifier(
                n_estimators=64, max_depth=depth, min_samples_leaf=25,
                max_samples=0.5, random_state=SEED, n_jobs=2,
            ))
            for depth in FOREST_DEPTHS
        ]
        families = [("logistic", logistic), ("forest", forests)]
        for family, candidates in families:
            name = f"{family}_{features}"
            print(f"Training {name}...", flush=True)
            models[name] = select_model(train, validation, numbers, candidates)
    return models


def compare_models(train, validation, test, models=None):
    """Score the baseline and four models on the same held-out flights."""
    if models is None:
        models = fit_models(train, validation)
    return pd.DataFrame([
        evaluate_model(name, model, validation, test, parameters)
        for name, (model, parameters) in models.items()
    ])


def weather_importance(models, validation, repeats=5):
    """Shuffle weather within airport and UTC cutoff month on validation."""
    rng = np.random.default_rng(SEED)
    strata = validation.groupby(
        ["origin", validation["weather_cutoff_utc"].dt.month], sort=False
    ).indices.values()
    orders = []
    for _ in range(repeats):
        order = np.arange(len(validation))
        for rows in strata:
            order[rows] = rng.permutation(rows)
        orders.append(order)

    features = validation[SCHEDULE_CATEGORIES + SCHEDULE_NUMBERS
                          + WEATHER_NUMBERS]
    labels = validation[TARGET]
    results = []
    for name in ("logistic_weather", "forest_weather"):
        model, _ = models[name]
        baseline = average_precision_score(
            labels, model.predict_proba(features)[:, 1]
        )
        for group, columns in WEATHER_GROUPS.items():
            shuffled = features.copy()
            values = features[columns].to_numpy()
            drops = []
            for order in orders:
                # Move the amount and accumulation period together for rain.
                shuffled[columns] = values[order]
                scores = model.predict_proba(shuffled)[:, 1]
                shuffled_ap = average_precision_score(labels, scores)
                drops.append(baseline - shuffled_ap)
            results.append({
                "model": name, "weather_group": group, "repeats": repeats,
                "validation_flights": len(validation),
                "baseline_average_precision": baseline,
                "mean_ap_drop": np.mean(drops), "shuffle_sd": np.std(drops),
            })
    return pd.DataFrame(results).sort_values(
        ["model", "mean_ap_drop"], ascending=[True, False]
    )


def main():
    """Run the chronological comparison and save the metrics as a CSV."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path,
        default=PROJECT_ROOT / "data" / "processed" / "model_metrics.csv",
    )
    parser.add_argument(
        "--importance-output", type=Path,
        help="Default: weather_importance.csv next to the metrics CSV.",
    )
    args = parser.parse_args()
    importance_output = args.importance_output or args.output.with_name(
        "weather_importance.csv"
    )
    if args.output.resolve() == importance_output.resolve():
        parser.error("Use separate output paths for the two tables.")
    train, validation, test = split_by_time(load_model_data())
    for name, split in [("Train", train), ("Validation", validation),
                        ("Test", test)]:
        print(f"{name}: {len(split):,} flights, {split[TARGET].mean():.2%} "
              "delayed", flush=True)
    models = fit_models(train, validation)
    results = compare_models(train, validation, test, models)
    importance = weather_importance(models, validation)
    print(results.to_string(index=False, float_format="{:.4f}".format))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.output, index=False)
    print(f"Saved metrics to {args.output}")
    importance_output.parent.mkdir(parents=True, exist_ok=True)
    importance.to_csv(importance_output, index=False)
    print(importance.to_string(index=False, float_format="{:.4f}".format))
    print(f"Saved weather importance to {importance_output}")


if __name__ == "__main__":
    main()
