"""Small, reproducible checks for the delay models and weather attribution."""

import numpy as np
import pandas as pd

from delay_model import (
    TARGET, WEATHER_GROUPS, WEATHER_NUMBERS, compare_models, fit_models,
    split_by_time,
    weather_importance,
)


def test_cutoff_boundaries():
    """Flights exactly at a split start belong to the later period."""
    data = pd.DataFrame({"weather_cutoff_utc": pd.to_datetime([
        "2023-08-31 23:59", "2023-09-01 00:00",
        "2023-10-31 23:59", "2023-11-01 00:00",
    ], utc=True)})
    train, validation, test = split_by_time(data)
    assert [list(part.index) for part in (train, validation, test)] == [
        [0], [1, 2], [3],
    ]


def make_flights(cutoff, destination):
    """Make rain predict delay and keep wind constant within each airport."""
    row = np.arange(512)
    delayed = row % 2 == 0
    seattle = row % 4 < 2
    return pd.DataFrame({
        "weather_cutoff_utc": pd.Timestamp(cutoff, tz="UTC"),
        "airline": "AA", "origin": np.where(seattle, "SEA", "DFW"),
        "destination": destination, "departure_hour": 10, "day_of_week": 2,
        "distance": 800, "scheduled_duration": 120,
        "month_sin": 0, "month_cos": 1,
        "temperature_c": 12, "wind_speed_mps": np.where(seattle, 1, 8),
        "visibility_m": 8000,
        "precipitation_mm": np.where(delayed, 4, 0),
        "precipitation_period_hours": 1, TARGET: delayed,
    })


def test_models_and_weather_importance():
    """Use known signals, an unseen destination, and a missing-weather row."""
    train = make_flights("2023-08-10", "ORD")
    validation = make_flights("2023-09-10", "LAX")
    test = make_flights("2023-11-10", "LAX")
    test.loc[0, WEATHER_NUMBERS] = np.nan
    models = fit_models(train, validation)
    metrics = compare_models(train, validation, test, models)
    metrics = metrics.set_index("model")
    assert len(metrics) == 5
    assert metrics["test_flights"].eq(len(test)).all()
    assert np.isclose(metrics.loc["dummy_prior", "average_precision"], 0.5)
    for family in ("logistic", "forest"):
        assert np.isclose(
            metrics.loc[family + "_schedule", "average_precision"], 0.5
        )
        assert metrics.loc[family + "_weather", "average_precision"] > 0.95

    original = validation.copy()
    importance = weather_importance(models, validation, repeats=3)
    for _, rows in importance.groupby("model"):
        drops = rows.set_index("weather_group")["mean_ap_drop"]
        assert set(drops.index) == set(WEATHER_GROUPS)
        assert drops["precipitation"] > 0.3
        assert np.isclose(drops["wind_speed"], 0)
    pd.testing.assert_frame_equal(validation, original)


if __name__ == "__main__":
    test_cutoff_boundaries()
    test_models_and_weather_importance()
    print("All delay model tests passed!")
