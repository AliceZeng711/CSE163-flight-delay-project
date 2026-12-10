# CSE163-flight-delay-project
CSE163 Final Project - Flight Delay and Weather Analysis

## Reproduce the 2023 departure-delay models

Run these commands from the repository root. The model was tested with
Python 3.9.6. The two input files, `data/clean_flights_2023.csv` and
`weather_outputs/weather_all_clean.csv`, are included in this repository.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install numpy==2.0.2 pandas==2.3.3 scikit-learn==1.6.1
PYTHONPATH=src python tests/test_delay_model.py
python src/delay_model.py
```

`src/delay_model.py` predicts a departure delay of at least 15 minutes
for flights departing SEA, DFW, and JFK. It calls `src/merge_data.py`
to find the latest weather observation at the origin available by two
hours before scheduled departure, with a three-hour lookback. The models
retain flights with missing weather. The script trains on prediction
cutoffs before September 1 UTC, tunes on September and October, and
evaluates on cutoffs from November 1 onward.

- `data/processed/model_metrics.csv` compares a constant baseline, logistic
  regression and random forest. Each trained model family uses schedule alone
  and schedule plus weather. Hyperparameters maximize validation average
  precision (AP). Classification thresholds maximize validation F1.
  The `average_precision`, `precision`, `recall`, `f1`, and `roc_auc` columns
  describe the held-out test flights.
- `data/processed/weather_importance.csv` measures each weather group's
  contribution on validation flights. The script shuffles observations within
  each origin airport and UTC cutoff month five times. Precipitation amount
  and measurement period move together. A positive `mean_ap_drop` means
  predictions ranked delays less accurately after shuffling. The
  `shuffle_sd` column measures variation across the five shuffles.
- `tests/test_delay_model.py` checks the split boundaries and runs the
  models on small flights with a known link between rainfall and delays,
  including a new destination and a flight with missing weather.
