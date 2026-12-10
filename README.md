# CSE 163 Final Project: Flight Delay and Weather Analysis

## Project Overview

**Can Weather Improve Flight Delay Predictions?**

This project analyzes 2023 flight departure delays at three
major U.S. airports: SEA, DFW, and JFK.

Using flight records from the Bureau of Transportation
Statistics (BTS) and historical weather observations from
NOAA, we investigate flight delay patterns and evaluate
whether weather information improves machine learning
predictions beyond schedule-only information.

A flight is classified as delayed if it departs at least
15 minutes late.

## Team Members

CSE 163, Section AD, Autumn 2026

- Alice Zeng
- Wendy Shi
- Samuel Xiao

## Research Questions

1. How do delay rates and delay severity vary across SEA,
   DFW, and JFK by departure period and month?

2. How well can schedule-only information predict a
   departure delay?

3. How much additional predictive value does weather
   provide?

## Data Sources

### Flight Data

Source: Bureau of Transportation Statistics (BTS)

https://www.transtats.bts.gov/DL_SelectFields.aspx

We use the 2023 Reporting Carrier On-Time Performance
dataset from January through December.

The project focuses on flights departing from:

- SEA: Seattle-Tacoma International Airport
- DFW: Dallas/Fort Worth International Airport
- JFK: John F. Kennedy International Airport

The flight cleaning process removes canceled and diverted
flights, creates unique flight IDs and delay labels, and
converts scheduled departure times from local time to UTC.

The cleaned flight dataset contains 572,082 records.

The cleaned data is located at:

`data/clean_flights_2023.csv`

To reproduce the flight cleaning process from scratch,
download the 12 monthly BTS CSV files and place them in
the `data/` directory.

Name the files `bts2023.1.csv` through `bts2023.12.csv`.

The required BTS columns are:

- YEAR
- MONTH
- DAY_OF_WEEK
- FL_DATE
- OP_UNIQUE_CARRIER
- OP_CARRIER_FL_NUM
- ORIGIN
- DEST
- CRS_DEP_TIME
- DEP_DELAY
- CANCELLED
- DIVERTED
- CRS_ELAPSED_TIME
- DISTANCE

The flight cleaning script expects FL_DATE to use the
format `%m/%d/%Y %I:%M:%S %p`.

### Weather Data

Source: NOAA National Centers for Environmental
Information (NCEI), Global Hourly dataset.

https://www.ncei.noaa.gov/access/search/datasets/global-hourly/

We use historical weather observations from the following
airport-associated weather stations for 2023:

| Airport | Station ID |
|---------|------------|
| SEA | 72793024233 |
| DFW | 72259003927 |
| JFK | 74486094789 |

The weather variables include temperature, wind speed,
visibility, sea-level pressure, precipitation amount,
and precipitation measurement period.

The raw weather files are stored in the repository root:

- `sea.weather.2023.csv`
- `dfw,weather.csv`
- `jfk.weather.csv`

Weather preprocessing includes unit conversions, quality
flag filtering, missing value handling, invalid timestamp
removal, and duplicate removal.

The combined cleaned weather dataset contains 40,046
observations and is located at:

`weather_outputs/weather_all_clean.csv`

Missing weather measurements are retained as missing
values rather than automatically replaced with zero.

## Environment Setup

The machine learning models were tested using Python
3.9.6.

Clone the repository:

```sh
git clone https://github.com/AliceZeng711/CSE163-flight-delay-project.git
cd CSE163-flight-delay-project
```

Create and activate a virtual environment:

```sh
python3 -m venv .venv
source .venv/bin/activate
```

For Windows PowerShell, activate the environment using:

```powershell
.venv\Scripts\Activate.ps1
```

Install the required libraries:

```sh
python -m pip install numpy==2.0.2 pandas==2.3.3 scikit-learn==1.6.1 matplotlib "seaborn>=0.12" flake8
```

All subsequent commands should be run from the repository
root directory.

## Repository Structure

```text
CSE163-flight-delay-project/
|
|-- README.md
|-- .gitignore
|
|-- flight_analysis.py
|-- flight_visualizations.py
|-- weather_analysis.py
|-- test_weather.py
|
|-- sea.weather.2023.csv
|-- dfw,weather.csv
|-- jfk.weather.csv
|
|-- delay_rate_by_airport.png
|-- delay_rate_by_departure_period.png
|-- delay_rate_by_month.png
|-- delay_severity_by_airport.png
|-- delay_severity_by_month.png
|-- delay_severity_by_period.png
|
|-- data/
|   |-- clean_flights_2023.csv
|   |
|   |-- raw/
|   |   |-- clean_flights_sea_2023_01.csv
|   |   |-- weather_clean_sample.csv
|   |
|   |-- processed/
|       |-- model_metrics.csv
|       |-- weather_importance.csv
|       |-- precipitation_delay_summary.csv
|       |-- visibility_delay_summary.csv
|
|-- src/
|   |-- delay_model.py
|   |-- merge_data.py
|   |-- merged_analysis.py
|
|-- tests/
|   |-- test_delay_model.py
|   |-- test_flight_sample.py
|   |-- test_full_merge.py
|   |-- test_merge_data.py
|   |-- test_project.py
|
|-- figures/
|   |-- precipitation_delay_rate.png
|   |-- visibility_delay_rate.png
|
|-- weather_outputs/
    |-- weather_all_clean.csv
    |-- weather_clean_sample.csv
    |-- weather_SEA_2023_clean.csv
    |-- weather_DFW_2023_clean.csv
    |-- weather_JFK_2023_clean.csv
    |-- weather_coverage.csv
    |-- weather_missing_summary.csv
    |-- weather_numeric_summary.csv
    |-- monthly_temperature.csv
    |-- monthly_temperature.png
    |-- weather_missingness.png
    |-- counts_airport.csv
    |-- counts_report_type.csv
    |-- counts_station.csv
```

The structure above shows the main project files.
Additional copies of weather outputs may also be present
in the repository root.

The 12 original monthly BTS CSV files are required only
when reproducing the flight cleaning process from scratch.

## Python File Descriptions

### Flight Analysis

- `flight_analysis.py`: Loads and combines the 12 monthly
  BTS datasets, filters departures from the target
  airports, removes canceled and diverted flights,
  creates delay labels and unique flight IDs, converts
  departure timestamps to UTC, validates the cleaned
  data, and exports the final flight dataset.

- `flight_visualizations.py`: Analyzes departure delay
  rates and delay severity by airport, scheduled
  departure period, and month. Generates six
  visualizations and prints numerical summaries.

### Weather Analysis

- `weather_analysis.py`: Cleans NOAA weather observations,
  decodes measurement fields, handles missing values and
  quality flags, removes duplicate observations, and
  generates weather summary tables and visualizations.

### Flight-Weather Integration

- `src/merge_data.py`: Matches flights to the most recent
  eligible weather observation from their departure
  airport using a time-based merge.

- `src/merged_analysis.py`: Loads the full-year cleaned
  flight and weather datasets, performs the merge,
  analyzes precipitation and visibility relationships
  with flight delays, and generates summary tables
  and figures.

### Machine Learning

- `src/delay_model.py`: Prepares prediction features,
  performs chronological data splitting, trains and
  evaluates machine learning models, and measures
  weather feature importance.

### Testing

- `test_weather.py`: Tests weather unit conversions,
  quality flags, missing values, duplicate handling,
  UTC timestamps, station validation, and sample
  time boundaries.

- `tests/test_flight_sample.py`: Checks the cleaned
  flight sample for required columns, missing values,
  unique flight IDs, valid timestamps, origin airport,
  and correct delay labels.

- `tests/test_merge_data.py`: Tests flight-weather
  matching, row counts, airport consistency, expected
  weather matches, and weather age limits.

- `tests/test_full_merge.py`: Validates the full-year
  flight-weather integration, including match coverage,
  airport consistency, and prediction cutoff rules.

- `tests/test_project.py`: Validates cleaned weather
  sample structure, timestamps, measurement ranges,
  missing value policies, and precipitation fields.

- `tests/test_delay_model.py`: Checks chronological split
  boundaries and runs the prediction models on small
  datasets with known relationships between rainfall
  and delays, including unseen destinations and
  missing weather observations.

## Running the Project

### Step 1: Clean the Flight Data (Optional)

If `data/clean_flights_2023.csv` is already available,
this step can be skipped.

Otherwise, place the 12 monthly BTS CSV files in the
`data/` directory and run:

```sh
python flight_analysis.py
```

Output:

`data/clean_flights_2023.csv`

The script also prints flight counts, delay rates,
duplicate flight IDs, missing values, and the number
of non-positive scheduled durations.

### Step 2: Generate Flight Visualizations

Run:

```sh
python flight_visualizations.py
```

This script generates the following six figures in
the repository root:

- `delay_rate_by_airport.png`
- `delay_rate_by_departure_period.png`
- `delay_rate_by_month.png`
- `delay_severity_by_airport.png`
- `delay_severity_by_period.png`
- `delay_severity_by_month.png`

Delay rates represent the percentage of flights that
depart at least 15 minutes late.

Delay severity is measured using median delay minutes
among flights that are already classified as delayed.

The script also prints median delay, airport-level
90th percentile delay, and numerical summaries by
departure period and month.

### Step 3: Clean and Analyze Weather Data

Ensure the three original NOAA weather CSV files are
available in the repository root.

Run:

```sh
python weather_analysis.py
```

The script generates cleaned datasets, summary tables,
and figures in the `weather_outputs/` directory.

Main outputs include:

- `weather_all_clean.csv`
- `weather_coverage.csv`
- `weather_missing_summary.csv`
- `weather_numeric_summary.csv`
- `weather_clean_sample.csv`
- `monthly_temperature.csv`
- `monthly_temperature.png`
- `weather_missingness.png`

It also generates individual cleaned datasets for
SEA, DFW, and JFK.

### Step 4: Analyze Merged Flight and Weather Data

Each flight is matched to the most recent eligible
weather observation at its departure airport.

The prediction cutoff is two hours before scheduled
departure. Weather observations must occur at or
before this cutoff and may be no more than three hours
older than the cutoff.

This matching method avoids using future weather
observations in the prediction features.

Run:

```sh
python src/merged_analysis.py
```

The script automatically loads and merges the full-year
cleaned flight and weather datasets.

Outputs:

- `figures/precipitation_delay_rate.png`
- `figures/visibility_delay_rate.png`
- `data/processed/precipitation_delay_summary.csv`
- `data/processed/visibility_delay_summary.csv`

These results describe associations between weather
conditions and departure delay rates.

### Step 5: Reproduce the 2023 Departure-Delay Models

The two required model input files are:

- `data/clean_flights_2023.csv`
- `weather_outputs/weather_all_clean.csv`

Run the model tests and then train the models:

```sh
PYTHONPATH=src python tests/test_delay_model.py
python src/delay_model.py
```

For Windows PowerShell, set the Python module path
before running tests that import modules from `src/`:

```powershell
$env:PYTHONPATH = "src"
python tests/test_delay_model.py
python src/delay_model.py
```

The model predicts whether a flight will depart at
least 15 minutes late.

It calls `src/merge_data.py` to match flights with
eligible weather observations. Flights with missing
weather measurements are retained.

#### Model Features

Schedule-only features:

- Airline
- Origin airport
- Destination airport
- Local scheduled departure hour
- Day of week
- Flight distance
- Scheduled duration
- Cyclical month features (sine and cosine)

Additional weather features:

- Temperature
- Wind speed
- Visibility
- Precipitation amount
- Precipitation measurement period

Categorical features are processed using one-hot
encoding. Numerical features use median imputation,
missing value indicators, and standardization.

Preprocessing is fitted on the training data.

#### Chronological Data Split

The data is divided using UTC prediction cutoffs:

| Dataset | Prediction Cutoff |
|---------|-------------------|
| Training | Before September 1, 2023 |
| Validation | September 1 to October 31, 2023 |
| Testing | November 1, 2023 onward |

#### Models

The project compares five model configurations:

1. Dummy Classifier (constant prior baseline)
2. Logistic Regression (schedule only)
3. Random Forest (schedule only)
4. Logistic Regression (schedule and weather)
5. Random Forest (schedule and weather)

Hyperparameters are selected by maximizing validation
average precision (AP).

Classification thresholds are selected by maximizing
validation F1 scores.

All five model configurations are evaluated on the
same held-out test flights.

#### Model Evaluation

The evaluation metrics include:

- Average Precision (AP)
- Precision
- Recall
- F1 Score
- ROC-AUC

The model evaluation results are saved to:

`data/processed/model_metrics.csv`

#### Weather Feature Importance

Weather feature importance is measured using
permutation-based analysis on validation flights.

Weather observations are shuffled within each origin
airport and UTC cutoff month five times.

Precipitation amount and measurement period are
shuffled together.

A positive `mean_ap_drop` indicates that the model
ranked delayed flights less accurately after the
weather feature group was shuffled.

The `shuffle_sd` column measures variation across
the five shuffles.

Results are saved to:

`data/processed/weather_importance.csv`

## Running Tests

Run the following commands from the repository root.

### Weather Cleaning Tests

```sh
python test_weather.py
```

### Flight Sample Tests

```sh
python tests/test_flight_sample.py
```

### Weather Sample Tests

```sh
python tests/test_project.py
```

### Flight-Weather Merge Tests

```sh
PYTHONPATH=src python tests/test_merge_data.py
```

### Full-Year Integration Tests

```sh
PYTHONPATH=src python tests/test_full_merge.py
```

### Machine Learning Tests

```sh
PYTHONPATH=src python tests/test_delay_model.py
```

For Windows PowerShell, set `$env:PYTHONPATH = "src"`
and run the corresponding Python commands without
the `PYTHONPATH=src` prefix.

The sample-based tests require these files:

- `data/raw/clean_flights_sea_2023_01.csv`
- `data/raw/weather_clean_sample.csv`

These sample files are included in the project.

If the weather sample needs to be recreated, run
`weather_analysis.py` and copy the generated
`weather_outputs/weather_clean_sample.csv` into
`data/raw/`.

The sample flight-weather merge can also be reproduced:

```sh
python src/merge_data.py
```

Output:

`data/processed/merged_sample.csv`

## Code Quality

Run flake8 to check the Python source and testing files:

```sh
python -m flake8 flight_analysis.py flight_visualizations.py weather_analysis.py test_weather.py src tests
```

The project uses the main-method pattern for runnable
Python scripts.

## Reproducing the Main Results

Using the existing cleaned datasets, the main analysis
can be reproduced with the following commands:

```sh
python flight_visualizations.py
python src/merged_analysis.py
python src/delay_model.py
```

To reproduce the weather EDA outputs from the original
NOAA observations, also run:

```sh
python weather_analysis.py
```

To reproduce the cleaned flight dataset from the
original monthly BTS files, run:

```sh
python flight_analysis.py
```

Run the cleaning scripts before the main analysis
when regenerating the cleaned input datasets.

The merged-data analysis checks `data/raw/` before
the standard full-year data locations. If additional
full-year copies are placed there, ensure they match
the current cleaned datasets.

## Main Findings

- DFW had the highest overall departure delay rate,
  while JFK had the highest median delay among
  delayed flights.

- Evening flights had the highest delay rates across
  all three airports.

- Delay rates and delay severity varied by airport,
  departure period, and month.

- Schedule-only models performed better than the
  constant baseline.

- Adding weather information modestly improved
  held-out average precision for both logistic
  regression and random forest.

- Visibility and precipitation had the largest
  mean permutation importance among the evaluated
  weather feature groups for both models.

## Limitations

This analysis focuses on three airports and one year
of historical flight and weather observations.

The results may not generalize to other airports,
years, or operating conditions.

Weather measurements contain missing values,
particularly precipitation and pressure observations.

The cleaned flight dataset also contains one
non-positive scheduled duration that should be
considered when interpreting data quality.

The prediction models use historical weather
observations from the departure airport rather than
destination weather or future weather forecasts.

Other factors, including airline operations,
congestion, aircraft availability, and air traffic
restrictions, may also affect departure delays.

Observed relationships and model feature importance
should not be interpreted as causal effects.

## References

- Bureau of Transportation Statistics (BTS):
  https://www.transtats.bts.gov/

- NOAA National Centers for Environmental Information:
  https://www.ncei.noaa.gov/

- NumPy:
  https://numpy.org/

- pandas:
  https://pandas.pydata.org/

- Matplotlib:
  https://matplotlib.org/

- Seaborn:
  https://seaborn.pydata.org/

- scikit-learn:
  https://scikit-learn.org/

- CSE 163 Project Repository:
  https://github.com/AliceZeng711/CSE163-flight-delay-project