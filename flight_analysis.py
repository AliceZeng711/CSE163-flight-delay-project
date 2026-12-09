"""
Alice Zeng
CSE 163 Section AD
Final Project: Flight Delay and Weather Analysis

This module loads and cleans 2023 flight data for SEA, DFW,
and JFK, creates delay labels, and converts scheduled
departure times from local time to UTC.
"""

import pandas as pd


def load_flights() -> pd.DataFrame:
    """Read and combine all 12 months of 2023 flight data."""
    monthly_flights = []

    for month in range(1, 13):
        file_name = 'data/bts2023.' + str(month) + '.csv'
        month_data = pd.read_csv(file_name)
        monthly_flights.append(month_data)

    return pd.concat(monthly_flights, ignore_index=True)


def add_departure_times(flights: pd.DataFrame) -> pd.DataFrame:
    """Create local and UTC scheduled departure timestamps."""
    flights = flights.copy()

    flights['departure_hour'] = flights['CRS_DEP_TIME'] // 100
    flights['departure_minute'] = flights['CRS_DEP_TIME'] % 100

    flights['scheduled_departure_local'] = (
        pd.to_datetime(
            flights['FL_DATE'],
            format='%m/%d/%Y %I:%M:%S %p'
        )
        + pd.to_timedelta(
            flights['departure_hour'],
            unit='h'
        )
        + pd.to_timedelta(
            flights['departure_minute'],
            unit='m'
        )
    )

    sea_times = flights.loc[
        flights['ORIGIN'] == 'SEA',
        'scheduled_departure_local'
    ]

    dfw_times = flights.loc[
        flights['ORIGIN'] == 'DFW',
        'scheduled_departure_local'
    ]

    jfk_times = flights.loc[
        flights['ORIGIN'] == 'JFK',
        'scheduled_departure_local'
    ]

    sea_utc = (
        sea_times
        .dt.tz_localize(
            'America/Los_Angeles',
            ambiguous=False,
            nonexistent='shift_forward'
        )
        .dt.tz_convert('UTC')
    )

    dfw_utc = (
        dfw_times
        .dt.tz_localize(
            'America/Chicago',
            ambiguous=False,
            nonexistent='shift_forward'
        )
        .dt.tz_convert('UTC')
    )

    jfk_utc = (
        jfk_times
        .dt.tz_localize(
            'America/New_York',
            ambiguous=False,
            nonexistent='shift_forward'
        )
        .dt.tz_convert('UTC')
    )

    flights['scheduled_departure_utc'] = pd.concat([
        sea_utc,
        dfw_utc,
        jfk_utc
    ]).sort_index()

    return flights


def clean_flights(flights: pd.DataFrame) -> pd.DataFrame:
    """Filter flight records and prepare the cleaned dataset."""

    # Keep only departures from the three target airports.
    is_sea = flights['ORIGIN'] == 'SEA'
    is_dfw = flights['ORIGIN'] == 'DFW'
    is_jfk = flights['ORIGIN'] == 'JFK'

    target_airports = is_sea | is_dfw | is_jfk
    flights = flights[target_airports].copy()

    # Remove cancelled and diverted flights.
    not_cancelled = flights['CANCELLED'] == 0
    not_diverted = flights['DIVERTED'] == 0

    flights = flights[not_cancelled & not_diverted].copy()

    # A flight is delayed if it departs at least 15 minutes late.
    flights['delayed'] = flights['DEP_DELAY'] >= 15

    # Create scheduled departure timestamps.
    flights = add_departure_times(flights)

    # Create a unique identifier for each flight.
    flights['flight_id'] = (
        flights['FL_DATE'].astype(str)
        + '_'
        + flights['OP_UNIQUE_CARRIER'].astype(str)
        + '_'
        + flights['OP_CARRIER_FL_NUM'].astype(str)
        + '_'
        + flights['ORIGIN'].astype(str)
        + '_'
        + flights['DEST'].astype(str)
        + '_'
        + flights['CRS_DEP_TIME'].astype(str)
    )

    # Keep the columns needed for the project.
    cleaned_flights = flights[[
        'flight_id',
        'YEAR',
        'MONTH',
        'DAY_OF_WEEK',
        'FL_DATE',
        'OP_UNIQUE_CARRIER',
        'OP_CARRIER_FL_NUM',
        'ORIGIN',
        'DEST',
        'CRS_DEP_TIME',
        'scheduled_departure_local',
        'scheduled_departure_utc',
        'DEP_DELAY',
        'delayed',
        'CRS_ELAPSED_TIME',
        'DISTANCE'
    ]]

    # Use consistent column names for the flight-weather merge.
    cleaned_flights = cleaned_flights.rename(columns={
        'YEAR': 'year',
        'MONTH': 'month',
        'DAY_OF_WEEK': 'day_of_week',
        'FL_DATE': 'flight_date',
        'OP_UNIQUE_CARRIER': 'airline',
        'OP_CARRIER_FL_NUM': 'flight_number',
        'ORIGIN': 'origin',
        'DEST': 'destination',
        'CRS_DEP_TIME': 'scheduled_departure_time',
        'DEP_DELAY': 'departure_delay',
        'CRS_ELAPSED_TIME': 'scheduled_duration',
        'DISTANCE': 'distance'
    })

    return cleaned_flights


def validate_flights(flights: pd.DataFrame) -> None:
    """Check the completeness and consistency of cleaned flight data."""

    assert len(flights) > 0, 'The flight dataset is empty.'

    assert not flights.isna().any().any(), (
        'The cleaned dataset contains missing values.'
    )

    assert flights['flight_id'].is_unique, (
        'Duplicate flight IDs were found.'
    )

    assert set(flights['origin']) <= {'SEA', 'DFW', 'JFK'}, (
        'Unexpected origin airports were found.'
    )

    departure_times = pd.to_datetime(
        flights['scheduled_departure_utc'],
        errors='coerce',
        utc=True
    )

    assert departure_times.notna().all(), (
        'Invalid UTC departure timestamps were found.'
    )

    expected_delayed = flights['departure_delay'] >= 15

    assert (flights['delayed'] == expected_delayed).all(), (
        'Incorrect delay labels were found.'
    )


def main() -> None:
    """Run flight cleaning, validation, and CSV export."""

    flights = load_flights()

    print('Number of all 2023 flight records:')
    print(len(flights))

    cleaned_flights = clean_flights(flights)

    validate_flights(cleaned_flights)

    print('Final number of flights:')
    print(len(cleaned_flights))

    print('Number of delayed flights:')
    print(cleaned_flights['delayed'].sum())

    print('Overall delay rate:')
    print(cleaned_flights['delayed'].mean())

    for airport in ['SEA', 'DFW', 'JFK']:
        airport_flights = cleaned_flights[
            cleaned_flights['origin'] == airport
        ]

        print(airport, 'flight count:')
        print(len(airport_flights))

        print(airport, 'delay rate:')
        print(airport_flights['delayed'].mean())

    print('Duplicate flight IDs:')
    print(cleaned_flights['flight_id'].duplicated().sum())

    print('Missing values:')
    print(cleaned_flights.isna().sum().sum())

    print('Non-positive scheduled durations:')
    print((cleaned_flights['scheduled_duration'] <= 0).sum())

    cleaned_flights.to_csv(
        'data/clean_flights_2023.csv',
        index=False
    )

    print('Saved: data/clean_flights_2023.csv')


if __name__ == '__main__':
    main()
