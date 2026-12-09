"""
Alice Zeng
CSE 163 Section AD
Final Project: Flight Delay and Weather Analysis

This module analyzes departure delay rates and delay
severity by airport, scheduled departure period, and month.
"""

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt


AIRPORT_ORDER = ['SEA', 'DFW', 'JFK']

PERIOD_ORDER = [
    'Night',
    'Morning',
    'Afternoon',
    'Evening'
]

AIRPORT_COLORS = {
    'SEA': '#1f77b4',
    'DFW': '#ff7f0e',
    'JFK': '#2ca02c'
}


def get_departure_period(time: int) -> str:
    """Return the departure period for a scheduled HHMM time."""
    hour = time // 100

    if hour < 6:
        return 'Night'
    elif hour < 12:
        return 'Morning'
    elif hour < 18:
        return 'Afternoon'
    else:
        return 'Evening'


def prepare_flights(flights: pd.DataFrame) -> pd.DataFrame:
    """Add departure period and delay percentage columns."""
    flights = flights.copy()

    flights['departure_period'] = (
        flights['scheduled_departure_time'].apply(
            get_departure_period
        )
    )

    flights['delay_percent'] = flights['delayed'] * 100

    return flights


def plot_delay_rate_by_airport(flights: pd.DataFrame) -> None:
    """Plot the departure delay rate for each airport."""
    sns.catplot(
        data=flights,
        x='origin',
        y='delay_percent',
        hue='origin',
        order=AIRPORT_ORDER,
        palette=AIRPORT_COLORS,
        kind='bar',
        errorbar=None,
        legend=False
    )

    plt.xlabel('Airport')
    plt.ylabel('Delay Rate (%)')
    plt.title('2023 Departure Delay Rate by Airport')

    plt.savefig(
        'delay_rate_by_airport.png',
        dpi=300,
        bbox_inches='tight'
    )

    plt.close()


def plot_delay_rate_by_month(flights: pd.DataFrame) -> None:
    """Plot monthly departure delay rates by airport."""
    sns.relplot(
        data=flights,
        x='month',
        y='delay_percent',
        hue='origin',
        hue_order=AIRPORT_ORDER,
        palette=AIRPORT_COLORS,
        kind='line',
        marker='o',
        errorbar=None
    )

    plt.xlabel('Month')
    plt.ylabel('Delay Rate (%)')
    plt.title('2023 Monthly Departure Delay Rate by Airport')
    plt.xticks(range(1, 13))

    plt.savefig(
        'delay_rate_by_month.png',
        dpi=300,
        bbox_inches='tight'
    )

    plt.close()


def plot_delay_rate_by_departure_period(
    flights: pd.DataFrame
) -> None:
    """Plot delay rates by scheduled departure period."""
    sns.catplot(
        data=flights,
        x='departure_period',
        y='delay_percent',
        hue='origin',
        hue_order=AIRPORT_ORDER,
        palette=AIRPORT_COLORS,
        kind='bar',
        order=PERIOD_ORDER,
        errorbar=None
    )

    plt.xlabel('Scheduled Departure Period')
    plt.ylabel('Delay Rate (%)')
    plt.title('2023 Delay Rate by Scheduled Departure Period')

    plt.savefig(
        'delay_rate_by_departure_period.png',
        dpi=300,
        bbox_inches='tight'
    )

    plt.close()


def plot_delay_severity_by_airport(
    flights: pd.DataFrame
) -> None:
    """Plot median delay minutes among delayed flights by airport."""
    delayed_flights = flights[flights['delayed']]

    sns.catplot(
        data=delayed_flights,
        x='origin',
        y='departure_delay',
        hue='origin',
        order=AIRPORT_ORDER,
        palette=AIRPORT_COLORS,
        kind='bar',
        estimator='median',
        errorbar=None,
        legend=False
    )

    plt.xlabel('Airport')
    plt.ylabel('Median Delay (Minutes)')
    plt.title('2023 Median Delay Among Delayed Flights by Airport')

    plt.savefig(
        'delay_severity_by_airport.png',
        dpi=300,
        bbox_inches='tight'
    )

    plt.close()


def plot_delay_severity_by_departure_period(
    flights: pd.DataFrame
) -> None:
    """Plot median delay minutes by scheduled departure period."""
    delayed_flights = flights[flights['delayed']]

    sns.catplot(
        data=delayed_flights,
        x='departure_period',
        y='departure_delay',
        hue='origin',
        hue_order=AIRPORT_ORDER,
        palette=AIRPORT_COLORS,
        kind='bar',
        order=PERIOD_ORDER,
        estimator='median',
        errorbar=None
    )

    plt.xlabel('Scheduled Departure Period')
    plt.ylabel('Median Delay (Minutes)')
    plt.title('2023 Median Delay by Scheduled Departure Period')

    plt.savefig(
        'delay_severity_by_period.png',
        dpi=300,
        bbox_inches='tight'
    )

    plt.close()


def plot_delay_severity_by_month(
    flights: pd.DataFrame
) -> None:
    """Plot monthly median delay minutes among delayed flights."""
    delayed_flights = flights[flights['delayed']]

    sns.relplot(
        data=delayed_flights,
        x='month',
        y='departure_delay',
        hue='origin',
        hue_order=AIRPORT_ORDER,
        palette=AIRPORT_COLORS,
        kind='line',
        marker='o',
        estimator='median',
        errorbar=None
    )

    plt.xlabel('Month')
    plt.ylabel('Median Delay (Minutes)')
    plt.title('2023 Monthly Median Delay by Airport')
    plt.xticks(range(1, 13))

    plt.savefig(
        'delay_severity_by_month.png',
        dpi=300,
        bbox_inches='tight'
    )

    plt.close()


def print_delay_summary(flights: pd.DataFrame) -> None:
    """Print delay rate and severity summaries for the report."""
    delayed_flights = flights[flights['delayed']]

    print('\nDelay rate by airport (%):')
    print(
        flights.groupby('origin')['delay_percent'].mean()
    )

    print('\nMedian delay by airport (minutes):')
    print(
        delayed_flights.groupby(
            'origin'
        )['departure_delay'].median()
    )

    print('\n90th percentile delay by airport (minutes):')
    print(
        delayed_flights.groupby(
            'origin'
        )['departure_delay'].quantile(0.9)
    )

    print('\nDelay rate by departure period (%):')
    print(
        flights.groupby(
            ['origin', 'departure_period']
        )['delay_percent'].mean()
    )

    print('\nMedian delay by departure period (minutes):')
    print(
        delayed_flights.groupby(
            ['origin', 'departure_period']
        )['departure_delay'].median()
    )

    print('\nMonthly delay rate (%):')
    print(
        flights.groupby(
            ['origin', 'month']
        )['delay_percent'].mean()
    )

    print('\nMonthly median delay (minutes):')
    print(
        delayed_flights.groupby(
            ['origin', 'month']
        )['departure_delay'].median()
    )


def main() -> None:
    """Load cleaned flight data and generate RQ1 results."""
    flights = pd.read_csv(
        'data/clean_flights_2023.csv'
    )

    flights = prepare_flights(flights)

    # Delay rate analysis
    plot_delay_rate_by_airport(flights)
    plot_delay_rate_by_month(flights)
    plot_delay_rate_by_departure_period(flights)

    # Delay severity analysis
    plot_delay_severity_by_airport(flights)
    plot_delay_severity_by_departure_period(flights)
    plot_delay_severity_by_month(flights)

    # Numerical results for the final report
    print_delay_summary(flights)

    print('\nAll six flight visualizations saved successfully!')


if __name__ == '__main__':
    main()
