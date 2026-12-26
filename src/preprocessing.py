import os
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_NAME = 'flight_fuel_dataset.csv'
TARGET = 'fuel_rate_kg_per_s'

# fuel_kg is NOT a feature: it is derived from the target (rate x duration).
NUMERIC_FEATURES = [
    'flight_duration_min', 'route_distance_km', 'origin_elevation_m',
    'destination_elevation_m', 'seconds_since_takeoff', 'fraction_of_flight',
    'segment_duration_s', 'origin_lat', 'origin_lon', 'destination_lat', 'destination_lon',
]
CATEGORICAL_FEATURES = ['aircraft_type']
FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def haversine_km(lat1, lon1, lat2, lon2):
    """Great-circle distance in km. Works on floats and pandas Series."""
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * 6371.0 * np.arcsin(np.sqrt(a))


def find_dataset(filename=DATASET_NAME):
    candidates = [
        os.path.join(PROJECT_ROOT, 'data', filename),
        os.path.join(PROJECT_ROOT, filename),
    ]
    for path in candidates:
        if os.path.exists(path):
            return path
    raise FileNotFoundError(f"Could not find '{filename}'. Looked in: {candidates}")


def load_clean_data(filename=DATASET_NAME):
    """Returns (cleaned_df, raw_row_count)."""
    df = pd.read_csv(find_dataset(filename))
    n_raw = len(df)

    if 'outside_flight_window' in df.columns:
        df = df[df['outside_flight_window'] == 0]

    required = [
        TARGET, 'flight_id', 'origin_icao', 'destination_icao', 'aircraft_type',
        'origin_lat', 'origin_lon', 'destination_lat', 'destination_lon',
        'flight_duration_min', 'fuel_kg',
    ]
    df = df.dropna(subset=required).copy()

    df['route_distance_km'] = haversine_km(
        df['origin_lat'], df['origin_lon'], df['destination_lat'], df['destination_lon'])
    return df, n_raw


def build_preprocessor():
    numeric = Pipeline([
        ('impute', SimpleImputer(strategy='median')),  # fitted on training folds only
        ('scale', StandardScaler()),
    ])
    categorical = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
    return ColumnTransformer([
        ('num', numeric, NUMERIC_FEATURES),
        ('cat', categorical, CATEGORICAL_FEATURES),
    ])


def split_grouped(df, test_size=0.2, random_state=42):
    """Splits by flight_id so no flight appears in both train and test."""
    X = df[FEATURE_COLUMNS]
    y = df[TARGET]
    groups = df['flight_id']
    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    train_idx, test_idx = next(splitter.split(X, y, groups))
    return (X.iloc[train_idx], X.iloc[test_idx],
            y.iloc[train_idx], y.iloc[test_idx],
            groups.iloc[train_idx])