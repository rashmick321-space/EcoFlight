import os

from src.preprocessing import (
    PROJECT_ROOT, build_preprocessor, load_clean_data, split_grouped,
)
from src.fuel_predictor import FuelPredictorModel
from src.route_network import RouteNetwork

MODEL_PATH = os.path.join(PROJECT_ROOT, 'models', 'fuel_model.joblib')


def build_system(retrain=False):
    df, n_raw = load_clean_data()
    X_train, X_test, y_train, y_test, groups_train = split_grouped(df)

    model = FuelPredictorModel(build_preprocessor())
    loaded = False
    if os.path.exists(MODEL_PATH) and not retrain:
        try:
            model.load(MODEL_PATH)
            loaded = True
        except ValueError:
            loaded = False  # features changed: retrain below

    if not loaded:
        model.train(X_train, y_train, groups_train)
        os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
        model.save(MODEL_PATH)

    metrics = model.evaluate(X_test, y_test)
    network = RouteNetwork(df)

    return {
        'df': df,
        'n_raw': n_raw,
        'n_rows': len(df),
        'n_flights': int(df['flight_id'].nunique()),
        'model': model,
        'metrics': metrics,
        'network': network,
    }