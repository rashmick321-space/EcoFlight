import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, RandomizedSearchCV
from sklearn.pipeline import Pipeline

from src.preprocessing import FEATURE_COLUMNS


class FuelPredictorModel:
    def __init__(self, preprocessor):
        self.pipeline = Pipeline([
            ('preprocessor', preprocessor),
            ('regressor', HistGradientBoostingRegressor(random_state=42)),
        ])
        self.best_model = None
        self.best_params = None
        self.cv_rmse = None

    def train(self, X_train, y_train, groups_train):
        param_dist = {
            'regressor__max_iter': [100, 200],
            'regressor__learning_rate': [0.03, 0.05, 0.1],
            'regressor__max_leaf_nodes': [31, 63, 127],
            'regressor__min_samples_leaf': [20, 50, 100],
        }
        search = RandomizedSearchCV(
            self.pipeline,
            param_distributions=param_dist,
            n_iter=6,
            cv=GroupKFold(n_splits=3),          # grouped by flight: no leakage
            scoring='neg_root_mean_squared_error',
            n_jobs=1,
            random_state=42,
        )
        search.fit(X_train, y_train, groups=groups_train)
        self.best_model = search.best_estimator_
        self.best_params = search.best_params_
        self.cv_rmse = float(-search.best_score_)
        return self.best_params

    def evaluate(self, X_test, y_test):
        pred = self.best_model.predict(X_test)
        return {
            'R2 Score': float(r2_score(y_test, pred)),
            'MAE': float(mean_absolute_error(y_test, pred)),
            'RMSE': float(np.sqrt(mean_squared_error(y_test, pred))),
            'CV RMSE': self.cv_rmse,
        }

    def save(self, path):
        joblib.dump({
            'model': self.best_model,
            'features': FEATURE_COLUMNS,
            'best_params': self.best_params,
            'cv_rmse': self.cv_rmse,
        }, path)

    def load(self, path):
        bundle = joblib.load(path)
        if bundle.get('features') != FEATURE_COLUMNS:
            raise ValueError("Saved model was trained on different features")
        self.best_model = bundle['model']
        self.best_params = bundle['best_params']
        self.cv_rmse = bundle['cv_rmse']
        return self