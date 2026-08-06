import logging
import numpy as np
import pandas as pd
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import TimeSeriesSplit, GridSearchCV
from config import XGB_MODEL_PATH, XGB_FEATURES

logger = logging.getLogger("production_agent")

class XGBEngine:
    def __init__(self):
        self.model = XGBRegressor()
        self._is_loaded = False

    def load_model(self, path=XGB_MODEL_PATH):
        """Loads the saved model from disk if it exists (Lazy Loading Pattern)."""
        if self._is_loaded:
            return
            
        if not path.exists():
            raise FileNotFoundError(
                f"XGBoost model file not found at location {path}. "
                f"You must execute the training/tuning pipeline first."
            )
            
        try:
            self.model.load_model(str(path))
            self._is_loaded = True
            logger.info(f"XGBoost model loaded successfully from {path}")
        except Exception as e:
            logger.error(f"Error loading XGBoost model: {str(e)}")
            raise e

    def predict_recursive(self, df_clean, store_id: int, weeks_ahead: int = 1):
        """
        Predicts retail sales for N weeks into the future, using previous 
        predictions as history for subsequent steps (Recursive Forecasting).
        """
        # Ensure the model is loaded into memory before running inference
        self.load_model()

        # Filter and copy historical logs for the requested store identity
        store_data = df_clean[df_clean['Store'] == store_id].sort_values('Date').copy()
        if store_data.empty:
            raise ValueError(f"No historical records found for Store ID {store_id}")

        sales_history = list(store_data['Weekly_Sales'].values)
        last_date = store_data['Date'].max()

        predictions = []

        for step in range(weeks_ahead):
            next_date = last_date + pd.Timedelta(weeks=1)

            sales_lag_1 = sales_history[-1]
            sales_lag_4 = sales_history[-4]
            sales_rolling_mean_4 = sum(sales_history[-4:]) / 4

            row = {
                'Holiday_Flag': 0, # Defaults to 0; external tools can override context if needed
                'Year': next_date.year,
                'Month': next_date.month,
                'Week': int(next_date.isocalendar()[1]),
                'Sales_Lag_1': sales_lag_1,
                'Sales_Lag_4': sales_lag_4,
                'Sales_RollingMean_4': sales_rolling_mean_4
            }

            X_input = pd.DataFrame([row])[XGB_FEATURES]
            
            # Predict expects a NumPy array format (.values) for production efficiency
            pred = self.model.predict(X_input.values)[0]

            predictions.append({
                "week": step + 1,
                "date": str(next_date.date()),
                "predicted_weekly_sales": round(float(pred), 2)
            })

            sales_history.append(pred)
            last_date = next_date

        return predictions

    def evaluate_baseline(self, X_test, y_test):
        """Naive reference model: assumes current sales = previous week's sales."""
        baseline_pred = X_test['Sales_Lag_1']
        mae = mean_absolute_error(y_test, baseline_pred)
        rmse = np.sqrt(mean_squared_error(y_test, baseline_pred))
        return mae, rmse

    def train_and_save(self, X_train, y_train, save_path=XGB_MODEL_PATH):
        """Trains a model with robust default hyperparameter matrices and persists it to disk."""
        logger.info("Training base XGBoost regressor model...")
        self.model = XGBRegressor(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=5,
            random_state=42
        )
        self.model.fit(X_train, y_train)
        
        # Guarantee parent target directories exist before persisting data payload
        save_path.parent.mkdir(parents=True, exist_ok=True)
        self.model.save_model(str(save_path))
        self._is_loaded = True
        logger.info(f"Base XGBoost model successfully persisted to {save_path}")

    def tune_and_save(self, X_train, y_train, save_path=XGB_MODEL_PATH):
        """Runs validation search layers (GridSearchCV) using TimeSeriesSplit and saves optimal model state."""
        logger.info("Starting hyperparameter optimization layers (GridSearchCV)...")
        param_grid = {
            'n_estimators':  [100, 300, 400],
            'learning_rate': [0.03, 0.05, 0.06],
            'max_depth':     [4, 5, 6]
        }

        tscv = TimeSeriesSplit(n_splits=3)
        base_xgb = XGBRegressor(random_state=42)

        grid_search = GridSearchCV(
            base_xgb,
            param_grid,
            cv=tscv,
            scoring='neg_mean_absolute_error',
            n_jobs=-1,
            verbose=0
        )

        grid_search.fit(X_train, y_train)
        
        logger.info(f"Optimal parameters identified: {grid_search.best_params_}")
        logger.info(f"Best cross-validation layer MAE: {-grid_search.best_score_:.2f}")

        # Retain and save optimized estimator state
        self.model = grid_search.best_estimator_
        save_path.parent.mkdir(parents=True, exist_ok=True)
        self.model.save_model(str(save_path))
        self._is_loaded = True
        logger.info(f"Optimized model file successfully persisted to {save_path}")
        return grid_search.best_params_
