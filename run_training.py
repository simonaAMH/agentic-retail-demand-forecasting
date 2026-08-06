import logging
from data_processor import DataProcessor
from engines import LSTMEngine, XGBEngine
from config import XGB_FEATURES
from sklearn.metrics import mean_absolute_error, mean_squared_error
import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger("training_pipeline")

def execute_training_pipeline():

    processor = DataProcessor()
    df_clean = processor.load_and_transform()
    
    # ----------------------------------------------------
    # PHASE 1: XGBOOST
    # ----------------------------------------------------
    xgb_engine = XGBEngine()
    
    X = df_clean[XGB_FEATURES]
    y = df_clean['Weekly_Sales']
    split_date = df_clean['Date'].quantile(0.85)
    
    X_train, X_test = X[df_clean['Date'] <= split_date], X[df_clean['Date'] > split_date]
    y_train, y_test = y[df_clean['Date'] <= split_date], y[df_clean['Date'] > split_date]
    
    mae_base, rmse_base = xgb_engine.evaluate_baseline(X_test, y_test)
    xgb_engine.tune_and_save(X_train, y_train)
    
    predictions_test = xgb_engine.model.predict(X_test.values)

    mae_xgb = mean_absolute_error(y_test, predictions_test)
    rmse_xgb = np.sqrt(mean_squared_error(y_test, predictions_test))
    
    # ----------------------------------------------------
    # PHASE 2: LSTM
    # ----------------------------------------------------
    logger.info("Starting secondary experiment: LSTM Neural Network...")
    
    lstm_engine = LSTMEngine(window_size=10) # 10weeks sliding window
    
    X_train_lstm, X_test_lstm, y_train_sc, y_test_sc, y_test_orig = lstm_engine.prepare_and_scale_sequences(df_clean)
    
    lstm_engine.build_and_fit(X_train_lstm, y_train_sc, epochs=10, batch_size=64)
    mae_lstm, rmse_lstm = lstm_engine.evaluate(X_test_lstm, y_test_orig)
    
    # ----------------------------------------------------
    # PHASE 3:
    # ----------------------------------------------------
    print("\n" + "="*70)
    print("        FINAL PERFORMANCE COMPARISON TABLE")
    print("="*70)
    
    report_data = {
        'Model Architecture': ['Naive Baseline', 'XGBoost (Production)', 'LSTM Network (R&D)'],
        'MAE (Lower is Better)': [f"{mae_base:,.2f}$", f"{mae_xgb:,.2f}$", f"{mae_lstm:,.2f}$"],
        'RMSE (Error Penalty)': [f"{rmse_base:,.2f}$", f"{rmse_xgb:,.2f}$", f"{rmse_lstm:,.2f}$"]
    }
    
    print(pd.DataFrame(report_data).to_string(index=False))
    print("="*70)
    
    print("\n[ARCHITECTURE DECISION - PRODUCTION SELECTION]:")
    print("-> Why only XGBoost was chosen for the Agent's tools?")
    print("   1. EFFICIENCY & COST: XGBoost executes inference in microseconds and consumes")
    print("      negligible CPU resources. LSTM requires heavy matrix computations (advanced GPU/CPU).")
    print("   2. DATA CHARACTERISTICS: The Walmart dataset consists of structured tabular data.")
    print("      Decision trees (XGBoost) capture interactions with calendar features and lag metrics")
    print("      significantly better than a simple recurrent neural network on small data volumes.")
    print("   3. UNJUSTIFIED COMPLEXITY: The LSTM network yields similar or higher error rates,")
    print("      while introducing risks of overfitting and a massive code maintenance overhead.")
    print("="*70 + "\n")


if __name__ == "__main__":
    execute_training_pipeline()
