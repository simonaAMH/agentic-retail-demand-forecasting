from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = BASE_DIR / "data" / "Walmart.csv"
XGB_MODEL_PATH = BASE_DIR / "models" / "xgb_walmart_tuned.json"
LSTM_MODEL_PATH = BASE_DIR / "models" / "lstm_walmart.h5"

XGB_FEATURES = [
    'Holiday_Flag', 'Year', 'Month', 'Week',
    'Sales_Lag_1', 'Sales_Lag_4', 'Sales_RollingMean_4'
]

GEMINI_MODEL = "google_genai:gemini-3.1-flash-lite"
