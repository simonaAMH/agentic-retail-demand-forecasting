import logging
from langchain_core.tools import tool
from data_processor import DataProcessor
from engines import XGBEngine

logger = logging.getLogger("production_agent")
data_proc = DataProcessor()
xgb_engine = XGBEngine()

@tool
def predict_store_demand(store_id: int, weeks_ahead: int = 1) -> dict:
    """
    Predicts future weekly sales (in dollars) for a specific retail store 
    over a given number of weeks in the future using the trained XGBoost model.
    
    Args:
        store_id (int): The unique identifier of the store (valid range: 1-45).
        weeks_ahead (int): How many weeks into the future to forecast (default is 1).
    """
    try:
        df_clean = data_proc.load_and_transform()
        predictions = xgb_engine.predict_recursive(df_clean, int(store_id), int(weeks_ahead))
        return {"status": "success", "store_id": store_id, "data": predictions}
    except Exception as e:
        logger.error(f"Error in predict_store_demand: {str(e)}")
        return {"status": "error", "message": str(e)}

@tool
def analyze_economic_impact(store_id: int) -> dict:
    """
    Analyzes historical correlation between weekly sales and macroeconomic indicators 
    (including Temperature, Fuel Price, CPI, and Unemployment rates) for a specific store.
    
    Args:
        store_id (int): The unique identifier of the store (valid range: 1-45).
    """
    try:
        df = data_proc.get_store_history(int(store_id))
        macro_cols = ['Temperature', 'Fuel_Price', 'CPI', 'Unemployment', 'Weekly_Sales']
        corr = df[macro_cols].corr()['Weekly_Sales'].to_dict()
        
        return {
            "status": "success",
            "store_id": store_id,
            "correlations_with_sales": {k: round(v, 4) for k, v in corr.items() if k != 'Weekly_Sales'}
        }
    except Exception as e:
        logger.error(f"Error in analyze_economic_impact: {str(e)}")
        return {"status": "error", "message": str(e)}

@tool
def detect_sales_anomalies(store_id: int) -> dict:
    """
    Identifies statistical anomalies in historical store sales. 
    Detects weeks where sales exceed or drop beyond +/- 2 standard deviations from the historical mean.
    
    Args:
        store_id (int): The unique identifier of the store (valid range: 1-45).
    """
    try:
        df = data_proc.get_store_history(int(store_id))
        mean_sales = df['Weekly_Sales'].mean()
        std_sales = df['Weekly_Sales'].std()
        
        upper_bound = mean_sales + (2 * std_sales)
        lower_bound = mean_sales - (2 * std_sales)
        
        anomalies = df[(df['Weekly_Sales'] > upper_bound) | (df['Weekly_Sales'] < lower_bound)]
        
        serialized_anomalies = [
            {
                "date": str(row['Date'].date()), 
                "sales": round(row['Weekly_Sales'], 2), 
                "type": "SPIKE" if row['Weekly_Sales'] > upper_bound else "DROP"
            }
            for _, row in anomalies.tail(5).iterrows()
        ]
        
        return {
            "status": "success",
            "store_id": store_id,
            "average_sales": round(mean_sales, 2),
            "recent_anomalies": serialized_anomalies
        }
    except Exception as e:
        logger.error(f"Error in detect_sales_anomalies: {str(e)}")
        return {"status": "error", "message": str(e)}
