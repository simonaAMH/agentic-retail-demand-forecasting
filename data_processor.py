import pandas as pd
from config import DATA_PATH

class DataProcessor:
    def __init__(self):
        self.df_clean = None
        
    def load_and_transform(self):
        if self.df_clean is not None:
            return self.df_clean
            
        if not DATA_PATH.exists():
            raise FileNotFoundError(f"Dataset is missing: {DATA_PATH}")
            
        df = pd.read_csv(DATA_PATH)
        df['Date'] = pd.to_datetime(df['Date'], format='%d-%m-%Y')
        df = df.sort_values(['Store', 'Date'])
        
        # Feature Engineering
        df['Year'] = df['Date'].dt.year
        df['Month'] = df['Date'].dt.month
        df['Week'] = df['Date'].dt.isocalendar().week.astype(int)
        
        df['Sales_Lag_1'] = df.groupby('Store')['Weekly_Sales'].shift(1)
        df['Sales_Lag_4'] = df.groupby('Store')['Weekly_Sales'].shift(4)
        df['Sales_RollingMean_4'] = df.groupby('Store')['Weekly_Sales'].transform(
            lambda x: x.shift(1).rolling(window=4).mean()
        )
        
        self.df_clean = df.dropna().copy()
        return self.df_clean

    def get_store_history(self, store_id: int) -> pd.DataFrame:
        df = self.load_and_transform()
        store_df = df[df['Store'] == store_id].sort_values('Date')
        if store_df.empty:
            raise ValueError(f"Store ID {store_id} not found.")
        return store_df
