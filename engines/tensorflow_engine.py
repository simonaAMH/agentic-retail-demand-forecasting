import logging
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from keras.models import Sequential
from keras.layers import LSTM, Dense
from sklearn.metrics import mean_absolute_error, mean_squared_error

logger = logging.getLogger("production_agent")

class LSTMEngine:
    def __init__(self, window_size: int = 10):
        self.window_size = window_size
        self.scaler = MinMaxScaler()
        self.model = None

    def _create_sequences(self, data):
        """Private method to generate time-series sliding windows."""
        X, y = [], []
        for i in range(len(data) - self.window_size):
            X.append(data[i:i + self.window_size])
            y.append(data[i + self.window_size])
        return np.array(X), np.array(y)

    def prepare_and_scale_sequences(self, df, test_ratio: float = 0.15):
        """
        Executes a strict chronological split per store to prevent data leakage,
        then applies matrix isolation and scaling for 3D LSTM tensors.
        """
        X_train_list, X_test_list = [], []
        y_train_list, y_test_list = [], []

        for store_id in df['Store'].unique():
            store_data = df[df['Store'] == store_id].sort_values('Date')
            sales = store_data['Weekly_Sales'].values

            X_store, y_store = self._create_sequences(sales)

            n_test = int(len(X_store) * test_ratio)
            n_train = len(X_store) - n_test

            X_train_list.append(X_store[:n_train])
            X_test_list.append(X_store[n_train:])
            y_train_list.append(y_store[:n_train])
            y_test_list.append(y_store[n_train:])

        # Safe global concatenation of arrays
        X_train = np.concatenate(X_train_list)
        X_test = np.concatenate(X_test_list)
        y_train = np.concatenate(y_train_list)
        y_test = np.concatenate(y_test_list)

        # Scale data with strict leakage protection (fitting exclusively on train)
        self.scaler.fit(X_train.reshape(-1, 1))

        X_train_scaled = self.scaler.transform(X_train.reshape(-1, 1)).reshape(X_train.shape)
        X_test_scaled = self.scaler.transform(X_test.reshape(-1, 1)).reshape(X_test.shape)

        y_train_scaled = self.scaler.transform(y_train.reshape(-1, 1)).flatten()
        y_test_scaled = self.scaler.transform(y_test.reshape(-1, 1)).flatten()

        # Reshape directly into the 3D tensor format (Samples, Time Steps, Features) required by TensorFlow
        X_train_lstm = X_train_scaled.reshape((X_train_scaled.shape[0], X_train_scaled.shape[1], 1))
        X_test_lstm = X_test_scaled.reshape((X_test_scaled.shape[0], X_test_scaled.shape[1], 1))

        return X_train_lstm, X_test_lstm, y_train_scaled, y_test_scaled, y_test

    def build_and_fit(self, X_train_lstm, y_train_scaled, epochs: int = 15, batch_size: int = 32):
        """Builds and trains the sequential architecture of the recurrent neural network."""
        logger.info(f"Initializing LSTM network with input_shape=({self.window_size}, 1)...")
        
        self.model = Sequential([
            LSTM(50, activation='relu', input_shape=(self.window_size, 1)),
            Dense(1)
        ])
        self.model.compile(optimizer='adam', loss='mse')
        
        logger.info(f"Starting neural network training for {epochs} epochs...")
        history = self.model.fit(
            X_train_lstm, y_train_scaled,
            validation_split=0.1,
            epochs=epochs,
            batch_size=batch_size,
            verbose=0  # Disabling console log overkill for production execution
        )
        logger.info("LSTM model training completed successfully.")
        return history

    def evaluate(self, X_test_lstm, y_test_original):
        """Generates sequence predictions, reverse-scales outputs, and calculates absolute error metrics."""
        if self.model is None:
            raise ValueError("The LSTM model has not been trained yet.")
            
        y_pred_scaled = self.model.predict(X_test_lstm, verbose=0)
        y_pred = self.scaler.inverse_transform(y_pred_scaled)

        mae = mean_absolute_error(y_test_original, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test_original, y_pred))

        return mae, rmse
