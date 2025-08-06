import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping

# ====== Fungsi ======
def preprocess_data(file_path):
    df = pd.read_csv(file_path)
    df['Date'] = pd.to_datetime(df['Date'], errors='coerce', dayfirst=True)
    df['midpoint'] = df['midpoint'].astype(str).str.replace(',', '', regex=False).astype(float)
    df['midpoint'] = df['midpoint'].interpolate()
    df.set_index('Date', inplace=True)
    return df

def create_supervised_lstm(data, window_size):
    X, y = [], []
    for i in range(window_size, len(data)):
        X.append(data[i - window_size:i, 0])
        y.append(data[i, 0])
    return np.array(X), np.array(y)

def forecast_lstm(model, last_window, steps):
    forecast_scaled = []
    input_seq = last_window.reshape(1, last_window.shape[0], 1)
    for _ in range(steps):
        pred = model.predict(input_seq, verbose=0)[0][0]
        forecast_scaled.append(pred)
        input_seq = np.append(input_seq[:, 1:, :], [[[pred]]], axis=1)
    return np.array(forecast_scaled)

def plot_forecast(df, train_df, test_df, forecast_df, p10, p50, p90, train_loss, test_loss, lower_80, upper_80, lower_95, upper_95):
    plt.figure(figsize=(14, 6))

    # Plot sejarah, train, test, forecast
    plt.subplot(2, 1, 1)
    plt.plot(df.index, df['midpoint'], label='Historical', color='black')
    plt.plot(train_df.index, train_df['Actual'], label='Training Set', color='blue')
    plt.plot(test_df.index, test_df['Actual'], label='Testing Set', color='orange')
    plt.plot(forecast_df.index, forecast_df['Forecast'], label='Forecast (LSTM)', color='green')
    plt.axhline(p10, color='red', linestyle='--', label=f'P10 = {round(p10,2)}')
    plt.axhline(p50, color='purple', linestyle='--', label=f'P50 = {round(p50,2)}')
    plt.axhline(p90, color='brown', linestyle='--', label=f'P90 = {round(p90,2)}')
    
    # Plot Upper and Lower bounds for 80% and 95%
    plt.fill_between(forecast_df.index, lower_80, upper_80, color='yellow', alpha=0.3, label='80% Confidence Interval')
    plt.fill_between(forecast_df.index, lower_95, upper_95, color='orange', alpha=0.3, label='95% Confidence Interval')

    plt.title('Ramalan Harga Baja Urea (156 Minggu) Guna LSTM')
    plt.xlabel('Tarikh')
    plt.ylabel('Harga (RM/MT)')
    plt.legend()
    plt.grid(True)

    # Train/Test Loss
    plt.subplot(2, 1, 2)
    plt.plot(train_loss, label='Train Loss', color='blue')
    plt.plot(test_loss, label='Test Loss', color='red')
    plt.title('Train & Test Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.show()

# ====== Main ======
file_path = "Petronas_urea.csv"
df = preprocess_data(file_path)

# StandardScaler
scaler = StandardScaler()
scaled_data = scaler.fit_transform(df[['midpoint']])

# Sliding window
window_size = 24
X, y = create_supervised_lstm(scaled_data, window_size)
X = X.reshape((X.shape[0], X.shape[1], 1))

# Train/Test Split
train_size = int(len(X) * 0.8)
X_train, X_test = X[:train_size], X[train_size:]
y_train, y_test = y[:train_size], y[train_size:]

# Matching index untuk train dan test
index = df.index[window_size:]
train_index = index[:train_size]
test_index = index[train_size:]

# Model
model = Sequential()
model.add(LSTM(128, return_sequences=True, activation='tanh', input_shape=(window_size, 1)))
model.add(Dropout(0.2))
model.add(LSTM(64, activation='tanh'))
model.add(Dropout(0.2))
model.add(Dense(1))
model.compile(optimizer='adam', loss='mse')

# Early stopping
es = EarlyStopping(patience=10, restore_best_weights=True)

# Fit
history = model.fit(X_train, y_train, epochs=200, validation_data=(X_test, y_test), callbacks=[es], verbose=1)

# Inverse transform y_train, y_test
train_pred = model.predict(X_train)
test_pred = model.predict(X_test)
y_train_inv = scaler.inverse_transform(y_train.reshape(-1, 1)).flatten()
y_test_inv = scaler.inverse_transform(y_test.reshape(-1, 1)).flatten()
train_pred_inv = scaler.inverse_transform(train_pred).flatten()
test_pred_inv = scaler.inverse_transform(test_pred).flatten()

# Dataframe untuk plot
train_df = pd.DataFrame({'Actual': y_train_inv, 'Predicted': train_pred_inv}, index=train_index)
test_df = pd.DataFrame({'Actual': y_test_inv, 'Predicted': test_pred_inv}, index=test_index)

# Forecast
last_window = scaled_data[-window_size:]
forecast_scaled = forecast_lstm(model, last_window, 156)
forecast = scaler.inverse_transform(forecast_scaled.reshape(-1, 1)).flatten()
forecast_index = pd.date_range(start=df.index[-1] + pd.Timedelta(weeks=1), periods=156, freq='W')
forecast_df = pd.DataFrame({'Forecast': forecast}, index=forecast_index)

# Percentile
p10 = np.percentile(forecast_df['Forecast'], 10)
p50 = np.percentile(forecast_df['Forecast'], 50)
p90 = np.percentile(forecast_df['Forecast'], 90)

# Loss
train_loss = history.history['loss']
test_loss = history.history['val_loss']
train_mse = mean_squared_error(y_train, train_pred)
test_mse = mean_squared_error(y_test, test_pred)
train_rmse = np.sqrt(train_mse)
test_rmse = np.sqrt(test_mse)

# Print result
print(f"P10: {round(p10, 2)} | P50: {round(p50, 2)} | P90: {round(p90, 2)}")
print(f"Train RMSE: {train_rmse:.4f} | Test RMSE: {test_rmse:.4f}")

# ====== Simpan Forecast dengan Interval ======
std_dev = forecast_df['Forecast'].std()
forecast_df['Lower 95%'] = forecast_df['Forecast'] - 1.96 * std_dev
forecast_df['Upper 95%'] = forecast_df['Forecast'] + 1.96 * std_dev
forecast_df['Lower 80%'] = forecast_df['Forecast'] - 1.28 * std_dev
forecast_df['Upper 80%'] = forecast_df['Forecast'] + 1.28 * std_dev

# Reset index untuk tarikh dalam kolum
forecast_df_reset = forecast_df.reset_index()
forecast_df_reset.rename(columns={'index': 'Tarikh Ramalan'}, inplace=True)

# Simpan ke Excel
forecast_df_reset.to_excel("forecast_output_test.xlsx", index=False)

# Papar preview jadual
print("\nPreview Jadual Ramalan:")
print(forecast_df_reset.head())

# Plot
plot_forecast(df, train_df, test_df, forecast_df, p10, p50, p90, train_loss, test_loss, 
              forecast_df['Lower 80%'], forecast_df['Upper 80%'], forecast_df['Lower 95%'], forecast_df['Upper 95%'])
