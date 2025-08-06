import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error

# Langkah 1: Baca data DAP
df = pd.read_csv("urea.csv")
df['Date'] = pd.to_datetime(df['Date'], errors='coerce', dayfirst=True)
# Pastikan 'midpoint' dalam format float, buang koma jika ada
df['midpoint'] = df['midpoint'].astype(str).str.replace(',', '', regex=False).astype(float)
df['midpoint'] = df['midpoint'].interpolate()
df.set_index('Date', inplace=True)

# Langkah 2: Normalize data
scaler = MinMaxScaler()
scaled_data = scaler.fit_transform(df[['midpoint']])

# Langkah 3: Fungsi untuk sliding window
def create_supervised_data(data, window_size=12):
    X, y = [], []
    for i in range(window_size, len(data)):
        X.append(data[i - window_size:i, 0])
        y.append(data[i, 0])
    return np.array(X), np.array(y)

window_size = 12  # guna 12 minggu sebagai input
X, y = create_supervised_data(scaled_data, window_size)

# Langkah 4: Train model ANN
model = MLPRegressor(hidden_layer_sizes=(100, 100), max_iter=1000, random_state=42)
model.fit(X, y)

# Tambahan: Nilai MSE dan RMSE untuk data asal
y_pred_scaled = model.predict(X)
y_true = y  # masih dalam bentuk normalized
mse = mean_squared_error(y_true, y_pred_scaled)
rmse = np.sqrt(mse)

print("MSE (data asal):", round(mse, 4))
print("RMSE (data asal):", round(rmse, 4))

# Langkah 5: Forecast 156 minggu (3 tahun)
last_window = scaled_data[-window_size:]
forecast_scaled = []

for _ in range(208):
    pred = model.predict(last_window.reshape(1, -1))[0]
    forecast_scaled.append(pred)
    last_window = np.roll(last_window, -1)
    last_window[-1] = pred

# Langkah 6: Inverse transform forecast
forecast = scaler.inverse_transform(np.array(forecast_scaled).reshape(-1, 1)).flatten()

# Langkah 7: Buat tarikh untuk forecast
forecast_index = pd.date_range(start=df.index[-1] + pd.Timedelta(weeks=1), periods=208, freq='W')
forecast_df = pd.DataFrame({'Forecast': forecast}, index=forecast_index)

# Langkah 8: Kira P10, P50, P90
p10 = np.percentile(forecast_df['Forecast'], 10)
p50 = np.percentile(forecast_df['Forecast'], 50)
p90 = np.percentile(forecast_df['Forecast'], 90)

print("Nilai P10:", round(p10, 2))
print("Nilai P50:", round(p50, 2))
print("Nilai P90:", round(p90, 2))

# Langkah 9: Plot hasil
plt.figure(figsize=(12, 6))
plt.plot(df.index, df['midpoint'], label='Sejarah', color='black')
plt.plot(forecast_df.index, forecast_df['Forecast'], label='Forecast (ANN)', color='blue')
plt.axhline(p10, color='red', linestyle='--', label=f'P10 = {round(p10,2)}')
plt.axhline(p50, color='green', linestyle='--', label=f'P50 = {round(p50,2)}')
plt.axhline(p90, color='orange', linestyle='--', label=f'P90 = {round(p90,2)}')
plt.title('Forecast Harga Baja DAP (3 Tahun) Guna ANN')
plt.xlabel('Tarikh')
plt.ylabel('Harga (RM/MT)')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()


