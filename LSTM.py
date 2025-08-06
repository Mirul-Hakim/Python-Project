import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.optimizers import Adam
from math import sqrt

# 1. Baca dan pra-proses data
df = pd.read_csv("MAP.csv")
df['Date'] = pd.to_datetime(df['Date'])
df['midpoint'] = df['midpoint'].str.replace(',', '').astype(float)

data = df[['midpoint']].values

# Simpan scaler supaya boleh guna semula
scaler = MinMaxScaler()
scaled_data = scaler.fit_transform(data)

# 2. Cipta dataset berurutan
def create_dataset(dataset, time_step=30):
    X, y = [], []
    for i in range(len(dataset)-time_step):
        X.append(dataset[i:(i+time_step), 0])
        y.append(dataset[i + time_step, 0])
    return np.array(X), np.array(y)

time_step = 30
X, y = create_dataset(scaled_data, time_step)
X = X.reshape((X.shape[0], X.shape[1], 1))

# 3. Model LSTM yang dinaik taraf
model = Sequential()
model.add(LSTM(units=100, return_sequences=True, input_shape=(time_step, 1)))
model.add(Dropout(0.2))
model.add(LSTM(units=100))
model.add(Dropout(0.2))
model.add(Dense(1))

# Optimizer dengan learning rate rendah
optimizer = Adam(learning_rate=0.001)

model.compile(optimizer=optimizer, loss='mean_squared_error')

# Early stopping callback
early_stop = EarlyStopping(monitor='loss', patience=5, restore_best_weights=True)

# Latih model
model.fit(X, y, epochs=100, batch_size=32, verbose=1, callbacks=[early_stop])

# 4. Ramalan ke hadapan
future_steps = 156  # 3 tahun
last_sequence = scaled_data[-time_step:]
future_predictions = []

for _ in range(future_steps):
    input_seq = last_sequence.reshape((1, time_step, 1))
    pred = model.predict(input_seq, verbose=0)[0][0]
    future_predictions.append(pred)
    last_sequence = np.append(last_sequence[1:], [[pred]], axis=0)

future_predictions = scaler.inverse_transform(np.array(future_predictions).reshape(-1, 1))

# 5. Kira persentil
p10 = np.percentile(future_predictions, 10)
p50 = np.percentile(future_predictions, 50)
p90 = np.percentile(future_predictions, 90)

# 6. Prestasi model (atas data latihan)
train_predict = model.predict(X, verbose=0)
train_predict = scaler.inverse_transform(train_predict)
y_actual = scaler.inverse_transform(y.reshape(-1, 1))

mse = mean_squared_error(y_actual, train_predict)
rmse = sqrt(mse)

# 7. Tarikh masa depan
last_date = df['Date'].iloc[-1]
future_dates = pd.date_range(start=last_date + pd.Timedelta(weeks=1), periods=future_steps, freq='W')

# 8. Plot Ramalan & Persentil
plt.figure(figsize=(14, 6))
plt.plot(df['Date'], df['midpoint'], label='Data Sebenar')
plt.plot(future_dates, future_predictions, label='Ramalan (hingga 2028)', color='orange')
plt.axhline(p10, linestyle='--', color='red', label=f'P10: {p10:.2f}')
plt.axhline(p50, linestyle='--', color='green', label=f'P50: {p50:.2f}')
plt.axhline(p90, linestyle='--', color='blue', label=f'P90: {p90:.2f}')

# Label nilai persentil
plt.text(future_dates[int(future_steps*0.1)], p10, f"{p10:.2f}", color='red', va='bottom')
plt.text(future_dates[int(future_steps*0.5)], p50, f"{p50:.2f}", color='green', va='bottom')
plt.text(future_dates[int(future_steps*0.9)], p90, f"{p90:.2f}", color='blue', va='bottom')

plt.title('Ramalan Harga & Persentil (P10, P50, P90)')
plt.xlabel('Tarikh')
plt.ylabel('Harga (midpoint)')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# 9. Plot Prestasi Latihan
plt.figure(figsize=(12, 5))
plt.plot(y_actual, label='Sebenar')
plt.plot(train_predict, label='Ramalan')
plt.title(f'Prestasi Model atas Data Latihan (RMSE = {rmse:.2f})')
plt.xlabel('Index')
plt.ylabel('Harga (midpoint)')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# 10. Cetak output
print("\nPersentil Harga Ramalan:")
print(f"P10 : {p10:.2f}")
print(f"P50 : {p50:.2f}")
print(f"P90 : {p90:.2f}")
print("\nPrestasi Model atas Data Latihan:")
print(f"MSE  : {mse:.2f}")
print(f"RMSE : {rmse:.2f}")
