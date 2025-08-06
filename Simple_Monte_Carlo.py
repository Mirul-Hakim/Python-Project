import numpy as np
import matplotlib.pyplot as plt

# === PARAMETER UTAMA ===
initial_price = 100          # Harga permulaan
mu = 0.05                    # Purata pulangan (expected return)
sigma = 0.2                  # Volatiliti (kadar ketidaktentuan)
days = 30                   # Tempoh ramalan (hari)
simulations = 1000          # Bilangan simulasi

# === SIMULASI MONTE CARLO ===
simulation_results = np.zeros((days, simulations))

for i in range(simulations):
    prices = [initial_price]
    for _ in range(1, days):
        shock = np.random.normal(loc=(mu / days), scale=(sigma / np.sqrt(days)))
        price = prices[-1] * (1 + shock)
        prices.append(price)
    simulation_results[:, i] = prices

# === PLOT HASIL SIMULASI ===
plt.figure(figsize=(10, 5))
plt.plot(simulation_results, color='lightblue', linewidth=0.5)
plt.title('Monte Carlo Simulation untuk Ramalan Harga')
plt.xlabel('Hari')
plt.ylabel('Harga Ramalan')
plt.grid(True)
plt.show()

median_price = np.median(simulation_results[-1, :])
print(f"Harga median selepas {days} hari: {median_price:.2f}")

mean_price = np.mean(simulation_results[-1, :])
print(f"Harga purata selepas {days} hari: {mean_price:.2f}")

p10 = np.percentile(simulation_results[-1, :], 10)
p90 = np.percentile(simulation_results[-1, :], 90)
print(f"Harga P10 (10% quantile): {p10:.2f}")
print(f"Harga P90 (90% quantile): {p90:.2f}")
