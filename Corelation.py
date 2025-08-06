import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# Muat naik fail Excel
file_path = r"C:\Users\HP\Desktop\corelation.xlsx"
data = pd.read_excel(file_path)

# Paparkan beberapa baris pertama untuk memahami struktur data
print("Dataset:")
print(data.head())

# Kira matriks korelasi Pearson
correlation_matrix = data.corr(method='pearson')

# Paparkan matriks korelasi
print("\nMatriks Korelasi Pearson:")
print(correlation_matrix)

# Visualisasi matriks korelasi menggunakan heatmap
plt.figure(figsize=(10, 8))
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', fmt='.2f')
plt.title('Peta Haba Ujian Korelasi Pearson')
plt.show()