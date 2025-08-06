# Penggunaan hyperparameter tuning
import os
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix, ConfusionMatrixDisplay
import joblib

# Path untuk file Excel
file_path = r"C:\Users\HP\Desktop\ML\iris_dataset_full.xlsx"

# Semak sama ada file wujud
if os.path.exists(file_path):
    print("File exists, proceeding with loading.")
    data = pd.read_excel(file_path)
else:
    print("File does not exist. Please check the file path.")
    exit()

# Jadual Data
print(data)

# Visualisasikan dataset
sns.pairplot(data, hue='target', palette='Set1')
plt.title("Iris Flower Dataset Pairplot")
plt.show()

# Pisahkan ciri (features) dan sasaran (target)
X = data[['sepal length (cm)', 'sepal width (cm)', 'petal length (cm)', 'petal width (cm)']]
y = data['target']

# Bahagikan data kepada set latih dan set ujian
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Inisiasi model Random Forest dengan hyperparameter tuning
param_grid = {
    'n_estimators': [50, 100, 150],
    'max_depth': [None, 10, 20, 30],
    'min_samples_split': [2, 5, 10]
}

grid_search = GridSearchCV(RandomForestClassifier(random_state=42), param_grid, cv=5)
grid_search.fit(X_train, y_train)
best_model = grid_search.best_estimator_
print("Best Parameters:", grid_search.best_params_)

# Buat ramalan ke atas set ujian
y_pred = best_model.predict(X_test)

# Tunjukkan ketepatan dan laporan klasifikasi
accuracy = accuracy_score(y_test, y_pred)
print(f"Accuracy: {accuracy * 100:.2f}%")
print("Confusion Matrix:")
cm = confusion_matrix(y_test, y_pred)
print(cm)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=best_model.classes_)
disp.plot()
plt.show()
print("Classification Report:")
print(classification_report(y_test, y_pred))

# Visualisasi Kepentingan Ciri
importances = best_model.feature_importances_
feature_names = X.columns
sns.barplot(x=importances, y=feature_names)
plt.title("Feature Importances in Random Forest")
plt.show()

# Simpan model untuk kegunaan masa depan
model_path = r"C:\Users\HP\Desktop\ML\iris_rf_model.joblib"
joblib.dump(best_model, model_path)
print("Model saved at:", model_path)

# Fungsi untuk ramal spesies bunga berdasarkan data baru
def predict_new_data(new_data):
    # Muat semula model yang telah disimpan
    model = joblib.load(model_path)
    prediction = model.predict(new_data)
    
    # Label untuk target
    target_names = {0: 'Iris-setosa', 1: 'Iris-versicolor', 2: 'Iris-virginica'}
    return [target_names[pred] for pred in prediction]

# Data baru yang ingin diramal dan ditambah ke dalam set data asal
new_data = pd.DataFrame({
    'sepal length (cm)': [5.1, 5.8],
    'sepal width (cm)': [3.5, 2.7],
    'petal length (cm)': [1.4, 5.1],
    'petal width (cm)': [0.2, 1.9]
})

# Panggil fungsi dan cetak ramalan untuk setiap data baru
predictions = predict_new_data(new_data)
for i, species in enumerate(predictions):
    print(f"Predicted Iris Species for new data {i+1}: {species}")

# Tambah data baru ke dalam DataFrame asal
new_data['target'] = [predictions.index(species) for species in predictions]  # Menetapkan nilai target berdasarkan ramalan
data_combined = pd.concat([data, new_data], ignore_index=True)

# Simpan set data gabungan ke dalam format Excel
combined_file_path = r"C:\Users\HP\Desktop\ML\iris_dataset_combined.xlsx"
data_combined.to_excel(combined_file_path, index=False)
print("Combined dataset saved at:", combined_file_path)

print("Tamat")