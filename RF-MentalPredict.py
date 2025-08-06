# library yang digunakan 
import os
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix, ConfusionMatrixDisplay
import joblib

# lokasi file untuk dianalisis
file_path = r"C:\Users\HP\Desktop\ML\Data_RF_2.1.xlsx"

# semak sama ada data atau file yang digunakan wujud dalam lokasi yang ditetapkan
if os.path.exists(file_path):
    print("Fail dikenalpasti, meneruskan dengan memuatkan fail.")
    data = pd.read_excel(file_path)
else:
    print("Fail tidak ditemui, sila semak semula lokasi fail.")
    exit()

# jadual data [174 baris x 9 lajur]
print(data)

# Jadualserakan untuk status mengikut kriteria
sns.pairplot(data, hue='Status', palette='Set1')
plt.title("Status Kesihatan Mental Dataset Pairplot")
plt.show()

# Pisahkan ciri (features) dan sasaran (status)
X = data[['Kemurungan', 'Kebimbangan', 'Tekanan', 'Domain_1','Domain_2','Domain_3','Domain_4']]
y = data['Status']

# Bahagikan data kepada set latihan dan set ujian
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# penggunaan model Random Forest dengan hyperparameter tuning
param_grid = {
    'n_estimators': [50, 100, 150],
    'max_depth': [None, 10, 20, 30],
    'min_samples_split': [2, 5, 10]
}

stratified_kfold = StratifiedKFold(n_splits=5)
grid_search = GridSearchCV(RandomForestClassifier(random_state=42), param_grid, cv=stratified_kfold)
grid_search.fit(X_train, y_train)
best_model = grid_search.best_estimator_
print("Parameter Terbaik:", grid_search.best_params_)

# Buat ramalan ke atas set ujian
y_pred = best_model.predict(X_test)

# Tunjukkan ketepatan dan laporan klasifikasi
accuracy = accuracy_score(y_test, y_pred)
print(f"Ketepatan: {accuracy * 100:.2f}%")
print("Matriks Kekeliruan:")
cm = confusion_matrix(y_test, y_pred)
print(cm)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=best_model.classes_)
disp.plot()
plt.show()
print("Laporan Klasifikasi:")
print(classification_report(y_test, y_pred))

# Selepas pembahagian data kepada set latihan dan ujian
print("Kiraan kelas dalam set latihan:")
print(y_train.value_counts())
print("Kiraan kelas dalam set ujian:")
print(y_test.value_counts())

# Jadual Kepentingan Ciri
importances = best_model.feature_importances_
feature_names = X.columns
sns.barplot(x=importances, y=feature_names)
plt.title("Ciri Penting untuk Hutan Rawak")
plt.show()

# Penyimpan model untuk kegunaan masa depan
model_path = r"C:\Users\HP\Desktop\ML\iris_rf_model.joblib"
joblib.dump(best_model, model_path)
print("Model saved at:", model_path)

# Fungsi untuk meramal status kesihatan mental berdasarkan data baru
def predict_new_data(new_data):
    # Muatkan semula model yang telah disimpan
    model = joblib.load(model_path)
    prediction = model.predict(new_data)

 # Label untuk status kesihatan mental
    target_names = {0: 'Sihat', 1: 'Berisiko', 2: 'Tidak Sihat'}
    return [target_names[pred] for pred in prediction]

# Data baru yang ingin diramal dan ditambah ke dalam set data asal
new_data = pd.DataFrame({
    'Kemurungan': [10, 17],
    'Kebimbangan': [14, 15],
    'Tekanan': [6, 18],
    'Domain_1': [30, 10],
    'Domain_2': [25, 12],
    'Domain_3': [20, 10],
    'Domain_4': [30, 9],
})

# Panggil fungsi dan cetak ramalan untuk setiap data baru
predictions = predict_new_data(new_data)
for i, mental in enumerate(predictions):
    print(f"Ramalan Status Kesihatan mental data baru {i+1}: {mental}")

# Tambah data baru ke dalam DataFrame asal
new_data['Status'] = [predictions.index(mental) for mental in predictions]  # Menetapkan status yang dikenalpasti berdasarkan ramalan
data_combined = pd.concat([data, new_data], ignore_index=True)

# Simpan set data gabungan ke dalam format Excel
combined_file_path = r"C:\Users\HP\Desktop\ML\Ramalan-Mental-Baru.xlsx"
data_combined.to_excel(combined_file_path, index=False)
print("Combined dataset saved at:", combined_file_path)

print("Tamat")