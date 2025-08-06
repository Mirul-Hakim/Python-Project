import os
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, StratifiedShuffleSplit, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay
from sklearn.metrics import roc_curve, auc
from sklearn.preprocessing import label_binarize
import joblib

# Lokasi fail untuk dianalisis
file_path = r"C:\Users\HP\Desktop\ML\Data_17jan.xlsx"

# Semak kewujudan fail
if os.path.exists(file_path):
    print("Fail dikenalpasti, meneruskan dengan memuatkan fail.")
    data = pd.read_excel(file_path)
else:
    print("Fail tidak ditemui, sila semak semula lokasi fail.")
    exit()

# Paparkan data yang dimuatkan
print("\nData yang dimuatkan:")
print(data.head())

# Pairplot 
pairplot = sns.pairplot(data, hue='Status', palette='Set1')

# Tambah tajuk
fig = pairplot.fig  # pairplot
fig.subplots_adjust(top=0.92)  # Laraskan ruang di atas plot
fig.suptitle("Graf Plot Pasangan Status Kesihatan Mental", fontsize=16)  # Tambah tajuk

# Memaparkan graf
plt.show()

# Pisahkan ciri (features) dan sasaran (target)
X = data[['Kemurungan', 'Kebimbangan', 'Tekanan', 'Domain_1', 'Domain_2', 'Domain_3', 'Domain_4']]
y = data['Status']

# Bahagikan data kepada set latihan (70%) dan set ujian (30%) menggunakan stratify
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Inisialisasi StratifiedKFold untuk cross-validation (10 lipatan)
kf = StratifiedShuffleSplit(n_splits=10)

# Tetapkan grid parameter untuk tuning
param_grid = {
    'n_estimators': [50, 100, 150],
    'max_depth': [None, 10, 20],
    'min_samples_split': [2, 5, 10]
}

# GridSearchCV untuk tuning hyperparameter
grid_search = GridSearchCV(
    RandomForestClassifier(random_state=42, class_weight='balanced'),  # Menambah 'balanced' untuk class_weight
    param_grid,
    cv=kf,
    scoring='accuracy',
    n_jobs=-1
)

# Latih model menggunakan GridSearchCV pada set latihan
print("\nMelatih model menggunakan GridSearchCV...")
grid_search.fit(X_train, y_train)

# Model terbaik dari GridSearchCV
best_model = grid_search.best_estimator_
print("\nParameter Terbaik:", grid_search.best_params_)

# Proses K-fold cross-validation
accuracies = []
for fold, (train_index, val_index) in enumerate(kf.split(X_train, y_train), 1):
    X_train_fold, X_val_fold = X_train.iloc[train_index], X_train.iloc[val_index]
    y_train_fold, y_val_fold = y_train.iloc[train_index], y_train.iloc[val_index]
    
    # Latih model pada setiap fold dengan 'balanced' untuk menangani kelas tidak seimbang
    model = RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced')
    model.fit(X_train_fold, y_train_fold)
    
    # Ramal pada set validasi
    y_pred = model.predict(X_val_fold)
    
    # Simpan ketepatan
    accuracy = accuracy_score(y_val_fold, y_pred)
    accuracies.append(accuracy)
    print(f"Ketepatan pada Fold {fold}: {accuracy * 100:.2f}%")

# Purata ketepatan dari K-fold CV
print(f"\nPurata Ketepatan (10-fold CV) pada Set Latihan: {grid_search.best_score_ * 100:.2f}%")

# Ramal pada set ujian menggunakan model terbaik
y_pred_test = best_model.predict(X_test)

# Ketepatan pada set ujian
test_accuracy = accuracy_score(y_test, y_pred_test)
print(f"\nKetepatan pada Set Ujian: {test_accuracy * 100:.2f}%")

# Paparkan matriks kekeliruan
cm = confusion_matrix(y_test, y_pred_test)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=best_model.classes_)
disp.plot()
plt.title("Matriks Kekeliruan Model Hutan Rawak")
plt.show()
print('\nMatriks Kekeliruan:')
print(cm)

# Laporan klasifikasi
print("\nLaporan Klasifikasi:")
print(classification_report(y_test, y_pred_test, zero_division=0))

# Jadual Kepentingan Ciri
importances = best_model.feature_importances_
feature_names = X.columns
sns.barplot(x=importances, y=feature_names)
plt.title("Kepentingan Ciri Model Hutan Rawak")
plt.show()

# Simpan model untuk kegunaan masa depan
model_path = r"C:\Users\HP\Desktop\ML\iris_rf_model.joblib"
joblib.dump(best_model, model_path)
print("\nModel disimpan di:", model_path)

# Fungsi untuk meramal status kesihatan mental berdasarkan data baru
def predict_new_data(new_data):
    # Muatkan semula model yang telah disimpan
    model = joblib.load(model_path)
    prediction = model.predict(new_data)

    # Label untuk status kesihatan mental
    target_names = {0: 'Sihat', 1: 'Berisiko', 2: 'Tidak Sihat'}
    return [target_names[pred] for pred in prediction]

# Data baru untuk diramal
new_data = pd.DataFrame({
    'Kemurungan': [10, 17, 8],
    'Kebimbangan': [14, 15, 6],
    'Tekanan': [6, 18, 11],
    'Domain_1': [30, 10, 24],
    'Domain_2': [25, 12, 22],
    'Domain_3': [20, 10, 8],
    'Domain_4': [30, 9, 32],
})

# Ramal status kesihatan mental untuk data baru
predictions = predict_new_data(new_data)
for i, mental in enumerate(predictions):
    print(f"Ramalan Status Kesihatan Mental data baru {i+1}: {mental}")

# Tambah ramalan ke dalam set data asal
new_data['Status'] = [list({0: 'Sihat', 1: 'Berisiko', 2: 'Tidak Sihat'}.values()).index(mental) for mental in predictions]
data_combined = pd.concat([data, new_data], ignore_index=True)

# Simpan set data gabungan ke dalam fail Excel
combined_file_path = r"C:\Users\HP\Desktop\ML\Ramalan-Mental-Baru.xlsx"
data_combined.to_excel(combined_file_path, index=False)
print("\nSet data gabungan disimpan di:", combined_file_path)

# Langkah tambahan untuk ROC Curve
# Binarize label sasaran untuk lebih daripada dua kelas
y_test_binarized = label_binarize(y_test, classes=[0, 1, 2])  # Sesuaikan dengan bilangan kelas dalam dataset
y_pred_prob = best_model.predict_proba(X_test)  # Mendapatkan kebarangkalian ramalan untuk setiap kelas

# Kirakan ROC curve dan AUC untuk setiap kelas
fpr, tpr, thresholds = {}, {}, {}
roc_auc = {}

for i in range(len(best_model.classes_)):
    fpr[i], tpr[i], thresholds[i] = roc_curve(y_test_binarized[:, i], y_pred_prob[:, i])
    roc_auc[i] = auc(fpr[i], tpr[i])

# Plot ROC curve untuk setiap kelas
plt.figure(figsize=(10, 8))

for i in range(len(best_model.classes_)):
    plt.plot(fpr[i], tpr[i], label=f'Kelas {best_model.classes_[i]} (AUC = {roc_auc[i]:.2f})')

# Plot garis acuan (diagonal)
plt.plot([0, 1], [0, 1], color='navy', linestyle='--')

# Tambah tajuk dan label
plt.title('Graf Lengkung ROC Model Hutan Rawak')
plt.xlabel('Kadar Positif Palsu')
plt.ylabel('Kadar Positif Benar')
plt.legend(loc='lower right')

# Paparkan graf lengkung ROC
plt.show()

print("\nProses selesai.")
