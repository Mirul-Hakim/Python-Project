import os
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, Dense
from tensorflow.keras.utils import to_categorical
from keras_tuner import RandomSearch
from tensorflow.keras.optimizers import Adam
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay, roc_curve, auc
import numpy as np

# Set TensorFlow environment to avoid warning messages
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

# Path for the Excel file
file_path = r"C:\Users\HP\Desktop\ML\Data_17Jan.xlsx"

# Check if file exists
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
fig = pairplot.fig  # Dapatkan objek daripada pairplot
fig.subplots_adjust(top=0.92)  # Laraskan ruang di atas plot
fig.suptitle("Graf Plot Pasangan Status Kesihatan Mental", fontsize=16)  # Tambah tajuk

# Memaparkan graf
plt.show()


# Asingkan Ciri dan Sasaran
X = data[['Kemurungan', 'Kebimbangan', 'Tekanan', 'Domain_1', 'Domain_2', 'Domain_3', 'Domain_4']]
y = data['Status']

# Label Sasaran (encoded)
encoder = LabelEncoder()
y_encoded = encoder.fit_transform(y)
y_categorical = to_categorical(y_encoded)

# Piawaikan ciri-ciri untuk meningkatkan prestasi Rangkaian Neural Buatan (ANN)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Pembahagian Data 80% set latihan 20% set ujian
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y_categorical, test_size=0.2, random_state=42, stratify=y_encoded
)

print("Label Tersandikan:", list(encoder.classes_))

# Penalaan Hiperparameter
def build_model(hp):
    model = Sequential()
    model.add(Input(shape=(X_scaled.shape[1],)))
    
    # Tambah Lapisan Tersembunyi Berdasarkan Hiperparameter
    for i in range(hp.Int('num_layers', 1, 3)):
        model.add(Dense(
            units=hp.Int(f'units_{i}', min_value=8, max_value=64, step=8),
            activation=hp.Choice('activation', ['gelu', 'tanh', 'sigmoid'])
        ))
    model.add(Dense(3, activation='softmax'))  # lapisan output
    
    model.compile(
        optimizer=Adam(learning_rate=hp.Choice('learning_rate', [1e-2, 1e-3, 1e-4])),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    return model

# Penalaan Hiperparameter dengan KerasTuner
tuner = RandomSearch(
    build_model,
    objective='val_accuracy',
    max_trials=10,
    executions_per_trial=1,
    directory='Tuning_17Jan2025',
    project_name='Tuning-1'
)

# 10 lipatan keesahan silang
kf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
fold = 1

# latihan k-lipatan
for train_index, val_index in kf.split(X_train, y_encoded[:len(X_train)]):
    print(f"Lipatan Latihan {fold}...")
    X_train_fold, X_val_fold = X_train[train_index], X_train[val_index]
    y_train_fold, y_val_fold = y_train[train_index], y_train[val_index]

    # menggunakan penalaan hiperparameter dalam lipatan
    tuner.search(X_train_fold, y_train_fold, epochs=50, batch_size=10, validation_data=(X_val_fold, y_val_fold))
    
    # pemilihan hiperparamater terbaik untuk lipatan
    best_hps = tuner.get_best_hyperparameters(num_trials=1)[0]
    print(f"""
    Hiperparameter Terbaik Untuk Lipatan {fold}:
    - Bilangan Lapisan: {best_hps.get('num_layers')}
    - Bilangan Unit Setiap Lapisan: {[best_hps.get(f'units_{i}') for i in range(best_hps.get('num_layers'))]}
    - Fungsi Pengaktif: {best_hps.get('activation')}
    - Kadar Pembelajaran: {best_hps.get('learning_rate')}
    """)
    
    # Latih model terbaik
    best_model = tuner.hypermodel.build(best_hps)
    best_model.fit(X_train_fold, y_train_fold, epochs=100, batch_size=10, validation_data=(X_val_fold, y_val_fold))
    
    fold += 1

# Penilaian model
loss, accuracy = best_model.evaluate(X_test, y_test)
print(f"Ketepatan Ujian Model Terbaik: {accuracy * 100:.2f}%")

# Peramalan terhadap set ujian dan penyediaan laporan klasifikasi
y_pred = best_model.predict(X_test)
y_pred_classes = y_pred.argmax(axis=1)
y_test_classes = y_test.argmax(axis=1)

# Ramal Kebarangkalian untuk kegunaan lengkung ROC
y_pred_proba = best_model.predict(X_scaled)

# fungsi untuk plot lengkung ROC
def plot_roc_curve(y_true, y_pred_proba):
    fpr = {}
    tpr = {}
    roc_auc = {}
    for i in range(y_true.shape[1]):  
        fpr[i], tpr[i], _ = roc_curve(y_true[:, i], y_pred_proba[:, i])
        roc_auc[i] = auc(fpr[i], tpr[i])

    # Plot
    plt.figure(figsize=(10, 7))
    for i in range(y_true.shape[1]):
        plt.plot(fpr[i], tpr[i], lw=2, label=f'Class {encoder.classes_[i]} (AUC = {roc_auc[i]:.2f})')
    
    plt.plot([0, 1], [0, 1], color='grey', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('Kadar Positif Palsu')
    plt.ylabel('Kadar Positif Benar')
    plt.title('Graf Lengkung ROC Model Rangkaian Neural Buatan')
    plt.legend(loc="lower right")
    plt.show()


# Matrik Kekeliruan
cm = confusion_matrix(y_test_classes, y_pred_classes)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=encoder.classes_)
disp.plot()
plt.title("Matriks Kekeliruan Model Rangkaian Neural Buatan")
plt.show()
print("Matriks Kekeliruan:")
print(cm)

print("Laporan Klasifikasi:")
print(classification_report(y_test_classes, y_pred_classes, zero_division=0))

label_mapping = {
    0: "sihat",
    1: "berisiko",
    2: "tidak sihat"
}

# Ramalan data kesihatan mental yang baharu
def predict_new_data(new_data):
    new_data_scaled = scaler.transform(new_data)
    predictions = best_model.predict(new_data_scaled)
    for i, prediction in enumerate(predictions):
        print(f"Data {i+1} - Kebarangkalian: {prediction}")
    predicted_classes = predictions.argmax(axis=1)
    #return [encoder.inverse_transform([cls])[0] for cls in predicted_classes]
    return [label_mapping[cls] for cls in predicted_classes]

# Data kesihatan mental yang akan diramal
new_data = pd.DataFrame({
    'Kemurungan': [10, 17, 8],
    'Kebimbangan': [14, 15, 6],
    'Tekanan': [6, 18, 11],
    'Domain_1': [30, 10, 24],
    'Domain_2': [25, 12, 22],
    'Domain_3': [20, 10, 8],
    'Domain_4': [30, 9, 32],
})

predictions = predict_new_data(new_data)
for i, status in enumerate(predictions):
    print(f"Ramalan Status Kesihatan Mental data baru {i+1}: {status}")

# paparkan lengkung ROC
plot_roc_curve(y_categorical, y_pred_proba)

print("\nProses selesai.")