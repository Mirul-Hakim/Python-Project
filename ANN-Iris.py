# Penggunaan ANN untuk klasifikasi
import os
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, Dense  #----------------------------------------------------------
from tensorflow.keras.utils import to_categorical

os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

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

# Visualisasi dataset
sns.pairplot(data, hue='target', palette='Set1')
plt.title("Iris Flower Dataset Pairplot")
plt.show()

# Pisahkan ciri (features) dan sasaran (target)
X = data[['sepal length (cm)', 'sepal width (cm)', 'petal length (cm)', 'petal width (cm)']]
y = data['target']

# Tukarkan label target kepada bentuk one-hot encoding
encoder = LabelEncoder()
y_encoded = encoder.fit_transform(y)
y_categorical = to_categorical(y_encoded)

# Bahagikan data kepada set latih dan set ujian
X_train, X_test, y_train, y_test = train_test_split(X, y_categorical, test_size=0.3, random_state=42)

# Standardize ciri-ciri untuk meningkatkan prestasi ANN
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Bina model ANN
model = Sequential([
   # Dense(16, input_dim=X_train.shape[1], activation='relu'),  # Lapisan input dan hidden layer pertama
    #Dense(8, activation='relu'),  # Hidden layer kedua
    #Dense(3, activation='softmax')  # Lapisan output (3 kelas target)
     Input(shape=(X_train.shape[1],)),  # Lapisan input
    Dense(16, activation='relu'),
    Dense(8, activation='relu'),
    Dense(3, activation='softmax')  # Lapisan output
])

# Kompilasi model
model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

# Latih model
history = model.fit(X_train, y_train, epochs=100, batch_size=10, validation_data=(X_test, y_test))

# Evaluasi model
loss, accuracy = model.evaluate(X_test, y_test)
print(f"Test Accuracy: {accuracy * 100:.2f}%")

# Visualisasi sejarah latihan
plt.plot(history.history['accuracy'], label='Training Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.legend()
plt.title('Training and Validation Accuracy')
plt.show()

# Ramalan ke atas set ujian
y_pred = model.predict(X_test)
y_pred_classes = y_pred.argmax(axis=1)
y_test_classes = y_test.argmax(axis=1)

# Confusion Matrix
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
cm = confusion_matrix(y_test_classes, y_pred_classes)
print(cm)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=encoder.classes_)
disp.plot()
plt.title("Confusion Matrix")
plt.show()

# Laporan klasifikasi
print("Classification Report:")
print(classification_report(y_test_classes, y_pred_classes))


# Fungsi untuk ramal spesies bunga berdasarkan data baru
def predict_new_data(new_data):
    # Standardize data baru
    new_data_scaled = scaler.transform(new_data)
    predictions = model.predict(new_data_scaled)
    predicted_classes = predictions.argmax(axis=1)
    return [encoder.inverse_transform([cls])[0] for cls in predicted_classes]

# Data baru yang ingin diramal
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

print("Tamat")
