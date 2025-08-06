# Importing libraries
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix

# Loading the iris dataset
iris = load_iris()
iris_data = pd.DataFrame(data=iris.data, columns=iris.feature_names)
iris_data['target'] = iris.target

# Displaying the first few rows of the dataset
print(iris_data.head())

# Visualizing the dataset
sns.pairplot(iris_data, hue='target', palette='Set1')
plt.title("Iris Flower Dataset Pairplot")
plt.show()

# Splitting the data into training and testing sets
X = iris_data.iloc[:, :-1]  # Features
y = iris_data['target']       # Target variable
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Training a Random Forest Classifier
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Making predictions
y_pred = model.predict(X_test)

# Evaluating the model
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Data baru yang tidak diketahui dalam DataFrame
new_data = pd.DataFrame([[5.0, 3.5, 1.5, 0.2]], columns=iris.feature_names)

# Memprediksi jenis bunga menggunakan model yang telah dilatih
predicted_class = model.predict(new_data)

# Menyemak nama jenis bunga berdasarkan ramalan
flower_types = iris.target_names
predicted_flower = flower_types[predicted_class[0]]

print(f"Predicted flower type for the new data: {predicted_flower}")
