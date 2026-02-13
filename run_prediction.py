import warnings
warnings.simplefilter('ignore')

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score

# Load data
data = pd.read_csv("diabetesdata.csv")

print("=== Dataset Shape ===")
print(data.shape)
print()

print("=== First 5 Rows ===")
print(data.head())
print()

print("=== Dataset Info ===")
print(data.describe())
print()

print("=== Null Values ===")
print(data.isnull().sum())
print()

print("=== Outcome Distribution ===")
print(data['Outcome'].value_counts())
print()

print("=== Mean by Outcome ===")
print(data.groupby('Outcome').mean())
print()

# Prepare features and target
x = data.drop(columns='Outcome')
y = data['Outcome']

print(f"Features shape: {x.shape}")
print(f"Target shape:   {y.shape}")
print()

# Scale features
scaler = StandardScaler()
x = scaler.fit_transform(x)

# Split data
x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, random_state=20, stratify=y
)

print(f"Training set: {x_train.shape[0]} samples")
print(f"Test set:     {x_test.shape[0]} samples")
print()

# Train SVM model
model = SVC(kernel='linear')
model.fit(x_train, y_train)

# Evaluate
y_pred_train = model.predict(x_train)
train_accuracy = accuracy_score(y_pred_train, y_train)
print(f"Training Accuracy: {train_accuracy:.4f}")

y_pred = model.predict(x_test)
test_accuracy = accuracy_score(y_pred, y_test)
print(f"Test Accuracy:     {test_accuracy:.4f}")
print()

# Sample prediction
input_data = (6, 148, 72, 35, 0, 33.6, 0.627, 50)
inputdata = np.asarray(input_data).reshape(1, -1)
data_scaled = scaler.transform(inputdata)
prediction = model.predict(data_scaled)

print("=== Sample Prediction ===")
print(f"Input: {input_data}")
if prediction[0] == 1:
    print("Result: Diabetic")
else:
    print("Result: Non-Diabetic")
