## CSC4025Z Artifical Intelligence
### Assignment 2: Neural Networks
### Department of Computer Science, University of Cape Town
### Authors: Unays Bhad (BHDUNA001), Channing Bellamy (BLLCHA013), Raaziq Parkar (PRKRAA002)
### Date: 29 October 2025

## KNN BASELINE MODEL FOR CANCER RISK PREDICTION

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import f1_score, accuracy_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, classification_report

print("---Running knn---")

# Data partitioning -> directly from dataset
df = pd.read_csv("cancer-risk-factors.csv")

# Multiclass setup (Cancer_Type as target)
y = df["Cancer_Type"]
X = df.drop(
    columns=[c for c in ["Cancer_Type", "Risk_Level", "Patient_ID"] if c in df.columns]
)

# Stratified split (class imbalance aware)
x_train, x_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# Distibution of cancer types
print(y.value_counts())

# Standardize the features for KNN - train and test dataset scaled independantly
scaler = StandardScaler()
x_train_scaled = scaler.fit_transform(x_train)
x_test_scaled = scaler.transform(x_test)


# Fit KNN on training data
n_neighbors = 7  # 7 is optimal [3, 5, 7, 9, 11] tested - 11 is overfit
knn = KNeighborsClassifier(n_neighbors=n_neighbors)
print("Fitting...")
knn.fit(x_train_scaled, y_train)
print("Fitting complete\n")

# Predict using KNN
y_train_pred = knn.predict(x_train_scaled)
y_test_pred = knn.predict(x_test_scaled)


# metrics
train_accuracy = accuracy_score(y_train, y_train_pred)
test_accuracy = accuracy_score(y_test, y_test_pred)
train_f1 = f1_score(
    y_train, y_train_pred, average="weighted"
)  # weighted f1 -> less senstive to class imbalance
test_f1 = f1_score(y_test, y_test_pred, average="weighted")

print(f"Train Accuracy: {train_accuracy}")
print(f"Train F1 Score: {train_f1}")
print(f"Test Accuracy: {test_accuracy}")
print(f"Test F1 Score: {test_f1}\n")

print("Confusion Matrix:")
print(confusion_matrix(y_test, y_test_pred), end="\n\n")

print("Classification Report:")
print(classification_report(y_test, y_test_pred, zero_division=0))
