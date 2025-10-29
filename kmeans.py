## CSC4025Z Artifical Intelligence
### Assignment 2: Neural Networks
### Department of Computer Science, University of Cape Town
### Authors: Unays Bhad (BHDUNA001), Channing Bellamy (BLLCHA013), Raaziq Parkar (PRKRAA002)
### Date: 29 October 2025

## KMEANS BASELINE "MODEL" FOR CANCER RISK PREDICTION

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.cluster import KMeans
from sklearn.metrics import f1_score, accuracy_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, classification_report

print("---Running kmeans---")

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


# Standardize the features for K-means - train and test dataset scaled independantly
scaler = StandardScaler()
x_train_scaled = scaler.fit_transform(x_train)
x_test_scaled = scaler.transform(x_test)


# Fit kmeans on training data where number of clusters = classifications classes (cancer types)
n_clusters = len(y.unique())
kmeans = KMeans(n_clusters=n_clusters, random_state=42)
kmeans.fit(x_train_scaled)
print("Fitting complete\n")

# Assigin each sample to a cluster [predicting...]
train_clusters = kmeans.predict(x_train_scaled)
test_clusters = kmeans.predict(x_test_scaled)


# Select which cluster represents which cancer class using majority rule:
#    - The clusters currently do not represent anything - eg cluster 0 repesents a group of similar items, of what ??
#    - Assign each cluster to the cancer class which is the most common among it.
# Creates dict {0: "Lung", ...} mapping of each cluster id and a cancer class

df_map = pd.DataFrame({"cluster": train_clusters, "label": y_train})
cluster_mapping = {}

for cluster, group in df_map.groupby("cluster"):
    labels = group["label"]
    most_common = labels.mode()[0]  # Select most common label/class
    cluster_mapping[cluster] = most_common


print("Cluster Assignment:")
for cluster, cancer_type in cluster_mapping.items():
    print(f"Cluster {cluster}: {cancer_type}")

# convert cluster predictions from number form to labelled
y_train_pred = [cluster_mapping[cluster] for cluster in train_clusters]
y_test_pred = [cluster_mapping[cluster] for cluster in test_clusters]


# metrics
train_accuracy = accuracy_score(y_train, y_train_pred)
test_accuracy = accuracy_score(y_test, y_test_pred)
train_f1 = f1_score(
    y_train, y_train_pred, average="weighted"
)  # weighted f1 -> less senstive to class imbalance
test_f1 = f1_score(y_test, y_test_pred, average="weighted")

print()
print(f"Train Accuracy: {train_accuracy}")
print(f"Train F1 Score: {train_f1}")
print(f"Test Accuracy: {test_accuracy}")
print(f"Test F1 Score: {test_f1}\n")


# There is no cluster assignment of colon and skin cancer: maybe can fix ??
# so the accuracy for these classes will always be 0

print("Confusion Matrix:")
print(confusion_matrix(y_test, y_test_pred), end="\n\n")

print("Classification Report:")
print(classification_report(y_test, y_test_pred, zero_division=0))
