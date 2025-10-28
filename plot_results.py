import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Confusion matrices
cm_baseline = np.array([
    [73, 10,  7,  0,  2],
    [13, 50, 10,  8,  3],
    [11,  6, 86,  0,  2],
    [ 1, 12, 10, 35,  3],
    [18,  5,  9, 16, 10]
])

cm_nn = np.array([
    [77, 10, 2, 0, 3],
    [9, 63, 6, 4, 2],
    [4, 3, 95, 0, 3],
    [0, 10, 8, 40, 3],
    [15, 5, 5, 9, 24]
])

# Class labels
labels = ["Breast", "Colon", "Lung", "Prostate", "Skin"]

# ---------------------------------------------------------------------
# 1️⃣ Plot side-by-side confusion matrices
# ---------------------------------------------------------------------
#fig, axes = plt.subplots(1, 2, figsize=(14, 6))
#
#sns.heatmap(
#    cm_baseline,
#    annot=True,
#    fmt="d",
#    cmap="Reds",
#    xticklabels=labels,
#    yticklabels=labels,
#    ax=axes[0]
#)
#axes[0].set_title("Confusion Matrix — Baseline Model")
#axes[0].set_xlabel("Predicted Label")
#axes[0].set_ylabel("True Label")
#
#sns.heatmap(
#    cm_nn,
#    annot=True,
#    fmt="d",
#    cmap="Blues",
#    xticklabels=labels,
#    yticklabels=labels,
#    ax=axes[1]
#)
#axes[1].set_title("Confusion Matrix — Neural Network")
#axes[1].set_xlabel("Predicted Label")
#axes[1].set_ylabel("True Label")
#
#plt.tight_layout()
#plt.show()

# ---------------------------------------------------------------------
# 2️⃣ Optional: Normalize confusion matrices to compare proportions
# ---------------------------------------------------------------------
cm_baseline_norm = cm_baseline / cm_baseline.sum(axis=1, keepdims=True)
cm_nn_norm = cm_nn / cm_nn.sum(axis=1, keepdims=True)

fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.75))

sns.heatmap(
    cm_baseline_norm,
    annot=True,
    fmt=".2f",
    cmap="Reds",
    xticklabels=labels,
    yticklabels=labels,
    ax=axes[0]
)
axes[0].set_title("Baseline (k-means)")

sns.heatmap(
    cm_nn_norm,
    annot=True,
    fmt=".2f",
    cmap="Blues",
    xticklabels=labels,
    yticklabels=labels,
    ax=axes[1]
)
axes[1].set_title("Neural Network")

for a in axes:
    a.tick_params(axis="y", rotation=0)

plt.suptitle("Normalized Confusion Matrices")
plt.tight_layout()
plt.show()


# ---------------------------------------------------------------------
# 1️⃣ Create DataFrames for each classification report
# ---------------------------------------------------------------------

# KNN BASELINE
baseline_data = {
    "class": ["Breast", "Colon", "Lung", "Prostate", "Skin"],
    "precision": [0.63, 0.60, 0.70, 0.59, 0.50],
    "recall": [0.79, 0.60, 0.82, 0.57, 0.17],
    "f1": [0.70, 0.60, 0.76, 0.58, 0.26],
}

nn_data = {
    "class": ["Breast", "Colon", "Lung", "Prostate", "Skin"],
    "precision": [0.73, 0.69, 0.82, 0.75, 0.69],
    "recall": [0.84, 0.75, 0.90, 0.66, 0.41],
    "f1": [0.78, 0.72, 0.86, 0.70, 0.52],
}

baseline_avg = {"precision": 0.61, "recall": 0.59, "f1": 0.58}
nn_avg = {"precision": 0.74, "recall": 0.75, "f1": 0.74}

# Create DataFrames
df_baseline = pd.DataFrame(baseline_data).assign(model="Baseline")
df_nn = pd.DataFrame(nn_data).assign(model="Neural Network")

df = pd.concat([df_baseline, df_nn], ignore_index=True)

# ---------------------------------------------------------------------
# 2️⃣ Plot per-class performance comparison
# ---------------------------------------------------------------------
sns.set(style="whitegrid", context="talk")
metrics = ["precision", "recall", "f1"]

for metric in metrics:
    if metric != "f1":
        break
    plt.figure(figsize=(7, 4))
    sns.barplot(
        data=df,
        x="class",
        y=metric,
        hue="model",
        palette="Set2"
    )
    plt.ylim(0, 1)
    plt.title(f"Per-Class {metric.capitalize()} Comparison")
    plt.tight_layout()
    plt.margins(0.0, 0.5)
    plt.show()

# ---------------------------------------------------------------------
# 3️⃣ Compare weighted averages (overall performance)
# ---------------------------------------------------------------------
avg_df = pd.DataFrame({
    "metric": ["precision", "recall", "f1"],
    "Baseline": [baseline_avg["precision"], baseline_avg["recall"], baseline_avg["f1"]],
    "Neural Network": [nn_avg["precision"], nn_avg["recall"], nn_avg["f1"]],
})

avg_df = avg_df.melt(id_vars="metric", var_name="model", value_name="score")

plt.figure(figsize=(6, 4))
sns.barplot(data=avg_df, x="metric", y="score", hue="model", palette="Set2")
plt.ylim(0, 1)
plt.title("Weighted Avg. Comparison")
plt.margins(0.0, 0.5)
plt.legend(fontsize=11)
plt.tight_layout()
plt.show()


# Load CSV results
df = pd.read_csv("results.csv")

# Show structure
#print(df.head())

# Set Seaborn style

sns.color_palette("Set2")

# ==========================================================
# 1️⃣ Overall metric distribution
# ==========================================================
#metrics = ["Validation Loss", "Test Loss", "Test Accuracy", "Test F1", "Test Precision", "Test Recall"]
#df[metrics].hist(bins=20, figsize=(12, 8))
#plt.suptitle("Distribution of Evaluation Metrics", y=1.02)
#plt.tight_layout()
#plt.show()

# ==========================================================
# 2️⃣ Boxplots per categorical hyperparameter
# ==========================================================
for cat_param in ["Optimizer", "Activation Function", "Batch Size", "Num Layers", "Dropout", "Learning Rate"]:
    plt.figure(figsize=(6, 4))
    sns.boxplot(x=cat_param, y="Validation Loss", data=df, linewidth=3.0, palette="Set2")
    plt.title(f"Validation Loss vs {cat_param}")
    plt.tight_layout()
    plt.show()

# ==========================================================
# 3️⃣ Heatmaps for numeric hyperparameters
# ==========================================================
# Example: Learning rate × Dropout heatmap of mean test accuracy
pivot_table = df.pivot_table(
    index="Learning Rate",
    columns="Num Layers",
    values="Validation Loss",
    aggfunc="mean"
)
plt.figure(figsize=(7, 5))
sns.heatmap(pivot_table, annot=True, fmt=".3f", cmap="viridis")
plt.title("Mean Validation Loss by Learning Rate and Layer Count")
plt.tight_layout()
plt.show()

# ==========================================================
# 5️⃣ Aggregated summary plots
# ==========================================================
# Mean accuracy per Optimizer/activation combination
summary = (
    df.groupby(["Learning Rate", "Batch Size"])["Validation Loss"]
    .mean()
    .reset_index()
)
plt.figure(figsize=(6, 4))
sns.barplot(x="Learning Rate", y="Validation Loss", hue="Batch Size", data=summary, palette="Set2")
plt.title("Mean Validation Loss per Learning Rate + Batch Size")
plt.tight_layout()
plt.margins(0, 0.5)
plt.show()
