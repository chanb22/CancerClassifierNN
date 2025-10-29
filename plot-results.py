import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


# Set seaborn params
sns.set(style="whitegrid", context="talk", font="serif")

# Confusion matrices
cm_knn = np.array(
    [
        [73, 10, 7, 0, 2],
        [13, 50, 10, 8, 3],
        [11, 6, 86, 0, 2],
        [1, 12, 10, 35, 3],
        [18, 5, 9, 16, 10],
    ]
)

cm_nn = np.array(
    [
        [77, 10, 2, 0, 3],
        [9, 63, 6, 4, 2],
        [4, 3, 95, 0, 3],
        [0, 10, 8, 40, 3],
        [15, 5, 5, 9, 24],
    ]
)

# Class labels
labels = ["Breast", "Colon", "Lung", "Prostate", "Skin"]

# Normalize confusion matrices to compare proportions
cm_knn_norm = cm_knn / cm_knn.sum(axis=1, keepdims=True)
cm_nn_norm = cm_nn / cm_nn.sum(axis=1, keepdims=True)

fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.75))

sns.heatmap(
    cm_knn_norm,
    annot=True,
    fmt=".2f",
    cmap="Reds",
    xticklabels=labels,
    yticklabels=labels,
    ax=axes[0],
)
axes[0].set_title("Baseline (K-nearest neighbors)")

sns.heatmap(
    cm_nn_norm,
    annot=True,
    fmt=".2f",
    cmap="Blues",
    xticklabels=labels,
    yticklabels=labels,
    ax=axes[1],
)
axes[1].set_title("Neural Network")

for a in axes:
    a.tick_params(axis="y", rotation=0)

plt.suptitle("Normalized Confusion Matrices")
plt.tight_layout()
plt.savefig("cm.png", dpi=300)
plt.clf()

# Create DataFrames for each classification report
knn_data = {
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

knn_avg = {"precision": 0.62, "recall": 0.64, "f1": 0.61}
nn_avg = {"precision": 0.74, "recall": 0.75, "f1": 0.74}

df_knn = pd.DataFrame(knn_data).assign(model="Baseline")
df_nn = pd.DataFrame(nn_data).assign(model="Neural Network")

df = pd.concat([df_knn, df_nn], ignore_index=True)

# Plot per-class performance comparison
metrics = ["precision", "recall", "f1"]
for metric in metrics:
    plt.figure(figsize=(6, 4))
    sns.barplot(data=df, x="class", y=metric, hue="model", palette="Set1")
    plt.ylabel(metric.capitalize())
    plt.xlabel("Class")
    plt.ylim(0, 1)
    plt.title(f"Per-Class {metric.capitalize()} Comparison")
    plt.legend(fontsize=11)
    plt.tight_layout()
    plt.savefig(f"{metric}-per-class.png", dpi=300)
    plt.clf()

# Compare weighted averages (overall performance)
avg_df = pd.DataFrame(
    {
        "metric": ["precision", "recall", "f1"],
        "Baseline": [
            knn_avg["precision"],
            knn_avg["recall"],
            knn_avg["f1"],
        ],
        "Neural Network": [nn_avg["precision"], nn_avg["recall"], nn_avg["f1"]],
    }
)

avg_df = avg_df.melt(id_vars="metric", var_name="model", value_name="score")

plt.figure(figsize=(6, 4))
sns.barplot(data=avg_df, x="metric", y="score", hue="model", palette="Set1")
plt.ylim(0, 1)
plt.ylabel("Score Value")
plt.xlabel("Metric")
plt.title("Weighted Average Comparison")
plt.legend(fontsize=11)
plt.tight_layout()
plt.savefig(f"weighted-avg-of-metrics.png", dpi=300)
plt.clf()

# Load CSV results
df = pd.read_csv("results-tuning.csv")

# Boxplots per categorical hyperparameter
for cat_param in [
    "Optimizer",
    "Activation Function",
    "Batch Size",
    "Num Layers",
    "Dropout",
    "Learning Rate",
]:
    plt.figure(figsize=(6, 4))
    sns.boxplot(
        x=cat_param,
        y="Validation Loss",
        data=df,
        linewidth=3.0,
        palette="Set2",
        hue=cat_param,
        legend=False,
    )
    plt.title(f"Validation Loss vs {cat_param}")
    plt.tight_layout()
    plt.savefig(f"val-vs-{cat_param.lower()}.png", dpi=300)
    plt.clf()

# Boxplots per categorical hyperparameter times
for cat_param in [
    "Optimizer",
    "Activation Function",
    "Batch Size",
    "Num Layers",
    "Dropout",
    "Learning Rate",
]:
    plt.figure(figsize=(6, 4))
    sns.boxplot(
        x=cat_param,
        y="Train Time",
        data=df,
        linewidth=3.0,
        palette="Accent",
        hue=cat_param,
        legend=False,
    )
    plt.title(f"Train Time vs {cat_param}")
    plt.ylabel("Train Time (seconds)")
    plt.tight_layout()
    plt.savefig(f"train-time-vs-{cat_param.lower()}.png", dpi=300)
    plt.clf()
