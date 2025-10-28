import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


# Set seaborn params
sns.set(style="whitegrid", context="talk", font="serif")

# Confusion matrices
cm_baseline = np.array(
    [
        [53, 0, 37, 2, 0],
        [26, 0, 43, 15, 0],
        [29, 0, 61, 15, 0],
        [11, 0, 17, 33, 0],
        [23, 0, 18, 17, 0],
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
    ax=axes[0],
)
axes[0].set_title("Baseline (k-means)")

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
baseline_data = {
    "class": ["Breast", "Colon", "Lung", "Prostate", "Skin"],
    "precision": [0.37, 0.00, 0.35, 0.40, 0.00],
    "recall": [0.58, 0.00, 0.58, 0.54, 0.00],
    "f1": [0.45, 0.00, 0.43, 0.46, 0.00],
}

nn_data = {
    "class": ["Breast", "Colon", "Lung", "Prostate", "Skin"],
    "precision": [0.73, 0.69, 0.82, 0.75, 0.69],
    "recall": [0.84, 0.75, 0.90, 0.66, 0.41],
    "f1": [0.78, 0.72, 0.86, 0.70, 0.52],
}

baseline_avg = {"precision": 0.24, "recall": 0.37, "f1": 0.29}
nn_avg = {"precision": 0.74, "recall": 0.75, "f1": 0.74}

df_baseline = pd.DataFrame(baseline_data).assign(model="Baseline")
df_nn = pd.DataFrame(nn_data).assign(model="Neural Network")

df = pd.concat([df_baseline, df_nn], ignore_index=True)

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
            baseline_avg["precision"],
            baseline_avg["recall"],
            baseline_avg["f1"],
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
    plt.savefig(f"val-vs-{cat_param.replace(" ", "-").lower()}.png", dpi=300)
    plt.clf()
