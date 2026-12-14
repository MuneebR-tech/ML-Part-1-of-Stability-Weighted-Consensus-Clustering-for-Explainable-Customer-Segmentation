# ML-Part-1-of-Stability-Weighted-Consensus-Clustering-for-Explainable-Customer-SegmentationStability-Weighted Consensus Clustering for
# Assignment 1: Problem, Dataset and Preprocessing
**Title:** Stability-Weighted Consensus Clustering for Explainable Customer Segmentation  
**Authors:** Muneeb Ur Rehman (F2024376357), Meesum Asgher (F2024376364), Hassaan Ikram (F2024376395)  
**Institution:** Department of Artificial Intelligence, University of Management and Technology (UMT), Lahore, Pakistan

## I. Introduction & II. Related Work
This notebook runs from top to bottom without errors and reproduces every table, figure, preprocessing step, and baseline score in Sections I–VI of our Assignment 1 IEEE report using the **Brazilian E-Commerce Public Dataset by Olist** (CC BY-NC-SA 4.0, [Kaggle](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce)).

import json
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, davies_bouldin_score

os.makedirs("figures", exist_ok=True)

FEATURES = [
    "recency_days",
    "frequency",
    "monetary",
    "avg_basket_size",
    "avg_installments",
    "freight_ratio",
    "avg_review_score",
]
LOG_FEATURES = [
    "frequency",
    "monetary",
    "avg_basket_size",
    "avg_installments",
    "freight_ratio",
]

## III. Dataset Documentation
Load the customer-level aggregated Olist dataset (`olist_customer_level_merged.csv`, $N = 93,357$ unique customers aggregated from $96,477$ valid delivered orders out of $99,441$ raw orders; reference snapshot `2018-08-29 15:00:37`).

df_raw = pd.read_csv("olist_customer_level_merged.csv")
print("Dataset shape:", df_raw.shape)
print("Modeling features (p=7):", FEATURES)
df_raw[FEATURES].head()

## IV. Exploratory Data Analysis (EDA)
Six diagnostic checks before changing any values:
1. Summary statistics (mean, median, min, max, std, skew)
2. Missing-value report
3. Feature distributions (Fig. 1)
4. Outlier check with box plots & $1.5 \times \text{IQR}$ rule (Fig. 2)
5. Pearson correlation heatmap (Fig. 3)
6. Behavioral concentration (one-time buyer rate)

summary = df_raw[FEATURES].describe().T[["count", "mean", "std", "min", "25%", "50%", "75%", "max"]]
summary["skew"] = df_raw[FEATURES].skew()
summary["nulls"] = df_raw[FEATURES].isna().sum()
summary["null_pct"] = (summary["nulls"] / len(df_raw) * 100).round(2)

iqr_counts, iqr_pcts = [], []
for col in FEATURES:
    s = df_raw[col].dropna()
    q1, q3 = s.quantile(0.25), s.quantile(0.75)
    iqr = q3 - q1
    n_out = int(((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)).sum())
    iqr_counts.append(n_out)
    iqr_pcts.append(round(n_out / len(s) * 100, 2))

summary["iqr_outliers"] = iqr_counts
summary["iqr_outlier_pct"] = iqr_pcts
summary.to_csv("olist_eda_summary_stats.csv")
print(summary.round(3))

one_time_pct = (df_raw["frequency"] == 1).mean() * 100
print(f"\nOne-time buyer rate: {one_time_pct:.1f}%")

fig, axes = plt.subplots(2, 4, figsize=(15, 7))
axes = axes.flatten()
for i, col in enumerate(FEATURES):
    s = df_raw[col].dropna()
    hi = s.quantile(0.99)
    axes[i].hist(s[s <= hi], bins=35, color="#1F3A5F", edgecolor="white", linewidth=0.4)
    axes[i].set_title(f"{col}\nskew {s.skew():.2f}", fontsize=10)
    axes[i].spines["top"].set_visible(False)
    axes[i].spines["right"].set_visible(False)
axes[-1].axis("off")
fig.suptitle("Distributions of customer features (raw; shown up to 99th percentile)", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig("figures/olist_eda_histograms.png", dpi=200)
plt.close()

fig, axes = plt.subplots(2, 4, figsize=(15, 7))
axes = axes.flatten()
for i, col in enumerate(FEATURES):
    s = df_raw[col].dropna()
    axes[i].boxplot(
        s,
        patch_artist=True,
        boxprops=dict(facecolor="#E8EEF4", color="#1F3A5F"),
        medianprops=dict(color="#1F3A5F", linewidth=1.8),
        flierprops=dict(marker="o", markersize=2, alpha=0.4, markerfacecolor="#4A5568", markeredgecolor="none"),
    )
    axes[i].set_title(col, fontsize=10)
    axes[i].set_xticks([])
    axes[i].spines["top"].set_visible(False)
    axes[i].spines["right"].set_visible(False)
axes[-1].axis("off")
fig.suptitle("Box plots of customer features (raw; dots are IQR outliers)", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig("figures/olist_eda_boxplots.png", dpi=200)
plt.close()

corr = df_raw[FEATURES].corr()
plt.figure(figsize=(8, 6.5))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1, square=True)
plt.title("Pearson correlation (raw features)", fontsize=12, fontweight="bold")
plt.tight_layout()
plt.savefig("figures/olist_eda_correlation_heatmap.png", dpi=200)
plt.close()

## V. Preprocessing Methodology
Leakage-free sequential pipeline (Fig. 4 & Fig. 5):
1. 80/20 Train/Test split (`random_state=42`) BEFORE fitting any imputer, capper, or scaler
2. Median imputation for `avg_review_score` (fitted on training set only)
3. `log1p` transformation on 5 right-skewed features
4. Winsorized 1st–99th percentile capping (bounds learned on training set only)
5. `StandardScaler` ($z$-score scaling fitted on training set only)
6. Save `train_processed.csv`, `test_processed.csv`, and `olist_preprocessing_params.json`

fig, ax = plt.subplots(figsize=(11, 3.6), dpi=220)
ax.set_xlim(0, 11)
ax.set_ylim(0, 3.6)
ax.axis("off")
navy, teal, light_blue, light_teal, dark = "#1F3A5F", "#2A7F8E", "#EDF2F7", "#E6F4F1", "#1A202C"

def box(x, y, w, h, title, subtitle, ec=navy, fc=light_blue):
    rect = patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.12",
                                  linewidth=1.4, edgecolor=ec, facecolor=fc)
    ax.add_patch(rect)
    ax.text(x + w / 2, y + h * 0.64, title, ha="center", va="center", fontsize=8.8, fontweight="bold", color=dark)
    ax.text(x + w / 2, y + h * 0.28, subtitle, ha="center", va="center", fontsize=7.4, color="#2D3748")

def arrow(x1, y1, x2, y2):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="-|>,head_width=0.22,head_length=0.32", color=navy, lw=1.3))

box(0.25, 2.2, 2.9, 1.05, "1. Raw Olist Relational Tables", "99,441 orders across 9 CSVs\n(2016–2018 snapshot)")
box(3.95, 2.2, 3.0, 1.05, "2. Clean & Aggregate by Buyer", "96,477 valid delivered orders\nN = 93,357 customers, p = 7")
box(7.75, 2.2, 3.0, 1.05, "3. Leakage-Free 80/20 Split", "Train: 74,685 | Test: 18,672\n(fixed random_state = 42)", ec=teal, fc=light_teal)
arrow(3.22, 2.72, 3.88, 2.72)
arrow(7.02, 2.72, 7.68, 2.72)
ax.plot([9.25, 9.25, 1.7, 1.7], [2.13, 1.72, 1.72, 1.38], color=navy, lw=1.3)
arrow(1.7, 1.48, 1.7, 1.32)
ax.text(5.5, 1.85, "Fit parameters on Training Set ONLY  →  Apply frozen parameters to Train & Test",
        ha="center", va="center", fontsize=7.8, fontweight="bold", color=teal)
box(0.25, 0.2, 2.9, 1.05, "4. Median Impute & log(1+x)", "Review nulls -> median 5.0\nlog1p on 5 skewed features", ec=teal, fc=light_teal)
box(3.95, 0.2, 3.0, 1.05, "5. Winsorized Capping & Scale", "1st–99th pct bounds (train)\nStandardScaler (mean 0, std 1)", ec=teal, fc=light_teal)
box(7.75, 0.2, 3.0, 1.05, "6. Export Processed Datasets", "train_processed.csv (74,685x7)\ntest_processed.csv (18,672x7)", ec=navy, fc=light_blue)
arrow(3.22, 0.72, 3.88, 0.72)
arrow(7.02, 0.72, 7.68, 0.72)
plt.tight_layout(pad=0.2)
plt.savefig("figures/olist_pipeline_diagram.png", dpi=220, bbox_inches="tight", facecolor="white")
plt.close()

train_raw, test_raw = train_test_split(df_raw[FEATURES], test_size=0.20, random_state=42)
train_df, test_df = train_raw.copy(), test_raw.copy()

review_median = float(train_df["avg_review_score"].median())
train_df["avg_review_score"] = train_df["avg_review_score"].fillna(review_median)
test_df["avg_review_score"] = test_df["avg_review_score"].fillna(review_median)

for col in LOG_FEATURES:
    train_df[col] = np.log1p(train_df[col])
    test_df[col] = np.log1p(test_df[col])

cap_bounds = {}
for col in FEATURES:
    lo = float(train_df[col].quantile(0.01))
    hi = float(train_df[col].quantile(0.99))
    tr_cap = int(((train_df[col] < lo) | (train_df[col] > hi)).sum())
    te_cap = int(((test_df[col] < lo) | (test_df[col] > hi)).sum())
    train_df[col] = train_df[col].clip(lower=lo, upper=hi)
    test_df[col] = test_df[col].clip(lower=lo, upper=hi)
    cap_bounds[col] = {"low": round(lo, 4), "high": round(hi, 4), "train_capped": tr_cap, "test_capped": te_cap}

scaler = StandardScaler()
X_train = pd.DataFrame(scaler.fit_transform(train_df), columns=FEATURES)
X_test = pd.DataFrame(scaler.transform(test_df), columns=FEATURES)

X_train.to_csv("train_processed.csv", index=False)
X_test.to_csv("test_processed.csv", index=False)

params = {
    "split_ratio": "80/20",
    "random_state": 42,
    "train_rows": len(X_train),
    "test_rows": len(X_test),
    "features": FEATURES,
    "log1p_features": LOG_FEATURES,
    "imputed_median_avg_review_score": review_median,
    "cap_bounds_train_only": cap_bounds,
    "scaler_mean": {c: float(m) for c, m in zip(FEATURES, scaler.mean_)},
    "scaler_scale": {c: float(s) for c, s in zip(FEATURES, scaler.scale_)},
}
with open("olist_preprocessing_params.json", "w") as f:
    json.dump(params, f, indent=2)

before_after = pd.DataFrame({
    "raw_skew": df_raw[FEATURES].skew().round(2),
    "train_post_skew": X_train.skew().round(2),
    "test_post_skew": X_test.skew().round(2),
    "train_capped": [cap_bounds[c]["train_capped"] for c in FEATURES],
})
print(before_after)
print("Train:", X_train.shape, "Nulls:", int(X_train.isna().sum().sum()))
print("Test: ", X_test.shape, "Nulls:", int(X_test.isna().sum().sum()))

fig, axes = plt.subplots(2, 4, figsize=(15, 7))
axes = axes.flatten()
for i, col in enumerate(FEATURES):
    s = X_train[col]
    axes[i].hist(s, bins=35, color="#1F3A5F", edgecolor="white", linewidth=0.4)
    axes[i].set_title(f"{col}\nskew {s.skew():.2f}", fontsize=10)
    axes[i].spines["top"].set_visible(False)
    axes[i].spines["right"].set_visible(False)
axes[-1].axis("off")
fig.suptitle("Features after log transform, capping and scaling (Training Set)", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig("figures/olist_after_preprocessing_histograms.png", dpi=200)
plt.close()

## VI. Conclusion and Next Steps (Baseline Model)
Standalone K-Means ($k = 7$) fitted on a fixed 5,000-customer training subsample and evaluated on a held-out 5,000-customer test subsample establishes the Assignment 1 benchmark for Assignment 2.

X_train_sub = X_train.sample(n=5000, random_state=42).values
X_test_sub = X_test.sample(n=5000, random_state=42).values
km = KMeans(n_clusters=7, n_init=10, random_state=42).fit(X_train_sub)
tr_labels = km.labels_
te_labels = km.predict(X_test_sub)
print(f"Train Baseline K-Means (k=7, N=5000) -> Silhouette: {silhouette_score(X_train_sub, tr_labels):.4f} | DBI: {davies_bouldin_score(X_train_sub, tr_labels):.4f}")
print(f"Test  Baseline K-Means (k=7, N=5000) -> Silhouette: {silhouette_score(X_test_sub, te_labels):.4f} | DBI: {davies_bouldin_score(X_test_sub, te_labels):.4f}")
