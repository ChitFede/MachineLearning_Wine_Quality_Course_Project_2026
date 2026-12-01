"""Step 0 - Explore the data.

What it does:
  - shape, column types, missing values, duplicate rows
  - how many wines sit in each quality score (class imbalance)
  - how many wines count as "good" (quality >= 7)
  - which properties move with quality (correlation)
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import GOOD_CUTOFF, TARGET, add_good_label, finish_step, load_data, save_chart, step_dirs

STEP = "step0_explore_data"
_, _, chart_dir = step_dirs(STEP)

df = load_data()
features = [c for c in df.columns if c != TARGET]

print("=" * 60)
print("STEP 0 - EXPLORE THE DATA")
print("=" * 60)
print(f"Rows: {len(df)}   Columns: {df.shape[1]}")
print(f"Missing values in total: {int(df.isna().sum().sum())}")
n_dup = int(df.duplicated().sum())
print(f"Duplicate rows: {n_dup} ({n_dup / len(df):.1%} of the data)")

# --- Overview table ---------------------------------------------------------
overview = pd.DataFrame({
    "column": df.columns,
    "dtype": df.dtypes.astype(str).values,
    "missing": df.isna().sum().values,
    "unique_values": df.nunique().values,
})

summary = df.describe().T.reset_index().rename(columns={"index": "column"}).round(4)

# --- Quality classes --------------------------------------------------------
class_counts = df[TARGET].value_counts().sort_index().rename_axis("quality").reset_index(name="wines")
class_counts["share"] = (class_counts["wines"] / len(df)).round(4)
print("\nWines per quality score:")
print(class_counts.to_string(index=False))

good = add_good_label(df)["good"]
good_table = pd.DataFrame({
    "label": [f"good (quality >= {GOOD_CUTOFF})", "not good"],
    "wines": [int(good.sum()), int((1 - good).sum())],
})
good_table["share"] = (good_table["wines"] / len(df)).round(4)
print(f"\nGood wines: {good.sum()} ({good.mean():.1%})")

dup_table = pd.DataFrame({
    "measure": ["rows", "duplicate rows", "rows after dropping duplicates"],
    "value": [len(df), n_dup, len(df) - n_dup],
})

# --- Correlation ------------------------------------------------------------
corr = df.corr()
corr_with_quality = (
    corr[TARGET].drop(TARGET).sort_values(key=np.abs, ascending=False)
    .rename_axis("feature").reset_index(name="correlation_with_quality").round(3)
)
print("\nCorrelation with quality (strongest first):")
print(corr_with_quality.to_string(index=False))

# --- Charts -----------------------------------------------------------------
charts = []

fig, ax = plt.subplots(figsize=(7, 4))
bars = ax.bar(class_counts["quality"].astype(str), class_counts["wines"], color="#7a1f2b")
ax.bar_label(bars)
ax.set(title="Wines per quality score", xlabel="Quality score", ylabel="Number of wines")
charts.append(save_chart(fig, chart_dir / "01_quality_counts.png"))

fig, ax = plt.subplots(figsize=(8, 5))
colors = ["#7a1f2b" if v > 0 else "#4a6fa5" for v in corr_with_quality["correlation_with_quality"]]
ax.barh(corr_with_quality["feature"], corr_with_quality["correlation_with_quality"], color=colors)
ax.invert_yaxis()
ax.axvline(0, color="black", linewidth=0.8)
ax.set(title="Correlation of each property with quality", xlabel="Correlation")
charts.append(save_chart(fig, chart_dir / "02_correlation_with_quality.png"))

fig, ax = plt.subplots(figsize=(9, 8))
im = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
ax.set_xticks(range(len(corr)), corr.columns, rotation=90)
ax.set_yticks(range(len(corr)), corr.columns)
for i in range(len(corr)):
    for j in range(len(corr)):
        ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=7)
fig.colorbar(im, ax=ax)
ax.set_title("Correlation heatmap")
charts.append(save_chart(fig, chart_dir / "03_correlation_heatmap.png"))

fig, axes = plt.subplots(3, 4, figsize=(14, 9))
for ax, col in zip(axes.flat, features):
    ax.hist(df[col], bins=30, color="#7a1f2b")
    ax.set_title(col, fontsize=10)
axes.flat[-1].axis("off")
fig.suptitle("Distribution of each property")
fig.tight_layout()
charts.append(save_chart(fig, chart_dir / "04_feature_histograms.png"))

finish_step(
    STEP,
    {
        "overview": overview,
        "summary_statistics": summary,
        "quality_counts": class_counts,
        "good_vs_not_good": good_table,
        "duplicates": dup_table,
        "correlation_with_quality": corr_with_quality,
    },
    charts,
)
