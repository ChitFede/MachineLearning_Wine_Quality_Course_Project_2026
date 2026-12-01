"""Step 1 - Replicate the Kaggle notebook, then fix the duplicate leak.

The Kaggle notebook (241-16-037) trained five classifiers on all six quality
scores but never removed the 240 duplicate rows. Copies of the same wine can
land in both training and test sets, so the model is partly marked on wines
it has already seen.

This step:
  1. counts how many test wines are exact copies of training wines
  2. trains the same five models with duplicates kept and with them dropped
  3. repeats over 10 different random splits so the comparison is fair
  4. shows per-class recall: the rare scores (3, 4, 8) are almost never predicted
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from common import SEED, TARGET, TEST_SIZE, finish_step, load_data, save_chart, step_dirs

STEP = "step1_replicate_and_fix_leakage"
N_SPLITS = 10  # number of different random splits to average over
_, _, chart_dir = step_dirs(STEP)


def make_models():
    """Same five models and settings as the Kaggle notebook."""
    return {
        "KNN": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)),
        "Decision Tree": DecisionTreeClassifier(random_state=SEED),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=SEED),
        "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
        "SVM": make_pipeline(StandardScaler(), SVC(kernel="rbf")),
    }


def split(df, seed):
    X = df.drop(columns=TARGET)
    y = df[TARGET]
    return train_test_split(X, y, test_size=TEST_SIZE, random_state=seed, stratify=y)


def copies_in_train(X_train, X_test):
    """How many test rows are identical to at least one training row."""
    seen = set(map(tuple, X_train.values))
    return sum(tuple(row) in seen for row in X_test.values)


print("=" * 60)
print("STEP 1 - REPLICATE AND FIX THE DUPLICATE LEAK")
print("=" * 60)

versions = {
    "with duplicates": load_data(drop_duplicates=False),
    "duplicates removed": load_data(drop_duplicates=True),
}

# --- 1. Leakage check on the notebook's own split (seed 42) -----------------
leak_rows = []
for label, df in versions.items():
    X_train, X_test, _, _ = split(df, SEED)
    n = copies_in_train(X_train, X_test)
    leak_rows.append({
        "version": label,
        "rows": len(df),
        "test_rows": len(X_test),
        "test_rows_copied_in_train": n,
        "share_of_test": round(n / len(X_test), 4),
    })
    print(f"{label}: {n} of {len(X_test)} test wines are exact copies of training wines")
leakage = pd.DataFrame(leak_rows)

# --- 2 and 3. Accuracy over several splits ----------------------------------
records = []
for label, df in versions.items():
    for seed in range(N_SPLITS):
        X_train, X_test, y_train, y_test = split(df, seed)
        for name, model in make_models().items():
            model.fit(X_train, y_train)
            acc = accuracy_score(y_test, model.predict(X_test))
            records.append({"version": label, "split_seed": seed, "model": name, "accuracy": acc})
all_runs = pd.DataFrame(records)

comparison = (
    all_runs.pivot_table(index="model", columns="version", values="accuracy", aggfunc="mean")
    .reindex(columns=["with duplicates", "duplicates removed"])
)
comparison["inflation (points)"] = (comparison["with duplicates"] - comparison["duplicates removed"]) * 100
comparison = comparison.sort_values("with duplicates", ascending=False)
spread = all_runs.groupby(["model", "version"])["accuracy"].std().unstack()
comparison["std with duplicates"] = spread["with duplicates"]
comparison["std duplicates removed"] = spread["duplicates removed"]
comparison = comparison.round(4).reset_index()

print(f"\nMean test accuracy over {N_SPLITS} random splits (6 quality classes):")
print(comparison.to_string(index=False))

# --- 4. Per-class recall, Random Forest, duplicates removed -----------------
X_train, X_test, y_train, y_test = split(versions["duplicates removed"], SEED)
rf = RandomForestClassifier(n_estimators=100, random_state=SEED).fit(X_train, y_train)
report = classification_report(y_test, rf.predict(X_test), output_dict=True, zero_division=0)
per_class = pd.DataFrame([
    {
        "quality": int(k),
        "test_wines": int(v["support"]),
        "precision": round(v["precision"], 3),
        "recall": round(v["recall"], 3),
        "f1": round(v["f1-score"], 3),
    }
    for k, v in report.items() if k.isdigit()
])
print("\nRandom Forest per-class results (duplicates removed, seed 42):")
print(per_class.to_string(index=False))

# --- Charts -----------------------------------------------------------------
charts = []

fig, ax = plt.subplots(figsize=(9, 5))
x = np.arange(len(comparison))
w = 0.38
b1 = ax.bar(x - w / 2, comparison["with duplicates"] * 100, w, label="With duplicates (as in notebook)", color="#c9a227")
b2 = ax.bar(x + w / 2, comparison["duplicates removed"] * 100, w, label="Duplicates removed", color="#7a1f2b")
ax.bar_label(b1, fmt="%.1f", fontsize=8)
ax.bar_label(b2, fmt="%.1f", fontsize=8)
ax.set_xticks(x, comparison["model"], rotation=15)
ax.set(ylabel="Mean test accuracy (%)", ylim=(0, 100),
       title=f"Accuracy with and without duplicate rows (mean of {N_SPLITS} splits)")
ax.legend()
charts.append(save_chart(fig, chart_dir / "01_accuracy_with_vs_without_duplicates.png"))

fig, ax = plt.subplots(figsize=(7, 4))
bars = ax.bar(per_class["quality"].astype(str), per_class["recall"] * 100, color="#7a1f2b")
ax.bar_label(bars, labels=[f"{r:.0%}\n(n={n})" for r, n in zip(per_class["recall"], per_class["test_wines"])], fontsize=8)
ax.set(title="Random Forest recall per quality score (duplicates removed)",
       xlabel="Quality score", ylabel="Recall (%)", ylim=(0, 110))
charts.append(save_chart(fig, chart_dir / "02_recall_per_quality_score.png"))

finish_step(
    STEP,
    {
        "leakage_check_seed42": leakage,
        "accuracy_comparison": comparison,
        "all_runs": all_runs.round(4),
        "rf_per_class_no_duplicates": per_class,
    },
    charts,
)
