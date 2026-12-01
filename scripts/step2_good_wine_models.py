"""Step 2 - Reframe the problem: is this wine good (quality >= 7) or not?

Uses the duplicate-free data from step 1.

This step:
  1. builds the 0/1 "good" label (about 13.5% of wines are good)
  2. compares a "predict everyone is not good" baseline with logistic
     regression, a decision tree and a random forest
  3. reports AUC (the main metric) plus precision, recall and F1 for the
     good class, because plain accuracy is misleading when good wines are rare
  4. checks stability with 5-fold cross-validation
"""
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from common import GOOD_CUTOFF, SEED, TARGET, TEST_SIZE, add_good_label, finish_step, load_data, save_chart, step_dirs

STEP = "step2_good_wine_models"
_, _, chart_dir = step_dirs(STEP)

print("=" * 60)
print(f"STEP 2 - GOOD (quality >= {GOOD_CUTOFF}) VS NOT GOOD")
print("=" * 60)

df = add_good_label(load_data(drop_duplicates=True))
X = df.drop(columns=[TARGET, "good"])  # drop quality so the answer isn't in the inputs
y = df["good"]
print(f"Wines: {len(df)}   Good: {y.sum()} ({y.mean():.1%})")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=TEST_SIZE, random_state=SEED, stratify=y
)

models = {
    "Baseline (always 'not good')": DummyClassifier(strategy="most_frequent"),
    "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
    "Decision Tree": DecisionTreeClassifier(max_depth=5, random_state=SEED),
    "Random Forest": RandomForestClassifier(n_estimators=300, random_state=SEED),
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
rows = []
probabilities = {}
fitted = {}
for name, model in models.items():
    model.fit(X_train, y_train)
    fitted[name] = model
    prob = model.predict_proba(X_test)[:, 1]
    pred = (prob >= 0.5).astype(int)
    probabilities[name] = prob
    cv_auc = cross_val_score(model, X, y, cv=cv, scoring="roc_auc")
    rows.append({
        "model": name,
        "test_auc": roc_auc_score(y_test, prob),
        "cv_auc_mean": cv_auc.mean(),
        "cv_auc_std": cv_auc.std(),
        "accuracy": accuracy_score(y_test, pred),
        "precision_good": precision_score(y_test, pred, zero_division=0),
        "recall_good": recall_score(y_test, pred, zero_division=0),
        "f1_good": f1_score(y_test, pred, zero_division=0),
    })
results = pd.DataFrame(rows).round(4)

print("\nTest-set results (threshold 0.5) and 5-fold cross-validated AUC:")
print(results.to_string(index=False))
print("\nNote: the baseline gets high accuracy by never finding a good wine -")
print("that is why AUC, precision and recall matter more here.")

# --- Charts -----------------------------------------------------------------
charts = []
colors = {
    "Logistic Regression": "#7a1f2b",
    "Decision Tree": "#4a6fa5",
    "Random Forest": "#c9a227",
}

fig, ax = plt.subplots(figsize=(6.5, 6))
for name, color in colors.items():
    fpr, tpr, _ = roc_curve(y_test, probabilities[name])
    auc = results.loc[results["model"] == name, "test_auc"].iloc[0]
    ax.plot(fpr, tpr, color=color, label=f"{name} (AUC {auc:.3f})")
ax.plot([0, 1], [0, 1], "k--", linewidth=0.8, label="Random guessing (AUC 0.5)")
ax.set(xlabel="False positive rate", ylabel="True positive rate (recall)",
       title="ROC curves: spotting good wines")
ax.legend(loc="lower right")
charts.append(save_chart(fig, chart_dir / "01_roc_curves.png"))

fig, ax = plt.subplots(figsize=(8, 4.5))
plot = results[results["model"].isin(colors)]
ax.bar(plot["model"], plot["cv_auc_mean"], yerr=plot["cv_auc_std"], capsize=6,
       color=[colors[m] for m in plot["model"]])
for i, v in enumerate(plot["cv_auc_mean"]):
    ax.text(i, v + 0.03, f"{v:.3f}", ha="center")
ax.set(ylim=(0.5, 1.0), ylabel="AUC", title="5-fold cross-validated AUC (error bar = 1 std)")
charts.append(save_chart(fig, chart_dir / "02_cv_auc.png"))

fig, axes = plt.subplots(1, 3, figsize=(14, 4))
for ax, name in zip(axes, colors):
    ConfusionMatrixDisplay.from_estimator(
        fitted[name], X_test, y_test, display_labels=["not good", "good"],
        cmap="Reds", colorbar=False, ax=ax,
    )
    ax.set_title(name)
fig.suptitle("Confusion matrices on the test set (threshold 0.5)")
fig.tight_layout()
charts.append(save_chart(fig, chart_dir / "03_confusion_matrices.png"))

finish_step(STEP, {"model_results": results}, charts)
