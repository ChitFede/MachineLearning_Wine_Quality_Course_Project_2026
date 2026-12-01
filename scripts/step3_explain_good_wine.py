"""Step 3 - Which properties make a wine good?

Uses the same duplicate-free data, label and train/test split as step 2.

This step:
  1. logistic regression coefficients on standardised features:
     the change in log-odds of "good" for a one-standard-deviation increase,
     so features measured in different units can be compared directly
  2. permutation importance for logistic regression and random forest:
     how much the test AUC drops when one feature is shuffled
  3. side-by-side box plots of the top properties for good vs not-good wines
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import SEED, TARGET, TEST_SIZE, add_good_label, finish_step, load_data, save_chart, step_dirs

STEP = "step3_explain_good_wine"
_, _, chart_dir = step_dirs(STEP)

print("=" * 60)
print("STEP 3 - WHAT MAKES A WINE GOOD?")
print("=" * 60)

df = add_good_label(load_data(drop_duplicates=True))
X = df.drop(columns=[TARGET, "good"])
y = df["good"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=TEST_SIZE, random_state=SEED, stratify=y
)

logreg = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(X_train, y_train)
forest = RandomForestClassifier(n_estimators=300, random_state=SEED).fit(X_train, y_train)

# --- 1. Logistic regression coefficients ------------------------------------
coefs = logreg.named_steps["logisticregression"].coef_[0]
coef_table = pd.DataFrame({
    "feature": X.columns,
    "coefficient_per_1_std": coefs,
    "odds_multiplier_per_1_std": np.exp(coefs),
    "direction": np.where(coefs > 0, "raises chance of good", "lowers chance of good"),
}).sort_values("coefficient_per_1_std", key=np.abs, ascending=False).round(3)
print("\nLogistic regression (standardised) - biggest effects first:")
print(coef_table.to_string(index=False))

# --- 2. Permutation importance ----------------------------------------------
importance_rows = []
for name, model in {"Logistic Regression": logreg, "Random Forest": forest}.items():
    result = permutation_importance(
        model, X_test, y_test, scoring="roc_auc", n_repeats=30, random_state=SEED
    )
    for feat, mean, std in zip(X.columns, result.importances_mean, result.importances_std):
        importance_rows.append({"model": name, "feature": feat, "auc_drop_mean": mean, "auc_drop_std": std})
importance = pd.DataFrame(importance_rows).round(4)
importance_wide = (
    importance.pivot(index="feature", columns="model", values="auc_drop_mean")
    .sort_values("Logistic Regression", ascending=False).reset_index()
)
print("\nPermutation importance (drop in test AUC when the feature is shuffled):")
print(importance_wide.to_string(index=False))

# --- 3. Good vs not-good averages -------------------------------------------
group_means = (
    df.groupby("good")[list(X.columns)].mean().T
    .rename(columns={0: "not_good_mean", 1: "good_mean"})
)
group_means["difference"] = group_means["good_mean"] - group_means["not_good_mean"]
group_means = group_means.round(4).rename_axis("feature").reset_index()

# --- Charts -----------------------------------------------------------------
charts = []

fig, ax = plt.subplots(figsize=(8, 5))
plot = coef_table.sort_values("coefficient_per_1_std")
ax.barh(plot["feature"], plot["coefficient_per_1_std"],
        color=["#7a1f2b" if c > 0 else "#4a6fa5" for c in plot["coefficient_per_1_std"]])
ax.axvline(0, color="black", linewidth=0.8)
ax.set(xlabel="Change in log-odds of 'good' per 1 standard deviation",
       title="Logistic regression: what pushes a wine towards 'good'")
charts.append(save_chart(fig, chart_dir / "01_logreg_coefficients.png"))

fig, ax = plt.subplots(figsize=(9, 5.5))
order = importance_wide["feature"][::-1]
y_pos = np.arange(len(order))
for offset, (name, color) in zip([-0.2, 0.2], [("Logistic Regression", "#7a1f2b"), ("Random Forest", "#c9a227")]):
    sub = importance[importance["model"] == name].set_index("feature").loc[order]
    ax.barh(y_pos + offset, sub["auc_drop_mean"], height=0.4, xerr=sub["auc_drop_std"],
            color=color, label=name)
ax.set_yticks(y_pos, order)
ax.set(xlabel="Drop in test AUC when shuffled", title="Permutation importance")
ax.legend()
charts.append(save_chart(fig, chart_dir / "02_permutation_importance.png"))

top3 = coef_table["feature"].head(3).tolist()
fig, axes = plt.subplots(1, 3, figsize=(13, 4.5))
for ax, feat in zip(axes, top3):
    data = [df.loc[df["good"] == 0, feat], df.loc[df["good"] == 1, feat]]
    box = ax.boxplot(data, patch_artist=True)
    ax.set_xticks([1, 2], ["not good", "good"])
    for patch, color in zip(box["boxes"], ["#4a6fa5", "#7a1f2b"]):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    ax.set_title(feat)
fig.suptitle("Top three properties: good vs not-good wines")
fig.tight_layout()
charts.append(save_chart(fig, chart_dir / "03_top_features_boxplots.png"))

finish_step(
    STEP,
    {
        "logreg_coefficients": coef_table,
        "permutation_importance": importance,
        "importance_side_by_side": importance_wide.round(4),
        "good_vs_not_good_means": group_means,
    },
    charts,
)
