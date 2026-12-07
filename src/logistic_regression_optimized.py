
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import VarianceThreshold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.metrics import make_scorer, recall_score
from sklearn.exceptions import ConvergenceWarning


# ============================================================
# 1. CONFIGURATION
# ============================================================

RANDOM_STATE = 42
N_SPLITS = 5

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data" / "processed"

BASELINE_DIR = PROJECT_ROOT / "results" / "logistic_regression"

RESULTS_DIR = (
    PROJECT_ROOT / "results" / "logistic_regression_optimized"
)

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid")

total_start = time.perf_counter()


# ============================================================
# 2. DUPLICATE FEATURE REMOVAL
# ============================================================

class DuplicateFeatureRemover(BaseEstimator, TransformerMixin):

    def fit(self, X, y=None):

        X = np.asarray(X)

        self.n_features_in_ = X.shape[1]
        keep_indices = []

        for i in range(X.shape[1]):

            is_duplicate = any(
                np.array_equal(X[:, i], X[:, j])
                for j in keep_indices
            )

            if not is_duplicate:
                keep_indices.append(i)

        self.keep_indices_ = np.asarray(
            keep_indices, dtype=int
        )

        return self

    def transform(self, X):

        X = np.asarray(X)

        return X[:, self.keep_indices_]

    def get_support(self):

        mask = np.zeros(
            self.n_features_in_, dtype=bool
        )

        mask[self.keep_indices_] = True

        return mask


# ============================================================
# 3. LOAD TRAINING DATA
# ============================================================

print("\n" + "=" * 70)
print("LOGISTIC REGRESSION HYPERPARAMETER OPTIMIZATION")
print("=" * 70)

X_train = pd.read_csv(DATA_DIR / "X_train.csv")

y_train = pd.read_csv(
    DATA_DIR / "y_train.csv"
)["injury_label"].astype(int)

feature_names = np.asarray(X_train.columns)

assert len(X_train) == len(y_train)
assert set(y_train.unique()) == {0, 1}
assert X_train.columns.is_unique

print("\nTraining dataset:")
print(f"Samples: {X_train.shape[0]}")
print(f"Original features: {X_train.shape[1]}")
print(f"Missing values: {X_train.isna().sum().sum()}")

print("\nClass distribution:")
print(y_train.value_counts().sort_index())

print("\nTesting data will not be accessed.")


# ============================================================
# 4. PREPROCESSING AND CLASSIFICATION PIPELINE
# ============================================================

pipeline = Pipeline([
    (
        "imputer",
        SimpleImputer(
            strategy="median",
            keep_empty_features=True
        )
    ),
    (
        "constant_removal",
        VarianceThreshold(threshold=0.0)
    ),
    (
        "duplicate_removal",
        DuplicateFeatureRemover()
    ),
    (
        "scaler",
        StandardScaler()
    ),
    (
        "classifier",
        LogisticRegression(
            solver="saga",
            max_iter=10000,
            random_state=RANDOM_STATE,
            tol=1e-4
        )
    )
])


# ============================================================
# 5. HYPERPARAMETER SEARCH SPACE
# ============================================================

C_VALUES = [
    0.001,
    0.01,
    0.05,
    0.1,
    0.5,
    1.0,
    5.0,
    10.0,
    50.0,
    100.0
]

CLASS_WEIGHTS = [
    None,
    "balanced",
    {0: 1.5, 1: 1.0},
    {0: 2.0, 1: 1.0},
    {0: 2.5, 1: 1.0},
    {0: 3.0, 1: 1.0},
    {0: 4.0, 1: 1.0}
]

# Separate dictionaries ensure that l1_ratio is
# only evaluated for Elastic Net regularization.

param_grid = [
    {
        "classifier__C": C_VALUES,
        "classifier__class_weight": CLASS_WEIGHTS,
        "classifier__l1_ratio": [0.0, 0.25, 0.50, 0.75, 1.0]
    }
]

n_configurations = (
    len(C_VALUES)
    * len(CLASS_WEIGHTS)
    * 5
)

print("\nHyperparameter search:")
print(f"Configurations: {n_configurations}")
print(f"Cross-validation folds: {N_SPLITS}")
print(f"Total CV fits: {n_configurations * N_SPLITS}")


# ============================================================
# 6. CROSS-VALIDATION AND EVALUATION METRICS
# ============================================================

cv = StratifiedKFold(
    n_splits=N_SPLITS,
    shuffle=True,
    random_state=RANDOM_STATE
)

specificity_scorer = make_scorer(
    recall_score,
    pos_label=0,
    zero_division=0
)

scoring = {
    "accuracy": "accuracy",
    "balanced_accuracy": "balanced_accuracy",
    "precision": make_scorer(
        __import__("sklearn.metrics", fromlist=["precision_score"])
        .precision_score,
        zero_division=0
    ),
    "sensitivity": "recall",
    "specificity": specificity_scorer,
    "f1": "f1",
    "roc_auc": "roc_auc",
    "average_precision": "average_precision"
}


# ============================================================
# 7. GRID SEARCH
# ============================================================

grid_search = GridSearchCV(
    estimator=pipeline,
    param_grid=param_grid,
    scoring=scoring,
    refit="balanced_accuracy",
    cv=cv,
    n_jobs=-1,
    verbose=1,
    return_train_score=True,
    error_score="raise"
)

print("\nStarting hyperparameter optimization...")

search_start = time.perf_counter()

# Convergence warnings are intentionally not suppressed.
warnings.simplefilter("always", ConvergenceWarning)

grid_search.fit(X_train, y_train)

search_time = time.perf_counter() - search_start

print("\nGrid search completed.")
print(f"Search time: {search_time:.2f} seconds")
print(f"Search time: {search_time / 60:.2f} minutes")


# ============================================================
# 8. SAVE COMPLETE SEARCH RESULTS
# ============================================================

search_results = pd.DataFrame(grid_search.cv_results_)

search_results = search_results.sort_values(
    "rank_test_balanced_accuracy"
).reset_index(drop=True)

search_results.to_csv(
    RESULTS_DIR / "all_search_results.csv",
    index=False
)

search_results.head(10).to_csv(
    RESULTS_DIR / "top_10_configurations.csv",
    index=False
)

best_model = grid_search.best_estimator_

best_params = {
    key.replace("classifier__", ""): value
    for key, value in grid_search.best_params_.items()
}

with open(
    RESULTS_DIR / "best_hyperparameters.json", "w"
) as file:

    json.dump(best_params, file, indent=4)

pd.DataFrame([
    {
        "parameter": key,
        "value": str(value)
    }
    for key, value in best_params.items()
]).to_csv(
    RESULTS_DIR / "best_hyperparameters.csv",
    index=False
)

print("\n" + "=" * 70)
print("BEST HYPERPARAMETER CONFIGURATION")
print("=" * 70)

for parameter, value in best_params.items():
    print(f"{parameter}: {value}")

print(
    "\nBest validation balanced accuracy: "
    f"{grid_search.best_score_:.4f}"
)


# ============================================================
# 9. OPTIMIZED CROSS-VALIDATION PERFORMANCE
# ============================================================

best_index = grid_search.best_index_

cv_results = grid_search.cv_results_

metric_rows = []

for metric in scoring:

    train_mean = cv_results[
        f"mean_train_{metric}"
    ][best_index]

    validation_mean = cv_results[
        f"mean_test_{metric}"
    ][best_index]

    validation_std = cv_results[
        f"std_test_{metric}"
    ][best_index]

    metric_rows.append({
        "metric": metric,
        "training_mean": train_mean,
        "validation_mean": validation_mean,
        "validation_std": validation_std,
        "generalization_gap": (
            train_mean - validation_mean
        )
    })

optimized_cv = pd.DataFrame(metric_rows)

optimized_cv.to_csv(
    RESULTS_DIR / "optimized_cv_results.csv",
    index=False
)

print("\n" + "=" * 70)
print("OPTIMIZED CROSS-VALIDATION RESULTS")
print("=" * 70)

print(
    optimized_cv.round(4).to_string(index=False)
)


# ============================================================
# 10. CROSS-VALIDATION RESULTS BY FOLD
# ============================================================

fold_rows = []

for fold in range(N_SPLITS):

    row = {"fold": fold + 1}

    for metric in scoring:

        row[f"training_{metric}"] = cv_results[
            f"split{fold}_train_{metric}"
        ][best_index]

        row[f"validation_{metric}"] = cv_results[
            f"split{fold}_test_{metric}"
        ][best_index]

    fold_rows.append(row)

pd.DataFrame(fold_rows).to_csv(
    RESULTS_DIR / "optimized_cv_folds.csv",
    index=False
)


# ============================================================
# 11. RETAINED FEATURES AND MODEL COEFFICIENTS
# ============================================================

constant_mask = best_model.named_steps[
    "constant_removal"
].get_support()

nonconstant_features = feature_names[constant_mask]

duplicate_mask = best_model.named_steps[
    "duplicate_removal"
].get_support()

retained_features = nonconstant_features[
    duplicate_mask
]

classifier = best_model.named_steps["classifier"]

coefficients = classifier.coef_[0]

coefficient_results = pd.DataFrame({
    "feature": retained_features,
    "coefficient": coefficients,
    "absolute_coefficient": np.abs(coefficients),
    "odds_ratio": np.exp(
        np.clip(coefficients, -700, 700)
    )
})

coefficient_results = coefficient_results.sort_values(
    "absolute_coefficient",
    ascending=False
).reset_index(drop=True)

coefficient_results.insert(
    0,
    "rank",
    np.arange(1, len(coefficient_results) + 1)
)

coefficient_results.to_csv(
    RESULTS_DIR / "feature_coefficients.csv",
    index=False
)

pd.DataFrame({
    "feature": retained_features
}).to_csv(
    RESULTS_DIR / "retained_features.csv",
    index=False
)

nonzero_coefficients = np.count_nonzero(
    np.abs(coefficients) > 1e-8
)

print("\nFeature preprocessing:")
print(f"Original features: {len(feature_names)}")

print(
    "Constant features removed: "
    f"{len(feature_names) - len(nonconstant_features)}"
)

print(
    "Duplicate features removed: "
    f"{len(nonconstant_features) - len(retained_features)}"
)

print(f"Retained features: {len(retained_features)}")
print(f"Nonzero coefficients: {nonzero_coefficients}")
print(f"Solver iterations: {classifier.n_iter_[0]}")

if classifier.n_iter_[0] >= classifier.max_iter:
    print(
        "WARNING: Best model reached the "
        "maximum number of solver iterations."
    )

print("\nTop 15 features by absolute coefficient:")

print(
    coefficient_results.head(15)
    .round(6)
    .to_string(index=False)
)


# ============================================================
# 12. COMPARE BASELINE AND OPTIMIZED MODELS
# ============================================================

baseline_path = (
    BASELINE_DIR / "cross_validation_results.csv"
)

comparison = None

if baseline_path.exists():

    baseline_cv = pd.read_csv(baseline_path)

    baseline_cv["metric"] = (
        baseline_cv["metric"]
        .replace({
            "recall": "sensitivity",
            "f1_score": "f1"
        })
    )

    comparison = baseline_cv[
        ["metric", "training_mean", "validation_mean"]
    ].merge(
        optimized_cv[
            ["metric", "training_mean", "validation_mean"]
        ],
        on="metric",
        suffixes=("_baseline", "_optimized")
    )

    comparison["validation_improvement"] = (
        comparison["validation_mean_optimized"]
        - comparison["validation_mean_baseline"]
    )

    comparison["baseline_gap"] = (
        comparison["training_mean_baseline"]
        - comparison["validation_mean_baseline"]
    )

    comparison["optimized_gap"] = (
        comparison["training_mean_optimized"]
        - comparison["validation_mean_optimized"]
    )

    comparison["gap_reduction"] = (
        comparison["baseline_gap"]
        - comparison["optimized_gap"]
    )

    comparison.to_csv(
        RESULTS_DIR / "baseline_vs_optimized.csv",
        index=False
    )

    print("\n" + "=" * 70)
    print("BASELINE VS OPTIMIZED LOGISTIC REGRESSION")
    print("=" * 70)

    print(
        comparison[
            [
                "metric",
                "validation_mean_baseline",
                "validation_mean_optimized",
                "validation_improvement"
            ]
        ].round(4).to_string(index=False)
    )

else:

    print(
        "\nBaseline cross-validation results not found. "
        "Baseline comparison skipped."
    )


# ============================================================
# 13. PREPARE SEARCH RESULTS FOR VISUALIZATION
# ============================================================

plot_data = search_results.copy()

plot_data["C"] = plot_data[
    "param_classifier__C"
].astype(float)

plot_data["l1_ratio"] = plot_data[
    "param_classifier__l1_ratio"
].astype(float)


def get_penalty_type(l1_ratio):

    if l1_ratio == 0.0:
        return "l2"

    elif l1_ratio == 1.0:
        return "l1"

    else:
        return "elasticnet"


plot_data["penalty"] = plot_data[
    "l1_ratio"
].apply(get_penalty_type)


def format_class_weight(weight):

    if weight is None:
        return "None"

    if isinstance(weight, str):
        return weight

    return f"{weight[0]:g}:1"


plot_data["class_weight"] = plot_data[
    "param_classifier__class_weight"
].apply(format_class_weight)

plot_data["generalization_gap"] = (
    plot_data["mean_train_balanced_accuracy"]
    - plot_data["mean_test_balanced_accuracy"]
)


# ============================================================
# 14. REGULARIZATION STRENGTH ANALYSIS
# ============================================================

# Best validation score for each C and penalty type.

regularization_results = (
    plot_data.groupby(
        ["C", "penalty"],
        as_index=False
    )["mean_test_balanced_accuracy"]
    .max()
)

regularization_results.to_csv(
    RESULTS_DIR / "regularization_strength_results.csv",
    index=False
)

fig, ax = plt.subplots(figsize=(9, 5))

for penalty in ["l1", "l2", "elasticnet"]:

    subset = regularization_results[
        regularization_results["penalty"] == penalty
    ].sort_values("C")

    ax.plot(
        subset["C"],
        subset["mean_test_balanced_accuracy"],
        marker="o",
        linewidth=2,
        label=penalty.upper()
    )

ax.set_xscale("log")

ax.set_xlabel("Regularization Parameter (C)")
ax.set_ylabel("Best Validation Balanced Accuracy")
ax.set_title("Effect of Regularization Strength")
ax.legend()

fig.tight_layout()

fig.savefig(
    RESULTS_DIR / "regularization_strength.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)


# ============================================================
# 15. REGULARIZATION TYPE COMPARISON
# ============================================================

penalty_results = (
    plot_data.groupby("penalty")
    ["mean_test_balanced_accuracy"]
    .agg(["mean", "max", "std"])
    .reset_index()
)

penalty_results.to_csv(
    RESULTS_DIR / "regularization_type_results.csv",
    index=False
)

fig, ax = plt.subplots(figsize=(8, 5))

sns.boxplot(
    data=plot_data,
    x="penalty",
    y="mean_test_balanced_accuracy",
    order=["l1", "l2", "elasticnet"],
    ax=ax
)

ax.set_xlabel("Regularization Type")
ax.set_ylabel("Validation Balanced Accuracy")
ax.set_title("Comparison of Regularization Methods")

fig.tight_layout()

fig.savefig(
    RESULTS_DIR / "regularization_type_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)


# ============================================================
# 16. CLASS WEIGHT ANALYSIS
# ============================================================

# Select the best configuration within each weighting group.

weight_order = [
    "None",
    "balanced",
    "1.5:1",
    "2:1",
    "2.5:1",
    "3:1",
    "4:1"
]

best_weight_indices = plot_data.groupby(
    "class_weight"
)["mean_test_balanced_accuracy"].idxmax()

weight_results = plot_data.loc[
    best_weight_indices,
    [
        "class_weight",
        "mean_test_balanced_accuracy",
        "mean_test_sensitivity",
        "mean_test_specificity",
        "mean_test_roc_auc"
    ]
].copy()

weight_results["class_weight"] = pd.Categorical(
    weight_results["class_weight"],
    categories=weight_order,
    ordered=True
)

weight_results = weight_results.sort_values(
    "class_weight"
)

weight_results.to_csv(
    RESULTS_DIR / "class_weight_results.csv",
    index=False
)

fig, ax = plt.subplots(figsize=(10, 5))

x = np.arange(len(weight_results))

ax.plot(
    x,
    weight_results["mean_test_balanced_accuracy"],
    marker="o",
    linewidth=2,
    label="Balanced Accuracy"
)

ax.plot(
    x,
    weight_results["mean_test_sensitivity"],
    marker="s",
    linewidth=2,
    label="Sensitivity"
)

ax.plot(
    x,
    weight_results["mean_test_specificity"],
    marker="^",
    linewidth=2,
    label="Specificity"
)

ax.set_xticks(x)
ax.set_xticklabels(weight_results["class_weight"])

ax.set_xlabel("Class Weight (Healthy : Injured)")
ax.set_ylabel("Validation Performance")
ax.set_title("Class Weighting and Classification Performance")

ax.set_ylim(0, 1)
ax.legend()

fig.tight_layout()

fig.savefig(
    RESULTS_DIR / "class_weight_analysis.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)


# ============================================================
# 17. TRAINING VS VALIDATION PERFORMANCE
# ============================================================

fig, ax = plt.subplots(figsize=(7, 6))

sns.scatterplot(
    data=plot_data,
    x="mean_train_balanced_accuracy",
    y="mean_test_balanced_accuracy",
    hue="penalty",
    alpha=0.65,
    ax=ax
)

best_row = search_results.iloc[0]

ax.scatter(
    best_row["mean_train_balanced_accuracy"],
    best_row["mean_test_balanced_accuracy"],
    marker="*",
    s=300,
    color="red",
    edgecolor="black",
    label="Selected Configuration",
    zorder=5
)

ax.plot(
    [0.45, 1.0],
    [0.45, 1.0],
    linestyle="--",
    color="gray",
    label="Equal Training and Validation"
)

ax.set_xlim(0.45, 1.0)
ax.set_ylim(0.45, 1.0)

ax.set_xlabel("Training Balanced Accuracy")
ax.set_ylabel("Validation Balanced Accuracy")
ax.set_title("Training vs. Validation Performance")

ax.legend()

fig.tight_layout()

fig.savefig(
    RESULTS_DIR / "training_vs_validation.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)


# ============================================================
# 18. HYPERPARAMETER SEARCH DISTRIBUTION
# ============================================================

fig, ax = plt.subplots(figsize=(8, 5))

sns.histplot(
    plot_data["mean_test_balanced_accuracy"],
    bins=25,
    kde=True,
    ax=ax
)

ax.axvline(
    grid_search.best_score_,
    color="red",
    linestyle="--",
    linewidth=2,
    label="Best Configuration"
)

ax.set_xlabel("Validation Balanced Accuracy")
ax.set_ylabel("Number of Configurations")
ax.set_title("Hyperparameter Search Distribution")
ax.legend()

fig.tight_layout()

fig.savefig(
    RESULTS_DIR / "search_distribution.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)


# ============================================================
# 19. BASELINE VS OPTIMIZED VISUALIZATIONS
# ============================================================

if comparison is not None:

    selected_metrics = [
        "accuracy",
        "balanced_accuracy",
        "precision",
        "sensitivity",
        "specificity",
        "f1",
        "roc_auc"
    ]

    metric_labels = {
        "accuracy": "Accuracy",
        "balanced_accuracy": "Balanced Accuracy",
        "precision": "Precision",
        "sensitivity": "Sensitivity",
        "specificity": "Specificity",
        "f1": "F1-score",
        "roc_auc": "ROC-AUC"
    }

    plot_comparison = (
        comparison.set_index("metric")
        .reindex(selected_metrics)
        .dropna()
        .reset_index()
    )

    labels = [
        metric_labels[m]
        for m in plot_comparison["metric"]
    ]

    x = np.arange(len(plot_comparison))
    width = 0.36

    fig, ax = plt.subplots(figsize=(11, 5))

    ax.bar(
        x - width / 2,
        plot_comparison["validation_mean_baseline"],
        width,
        label="Baseline"
    )

    ax.bar(
        x + width / 2,
        plot_comparison["validation_mean_optimized"],
        width,
        label="Optimized"
    )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=25, ha="right")

    ax.set_ylabel("Cross-Validation Performance")
    ax.set_ylim(0, 1)

    ax.set_title("Baseline vs. Optimized Logistic Regression")
    ax.legend()

    fig.tight_layout()

    fig.savefig(
        RESULTS_DIR / "baseline_vs_optimized.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    # Generalization gap comparison

    fig, ax = plt.subplots(figsize=(11, 5))

    ax.bar(
        x - width / 2,
        plot_comparison["baseline_gap"],
        width,
        label="Baseline"
    )

    ax.bar(
        x + width / 2,
        plot_comparison["optimized_gap"],
        width,
        label="Optimized"
    )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=25, ha="right")

    ax.set_ylabel("Training - Validation Performance")
    ax.set_title("Generalization Gap Comparison")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.legend()

    fig.tight_layout()

    fig.savefig(
        RESULTS_DIR / "generalization_gap.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)


# ============================================================
# 20. OPTIMIZED MODEL COEFFICIENT VISUALIZATION
# ============================================================

top_features = coefficient_results.head(20).copy()

top_features = top_features.sort_values(
    "absolute_coefficient"
)

colors = [
    "firebrick" if value > 0 else "steelblue"
    for value in top_features["coefficient"]
]

fig, ax = plt.subplots(figsize=(10, 8))

ax.barh(
    top_features["feature"],
    top_features["coefficient"],
    color=colors
)

ax.axvline(0, color="black", linewidth=1)

ax.set_xlabel("Standardized Logistic Regression Coefficient")
ax.set_ylabel("Biomechanical Feature")
ax.set_title("Top 20 Logistic Regression Coefficients")

from matplotlib.patches import Patch

ax.legend(handles=[
    Patch(
        color="firebrick",
        label="Positive Association with Injury"
    ),
    Patch(
        color="steelblue",
        label="Negative Association with Injury"
    )
])

fig.tight_layout()

fig.savefig(
    RESULTS_DIR / "feature_coefficients.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)


# ============================================================
# 21. COMPUTATIONAL PERFORMANCE
# ============================================================

total_time = time.perf_counter() - total_start

computational_performance = pd.DataFrame([{
    "configurations_evaluated": n_configurations,
    "cross_validation_folds": N_SPLITS,
    "total_cv_fits": n_configurations * N_SPLITS,
    "grid_search_seconds": search_time,
    "best_model_refit_seconds": grid_search.refit_time_,
    "best_model_mean_cv_fit_seconds": (
        cv_results["mean_fit_time"][best_index]
    ),
    "total_execution_seconds": total_time,
    "retained_features": len(retained_features),
    "nonzero_coefficients": nonzero_coefficients,
    "solver_iterations": classifier.n_iter_[0]
}])

computational_performance.to_csv(
    RESULTS_DIR / "computational_performance.csv",
    index=False
)


# ============================================================
# 22. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("OPTIMIZATION COMPLETE")
print("=" * 70)

print(f"Configurations evaluated: {n_configurations}")
print(f"Total CV fits: {n_configurations * N_SPLITS}")

print(
    "Best validation balanced accuracy: "
    f"{grid_search.best_score_:.4f}"
)

print(f"Retained features: {len(retained_features)}")
print(f"Nonzero coefficients: {nonzero_coefficients}")

print(f"Grid search time: {search_time:.2f} seconds")
print(f"Total execution time: {total_time:.2f} seconds")

print(f"\nResults saved to:\n{RESULTS_DIR}")

print(
    "\nNo testing data was accessed during optimization."
)

print("=" * 70)
