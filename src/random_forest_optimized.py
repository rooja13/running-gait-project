
"""
Running Gait Analysis
CompE 510 - Machine Learning for Engineers

Random Forest Hyperparameter Optimization

Purpose:
    Optimize Random Forest hyperparameters using
    randomized search and stratified five-fold
    cross-validation.

    Model selection is performed exclusively
    using the training dataset.

    0 = Healthy
    1 = Injured
"""

from pathlib import Path
import time
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import VarianceThreshold
from sklearn.pipeline import Pipeline

from sklearn.model_selection import (
    StratifiedKFold,
    RandomizedSearchCV,
    cross_validate
)

from sklearn.metrics import (
    make_scorer,
    precision_score,
    recall_score,
    f1_score
)


# ==========================================================
# 1. FILE PATHS AND CONFIGURATION
# ==========================================================

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data" / "processed"

BASELINE_DIR = ROOT / "results" / "random_forest"

RESULTS_DIR = (
    ROOT / "results" / "random_forest_optimized"
)

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42

N_FOLDS = 5

N_ITERATIONS = 100

PRIMARY_METRIC = "balanced_accuracy"


# ==========================================================
# 2. LOAD TRAINING DATA ONLY
# ==========================================================

X_train = pd.read_csv(
    DATA_DIR / "X_train.csv"
)

y_train = pd.read_csv(
    DATA_DIR / "y_train.csv"
)["injury_label"]

print("\n" + "=" * 60)
print("RANDOM FOREST HYPERPARAMETER OPTIMIZATION")
print("=" * 60)

print("\nTraining predictors:", X_train.shape)
print("Training labels:", y_train.shape)

print(
    "Missing training values:",
    X_train.isna().sum().sum()
)

assert len(X_train) == len(y_train)

assert y_train.isin([0, 1]).all()

assert y_train.nunique() == 2

print("\nTraining class distribution:")

for label, name in [(0, "Healthy"), (1, "Injured")]:

    count = (y_train == label).sum()

    print(
        f"{name}: {count} "
        f"({count / len(y_train):.2%})"
    )

print("\nTesting dataset is not loaded.")


# ==========================================================
# 3. DUPLICATE FEATURE REMOVAL
# ==========================================================

class DuplicateFeatureRemover(
    BaseEstimator,
    TransformerMixin
):
    """
    Remove exactly identical feature columns.

    Duplicate detection is performed using
    training data only.
    """

    def fit(self, X, y=None):

        X = np.asarray(X)

        self.n_features_in_ = X.shape[1]

        self.keep_indices_ = []

        for i in range(X.shape[1]):

            duplicate = False

            for j in self.keep_indices_:

                if np.array_equal(
                    X[:, i],
                    X[:, j]
                ):

                    duplicate = True
                    break

            if not duplicate:

                self.keep_indices_.append(i)

        self.keep_indices_ = np.array(
            self.keep_indices_,
            dtype=int
        )

        return self

    def transform(self, X):

        X = np.asarray(X)

        return X[:, self.keep_indices_]

    def get_support(self):

        mask = np.zeros(
            self.n_features_in_,
            dtype=bool
        )

        mask[self.keep_indices_] = True

        return mask


# ==========================================================
# 4. CREATE RANDOM FOREST PIPELINE
# ==========================================================

rf_pipeline = Pipeline([

    # Replace missing measurements.
    (
        "imputer",
        SimpleImputer(
            strategy="median",
            keep_empty_features=True
        )
    ),

    # Remove constant features.
    (
        "variance",
        VarianceThreshold(
            threshold=0.0
        )
    ),

    # Remove identical features.
    (
        "duplicates",
        DuplicateFeatureRemover()
    ),

    # Random Forest classifier.
    (
        "classifier",
        RandomForestClassifier(

            n_estimators=200,

            criterion="gini",

            max_depth=5,

            min_samples_split=10,

            min_samples_leaf=5,

            max_features="sqrt",

            class_weight="balanced",

            bootstrap=True,

            random_state=RANDOM_STATE,

            # Parallelization occurs at the
            # search level instead.
            n_jobs=1
        )
    )

])


# ==========================================================
# 5. DEFINE HYPERPARAMETER SEARCH SPACE
# ==========================================================

param_distributions = {

    "classifier__n_estimators": [
        100, 200, 300, 500
    ],

    "classifier__max_depth": [
        2, 3, 4, 5, 6, 8, 10, None
    ],

    "classifier__min_samples_split": [
        5, 10, 15, 20, 30, 40
    ],

    "classifier__min_samples_leaf": [
        2, 5, 10, 15, 20
    ],

    "classifier__max_features": [
        "sqrt", "log2", 0.2, 0.3, 0.5
    ],

    "classifier__criterion": [
        "gini", "entropy"
    ],

    "classifier__class_weight": [
        None,
        "balanced",
        "balanced_subsample"
    ],

    "classifier__max_samples": [
        0.6, 0.8, 1.0
    ]

}

print("\n" + "=" * 60)
print("HYPERPARAMETER SEARCH SPACE")
print("=" * 60)

total_combinations = 1

for parameter, values in param_distributions.items():

    name = parameter.replace(
        "classifier__", ""
    )

    print(f"{name}: {values}")

    total_combinations *= len(values)

print(
    "\nTotal possible configurations:",
    total_combinations
)

print(
    "Random configurations evaluated:",
    N_ITERATIONS
)

print(
    "Total search model fits:",
    N_ITERATIONS * N_FOLDS
)


# ==========================================================
# 6. DEFINE CROSS-VALIDATION AND METRICS
# ==========================================================

cv = StratifiedKFold(

    n_splits=N_FOLDS,

    shuffle=True,

    random_state=RANDOM_STATE
)

scoring = {

    "accuracy": "accuracy",

    "balanced_accuracy": "balanced_accuracy",

    "precision": make_scorer(
        precision_score,
        zero_division=0
    ),

    "recall": make_scorer(
        recall_score,
        pos_label=1,
        zero_division=0
    ),

    "specificity": make_scorer(
        recall_score,
        pos_label=0,
        zero_division=0
    ),

    "f1": make_scorer(
        f1_score,
        zero_division=0
    ),

    "roc_auc": "roc_auc"

}

print("\nPrimary optimization metric:", PRIMARY_METRIC)


# ==========================================================
# 7. CONFIGURE RANDOMIZED SEARCH
# ==========================================================

random_search = RandomizedSearchCV(

    estimator=rf_pipeline,

    param_distributions=param_distributions,

    n_iter=N_ITERATIONS,

    scoring=scoring,

    # Select the configuration with the highest
    # mean validation balanced accuracy.
    refit=PRIMARY_METRIC,

    cv=cv,

    random_state=RANDOM_STATE,

    return_train_score=True,

    # Use available CPU cores for the search.
    n_jobs=-1,

    verbose=1,

    error_score="raise"
)


# ==========================================================
# 8. EXECUTE HYPERPARAMETER OPTIMIZATION
# ==========================================================

print("\n" + "=" * 60)
print("STARTING RANDOMIZED SEARCH")
print("=" * 60)

start_time = time.perf_counter()

random_search.fit(
    X_train,
    y_train
)

search_time = time.perf_counter() - start_time

print("\nRandomized search complete.")

print(
    f"Total search time: "
    f"{search_time:.2f} seconds"
)

print(
    f"Total search time: "
    f"{search_time / 60:.2f} minutes"
)

print(
    f"Best validation balanced accuracy: "
    f"{random_search.best_score_:.4f}"
)


# ==========================================================
# 9. IDENTIFY OPTIMAL HYPERPARAMETERS
# ==========================================================

best_params = {

    parameter.replace("classifier__", ""): value

    for parameter, value
    in random_search.best_params_.items()

}

print("\n" + "=" * 60)
print("OPTIMAL HYPERPARAMETERS")
print("=" * 60)

for parameter, value in best_params.items():

    print(f"{parameter}: {value}")

with open(
    RESULTS_DIR / "best_hyperparameters.json",
    "w"
) as file:

    json.dump(
        best_params,
        file,
        indent=4
    )

pd.DataFrame([

    {
        "hyperparameter": parameter,
        "optimized_value": value
    }

    for parameter, value in best_params.items()

]).to_csv(

    RESULTS_DIR / "best_hyperparameters.csv",

    index=False
)


# ==========================================================
# 10. SAVE ALL SEARCH RESULTS
# ==========================================================

search_results = pd.DataFrame(
    random_search.cv_results_
)

search_results["balanced_accuracy_gap"] = (

    search_results[
        "mean_train_balanced_accuracy"
    ]

    - search_results[
        "mean_test_balanced_accuracy"
    ]

)

search_results["roc_auc_gap"] = (

    search_results[
        "mean_train_roc_auc"
    ]

    - search_results[
        "mean_test_roc_auc"
    ]

)

search_results = search_results.sort_values(

    "rank_test_balanced_accuracy"

).reset_index(drop=True)

search_results.to_csv(

    RESULTS_DIR / "all_search_results.csv",

    index=False
)

print("\n" + "=" * 60)
print("TOP 10 HYPERPARAMETER CONFIGURATIONS")
print("=" * 60)

display_columns = [

    "rank_test_balanced_accuracy",

    "mean_train_balanced_accuracy",

    "mean_test_balanced_accuracy",

    "std_test_balanced_accuracy",

    "mean_test_roc_auc",

    "balanced_accuracy_gap"

]

print(

    search_results[
        display_columns
    ].head(10).round(4).to_string(index=False)

)

search_results.head(10).to_csv(

    RESULTS_DIR / "top_10_configurations.csv",

    index=False
)


# ==========================================================
# 11. EXTRACT BEST CONFIGURATION PERFORMANCE
# ==========================================================

best_index = random_search.best_index_

cv_results = random_search.cv_results_

optimized_summary = []

print("\n" + "=" * 60)
print("OPTIMIZED CROSS-VALIDATION PERFORMANCE")
print("=" * 60)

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

    gap = train_mean - validation_mean

    print(f"\n{metric.upper()}")

    print(
        f"Training mean: "
        f"{train_mean:.4f}"
    )

    print(
        f"Validation mean: "
        f"{validation_mean:.4f}"
    )

    print(
        f"Validation std: "
        f"{validation_std:.4f}"
    )

    print(
        f"Generalization gap: "
        f"{gap:.4f}"
    )

    optimized_summary.append({

        "metric": metric,

        "training_mean": train_mean,

        "validation_mean": validation_mean,

        "validation_std": validation_std,

        "generalization_gap": gap

    })

optimized_summary_df = pd.DataFrame(
    optimized_summary
)

optimized_summary_df.to_csv(

    RESULTS_DIR / "optimized_cv_results.csv",

    index=False
)


# ==========================================================
# 12. COMPARE WITH BASELINE RANDOM FOREST
# ==========================================================

baseline_summary = pd.read_csv(

    BASELINE_DIR / "cross_validation_results.csv"

)

comparison_df = baseline_summary.merge(

    optimized_summary_df,

    on="metric",

    suffixes=("_baseline", "_optimized")

)

comparison_df["validation_improvement"] = (

    comparison_df["validation_mean_optimized"]

    - comparison_df["validation_mean_baseline"]

)

comparison_df["baseline_gap"] = (

    comparison_df["training_mean_baseline"]

    - comparison_df["validation_mean_baseline"]

)

comparison_df["optimized_gap"] = (

    comparison_df["training_mean_optimized"]

    - comparison_df["validation_mean_optimized"]

)

comparison_df["gap_reduction"] = (

    comparison_df["baseline_gap"]

    - comparison_df["optimized_gap"]

)

print("\n" + "=" * 60)
print("BASELINE VS OPTIMIZED RANDOM FOREST")
print("=" * 60)

comparison_columns = [

    "metric",

    "validation_mean_baseline",

    "validation_mean_optimized",

    "validation_improvement",

    "baseline_gap",

    "optimized_gap",

    "gap_reduction"

]

print(

    comparison_df[
        comparison_columns
    ].round(4).to_string(index=False)

)

comparison_df.to_csv(

    RESULTS_DIR / "baseline_vs_optimized.csv",

    index=False
)


# ==========================================================
# 13. IDENTIFY RETAINED FEATURES
# ==========================================================

# RandomizedSearchCV automatically refits the
# selected pipeline using all training data.

best_model = random_search.best_estimator_

original_features = np.array(
    X_train.columns
)

variance_mask = best_model.named_steps[
    "variance"
].get_support()

features_after_variance = original_features[
    variance_mask
]

duplicate_mask = best_model.named_steps[
    "duplicates"
].get_support()

final_features = features_after_variance[
    duplicate_mask
]

print("\n" + "=" * 60)
print("OPTIMIZED MODEL FEATURE SUMMARY")
print("=" * 60)

print(
    "Original features:",
    len(original_features)
)

print(
    "Constant features removed:",
    len(original_features)
    - len(features_after_variance)
)

print(
    "Duplicate features removed:",
    len(features_after_variance)
    - len(final_features)
)

print(
    "Final retained features:",
    len(final_features)
)

pd.DataFrame({

    "feature": final_features

}).to_csv(

    RESULTS_DIR / "retained_features.csv",

    index=False
)


# ==========================================================
# 14. PLOT BASELINE VS OPTIMIZED VALIDATION METRICS
# ==========================================================

plot_df = comparison_df.set_index(
    "metric"
)[[

    "validation_mean_baseline",

    "validation_mean_optimized"

]]

plot_df.columns = [

    "Baseline Random Forest",

    "Optimized Random Forest"

]

ax = plot_df.plot(

    kind="bar",

    figsize=(11, 6),

    width=0.75
)

ax.set_title(

    "Baseline vs Optimized Random Forest\n"
    "Five-Fold Cross-Validation"

)

ax.set_ylabel("Mean Validation Score")

ax.set_xlabel("Evaluation Metric")

ax.set_ylim(0, 1.1)

plt.xticks(
    rotation=30,
    ha="right"
)

for container in ax.containers:

    ax.bar_label(

        container,

        fmt="%.3f",

        fontsize=8
    )

plt.legend()

plt.tight_layout()

plt.savefig(

    RESULTS_DIR / "baseline_vs_optimized.png",

    dpi=300,

    bbox_inches="tight"
)

plt.close()


# ==========================================================
# 15. PLOT GENERALIZATION GAP
# ==========================================================

gap_df = comparison_df.set_index(
    "metric"
)[[

    "baseline_gap",

    "optimized_gap"

]]

gap_df.columns = [

    "Baseline Random Forest",

    "Optimized Random Forest"

]

ax = gap_df.plot(

    kind="bar",

    figsize=(11, 6),

    width=0.75
)

ax.set_title(

    "Random Forest Generalization Gap\n"
    "Training Score Minus Validation Score"

)

ax.set_ylabel("Generalization Gap")

ax.set_xlabel("Evaluation Metric")

ax.axhline(
    0,
    color="black",
    linewidth=0.8
)

plt.xticks(
    rotation=30,
    ha="right"
)

for container in ax.containers:

    ax.bar_label(

        container,

        fmt="%.3f",

        fontsize=8
    )

plt.legend()

plt.tight_layout()

plt.savefig(

    RESULTS_DIR / "generalization_gap.png",

    dpi=300,

    bbox_inches="tight"
)

plt.close()


# ==========================================================
# 16. PLOT SEARCH PERFORMANCE DISTRIBUTION
# ==========================================================

plt.figure(figsize=(9, 6))

plt.hist(

    search_results[
        "mean_test_balanced_accuracy"
    ],

    bins=15,

    edgecolor="black",

    alpha=0.75
)

baseline_balanced_accuracy = (

    baseline_summary.loc[

        baseline_summary["metric"]
        == "balanced_accuracy",

        "validation_mean"

    ].iloc[0]

)

plt.axvline(

    baseline_balanced_accuracy,

    color="gray",

    linestyle="--",

    linewidth=2,

    label=(
        f"Baseline = "
        f"{baseline_balanced_accuracy:.3f}"
    )

)

plt.axvline(

    random_search.best_score_,

    color="black",

    linestyle="-",

    linewidth=2,

    label=(
        f"Best search result = "
        f"{random_search.best_score_:.3f}"
    )

)

plt.title(

    "Distribution of Random Forest "
    "Hyperparameter Search Results"

)

plt.xlabel("Mean Validation Balanced Accuracy")

plt.ylabel("Number of Configurations")

plt.legend()

plt.tight_layout()

plt.savefig(

    RESULTS_DIR / "search_distribution.png",

    dpi=300,

    bbox_inches="tight"
)

plt.close()


# ==========================================================
# 17. PLOT TRAINING VS VALIDATION PERFORMANCE
# ==========================================================

plt.figure(figsize=(8, 7))

plt.scatter(

    search_results[
        "mean_train_balanced_accuracy"
    ],

    search_results[
        "mean_test_balanced_accuracy"
    ],

    alpha=0.6,

    label="Random search configurations"
)

baseline_train_score = (

    baseline_summary.loc[

        baseline_summary["metric"]
        == "balanced_accuracy",

        "training_mean"

    ].iloc[0]

)

plt.scatter(

    baseline_train_score,

    baseline_balanced_accuracy,

    marker="s",

    s=100,

    label="Baseline configuration"
)

plt.scatter(

    cv_results[
        "mean_train_balanced_accuracy"
    ][best_index],

    random_search.best_score_,

    marker="*",

    s=220,

    label="Best search configuration"
)

plt.plot(

    [0.45, 1.0],

    [0.45, 1.0],

    linestyle="--",

    color="gray",

    label="Equal training and validation"
)

plt.xlim(0.45, 1.02)

plt.ylim(0.45, 1.02)

plt.xlabel("Mean Training Balanced Accuracy")

plt.ylabel("Mean Validation Balanced Accuracy")

plt.title("Random Forest Model Generalization")

plt.legend()

plt.grid(alpha=0.25)

plt.tight_layout()

plt.savefig(

    RESULTS_DIR / "training_vs_validation.png",

    dpi=300,

    bbox_inches="tight"
)

plt.close()


# ==========================================================
# 18. PLOT EFFECT OF TREE DEPTH
# ==========================================================

depth_results = search_results.copy()

depth_results["max_depth"] = (

    depth_results["params"].apply(

        lambda params: str(
            params["classifier__max_depth"]
        )

    )

)

depth_order = [

    "2", "3", "4", "5",
    "6", "8", "10", "None"

]

plt.figure(figsize=(10, 6))

sns.boxplot(

    data=depth_results,

    x="max_depth",

    y="mean_test_balanced_accuracy",

    order=depth_order

)

sns.stripplot(

    data=depth_results,

    x="max_depth",

    y="mean_test_balanced_accuracy",

    order=depth_order,

    color="black",

    alpha=0.4,

    jitter=False,

    size=4
)

plt.title(

    "Validation Balanced Accuracy "
    "Across Maximum Tree Depths"

)

plt.xlabel("Maximum Tree Depth")

plt.ylabel("Mean Validation Balanced Accuracy")

plt.tight_layout()

plt.savefig(

    RESULTS_DIR / "max_depth_analysis.png",

    dpi=300,

    bbox_inches="tight"
)

plt.close()


# ==========================================================
# 19. OPTIMIZED FEATURE IMPORTANCE
# ==========================================================

trained_rf = best_model.named_steps[
    "classifier"
]

importance_df = pd.DataFrame({

    "feature": final_features,

    "importance":
        trained_rf.feature_importances_

})

importance_df = importance_df.sort_values(

    "importance",

    ascending=False

).reset_index(drop=True)

importance_df.to_csv(

    RESULTS_DIR / "feature_importance.csv",

    index=False
)

print("\n" + "=" * 60)
print("OPTIMIZED MODEL TOP 15 FEATURES")
print("=" * 60)

print(

    importance_df.head(15).to_string(
        index=False
    )

)

top_features = importance_df.head(15)

plt.figure(figsize=(10, 8))

plt.barh(

    top_features["feature"],

    top_features["importance"]

)

plt.gca().invert_yaxis()

plt.xlabel("Mean Decrease in Impurity")

plt.ylabel("Biomechanical Feature")

plt.title("Optimized Random Forest: Top 15 Features")

plt.tight_layout()

plt.savefig(

    RESULTS_DIR / "feature_importance.png",

    dpi=300,

    bbox_inches="tight"
)

plt.close()


# ==========================================================
# 20. COMPARE BASELINE AND OPTIMIZED FEATURE IMPORTANCE
# ==========================================================

baseline_importance = pd.read_csv(

    BASELINE_DIR / "feature_importance.csv"

)

importance_comparison = baseline_importance.merge(

    importance_df,

    on="feature",

    how="outer",

    suffixes=("_baseline", "_optimized")

).fillna(0)

importance_comparison["importance_change"] = (

    importance_comparison["importance_optimized"]

    - importance_comparison["importance_baseline"]

)

importance_comparison = importance_comparison.sort_values(

    "importance_optimized",

    ascending=False

)

importance_comparison.to_csv(

    RESULTS_DIR / "feature_importance_comparison.csv",

    index=False
)

importance_plot = importance_comparison.head(15)

importance_plot = importance_plot.set_index(
    "feature"
)[[

    "importance_baseline",

    "importance_optimized"

]]

importance_plot.columns = [

    "Baseline Random Forest",

    "Optimized Random Forest"

]

ax = importance_plot.plot(

    kind="barh",

    figsize=(11, 9),

    width=0.8
)

ax.invert_yaxis()

ax.set_xlabel("Mean Decrease in Impurity")

ax.set_ylabel("Biomechanical Feature")

ax.set_title(

    "Baseline vs Optimized "
    "Random Forest Feature Importance"

)

plt.tight_layout()

plt.savefig(

    RESULTS_DIR / "feature_importance_comparison.png",

    dpi=300,

    bbox_inches="tight"
)

plt.close()


# ==========================================================
# 21. SAVE COMPUTATIONAL PERFORMANCE
# ==========================================================

pd.DataFrame([{

    "search_iterations": N_ITERATIONS,

    "cross_validation_folds": N_FOLDS,

    "search_model_fits": N_ITERATIONS * N_FOLDS,

    "search_time_seconds": search_time,

    "search_time_minutes": search_time / 60,

    "final_refit_time_seconds":
        random_search.refit_time_

}]).to_csv(

    RESULTS_DIR / "computational_performance.csv",

    index=False
)


# ==========================================================
# 22. FINAL SUMMARY
# ==========================================================

print("\n" + "=" * 60)
print("RANDOM FOREST OPTIMIZATION COMPLETE")
print("=" * 60)

print(

    f"\nBaseline validation balanced accuracy: "
    f"{baseline_balanced_accuracy:.4f}"

)

print(

    f"Optimized validation balanced accuracy: "
    f"{random_search.best_score_:.4f}"

)

improvement = (

    random_search.best_score_

    - baseline_balanced_accuracy

)

print(

    f"Balanced accuracy change: "
    f"{improvement * 100:+.2f} percentage points"

)

print(

    f"Optimized validation ROC-AUC: "
    f"{cv_results['mean_test_roc_auc'][best_index]:.4f}"

)

print(

    f"Optimized balanced accuracy gap: "
    f"{cv_results['mean_train_balanced_accuracy'][best_index] - random_search.best_score_:.4f}"

)

print(

    f"\nTotal optimization time: "
    f"{search_time:.2f} seconds"

)

print(

    f"\nResults saved to:\n{RESULTS_DIR}"

)

print("\nTesting dataset has not been evaluated.")

print(

    "Review cross-validation results before "
    "selecting the final model."

)
