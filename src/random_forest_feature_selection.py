
"""
Running Gait Analysis
CompE 510 - Machine Learning for Engineers

Random Forest Feature Selection

Purpose:
    Investigate whether reducing the number of
    biomechanical features improves Random Forest
    classification and generalization.

    Feature selection is performed independently
    within each cross-validation training fold.

    Optimized Random Forest hyperparameters are
    held constant across experiments.

    The testing dataset is not used.

    0 = Healthy
    1 = Injured
"""

from pathlib import Path
import time
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer

from sklearn.feature_selection import (
    VarianceThreshold,
    SelectFromModel
)

from sklearn.pipeline import Pipeline

from sklearn.model_selection import (
    StratifiedKFold,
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

OPTIMIZED_DIR = (
    ROOT / "results" / "random_forest_optimized"
)

RESULTS_DIR = (
    ROOT / "results" / "random_forest_feature_selection"
)

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42

N_FOLDS = 5

FEATURE_COUNTS = [
    10,
    20,
    30,
    40,
    50,
    None
]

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

assert len(X_train) == len(y_train)

assert y_train.isin([0, 1]).all()

assert y_train.nunique() == 2

assert X_train.columns.is_unique

assert all(
    pd.api.types.is_numeric_dtype(X_train[col])
    for col in X_train.columns
)

print("\n" + "=" * 60)
print("RANDOM FOREST FEATURE SELECTION")
print("=" * 60)

print("\nTraining predictors:", X_train.shape)

print("Training labels:", y_train.shape)

print(
    "Missing training values:",
    X_train.isna().sum().sum()
)

print("\nTraining class distribution:")

for label, name in [(0, "Healthy"), (1, "Injured")]:

    count = (y_train == label).sum()

    print(
        f"{name}: {count} "
        f"({count / len(y_train):.2%})"
    )

print("\nTesting dataset is not loaded.")


# ==========================================================
# 3. LOAD OPTIMIZED HYPERPARAMETERS
# ==========================================================

with open(
    OPTIMIZED_DIR / "best_hyperparameters.json",
    "r"
) as file:

    optimized_params = json.load(file)

# Fixed parameters shared by all experiments.

optimized_params.update({

    "bootstrap": True,

    "random_state": RANDOM_STATE,

    "n_jobs": 1

})

print("\n" + "=" * 60)
print("OPTIMIZED RANDOM FOREST HYPERPARAMETERS")
print("=" * 60)

for parameter, value in optimized_params.items():

    print(f"{parameter}: {value}")


# ==========================================================
# 4. CUSTOM DUPLICATE FEATURE REMOVAL
# ==========================================================

class DuplicateFeatureRemover(
    BaseEstimator,
    TransformerMixin
):
    """
    Remove feature columns that are exactly
    identical to previously retained columns.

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
# 5. CREATE FEATURE SELECTION PIPELINE
# ==========================================================

def create_pipeline(n_features):
    """
    Construct a Random Forest pipeline.

    Parameters
    ----------
    n_features : int or None

        Number of features retained after
        model-based feature selection.

        None retains all nonconstant,
        nonduplicate features.
    """

    steps = [

        (
            "imputer",
            SimpleImputer(
                strategy="median",
                keep_empty_features=True
            )
        ),

        (
            "variance",
            VarianceThreshold(
                threshold=0.0
            )
        ),

        (
            "duplicates",
            DuplicateFeatureRemover()
        )

    ]

    if n_features is not None:

        # Random Forest used to rank features.
        selector_rf = RandomForestClassifier(
            **optimized_params
        )

        feature_selector = SelectFromModel(

            estimator=selector_rf,

            # Retain the top K features regardless
            # of their absolute importance values.
            threshold=-np.inf,

            max_features=n_features

        )

        steps.append(

            (
                "feature_selection",
                feature_selector
            )

        )

    else:

        # No supervised feature selection.
        steps.append(

            (
                "feature_selection",
                "passthrough"
            )

        )

    # Independent Random Forest used for final
    # classification on the selected features.

    classifier = RandomForestClassifier(
        **optimized_params
    )

    steps.append(

        (
            "classifier",
            classifier
        )

    )

    return Pipeline(steps)


# ==========================================================
# 6. FUNCTION TO EXTRACT SELECTED FEATURE NAMES
# ==========================================================

def get_selected_features(
    fitted_pipeline,
    original_columns
):
    """
    Recover the original feature names retained
    after each preprocessing stage.
    """

    original_features = np.array(
        original_columns
    )

    variance_mask = fitted_pipeline.named_steps[
        "variance"
    ].get_support()

    features_after_variance = original_features[
        variance_mask
    ]

    duplicate_mask = fitted_pipeline.named_steps[
        "duplicates"
    ].get_support()

    features_after_duplicates = (
        features_after_variance[duplicate_mask]
    )

    selector = fitted_pipeline.named_steps[
        "feature_selection"
    ]

    if isinstance(selector, str):

        final_features = features_after_duplicates

    else:

        selection_mask = selector.get_support()

        final_features = features_after_duplicates[
            selection_mask
        ]

    return final_features


# ==========================================================
# 7. DEFINE CROSS-VALIDATION AND METRICS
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

print("\n" + "=" * 60)
print("FEATURE SELECTION EXPERIMENTS")
print("=" * 60)

print("Feature counts:", FEATURE_COUNTS)

print("Cross-validation folds:", N_FOLDS)

print("Primary metric:", PRIMARY_METRIC)

print(
    "Total pipeline evaluations:",
    len(FEATURE_COUNTS) * N_FOLDS
)


# ==========================================================
# 8. RUN FEATURE SELECTION EXPERIMENTS
# ==========================================================

experiment_results = []

fold_results = []

selected_feature_records = []

experiment_start = time.perf_counter()

for n_features in FEATURE_COUNTS:

    if n_features is None:

        experiment_name = "All Features"

    else:

        experiment_name = f"Top {n_features}"

    print("\n" + "=" * 60)

    print(f"EXPERIMENT: {experiment_name}")

    print("=" * 60)

    pipeline = create_pipeline(n_features)

    start_time = time.perf_counter()

    cv_results = cross_validate(

        pipeline,

        X_train,

        y_train,

        cv=cv,

        scoring=scoring,

        return_train_score=True,

        # Retain fitted fold pipelines so that
        # selected features can be inspected.
        return_estimator=True,

        n_jobs=-1,

        error_score="raise"

    )

    elapsed_time = time.perf_counter() - start_time

    # ------------------------------------------------------
    # 8.1 Inspect features selected in each fold
    # ------------------------------------------------------

    fold_feature_counts = []

    for fold_index, estimator in enumerate(
        cv_results["estimator"],
        start=1
    ):

        selected_features = get_selected_features(

            estimator,

            X_train.columns

        )

        fold_feature_counts.append(
            len(selected_features)
        )

        for feature in selected_features:

            selected_feature_records.append({

                "experiment": experiment_name,

                "fold": fold_index,

                "feature": feature

            })

    print(
        "\nFeatures retained in each fold:",
        fold_feature_counts
    )

    # ------------------------------------------------------
    # 8.2 Calculate mean cross-validation metrics
    # ------------------------------------------------------

    experiment_summary = {

        "experiment": experiment_name,

        "requested_features": n_features,

        "retained_features_mean":
            np.mean(fold_feature_counts),

        "retained_features_min":
            np.min(fold_feature_counts),

        "retained_features_max":
            np.max(fold_feature_counts),

        "time_seconds": elapsed_time

    }

    for metric in scoring:

        train_scores = cv_results[
            f"train_{metric}"
        ]

        validation_scores = cv_results[
            f"test_{metric}"
        ]

        train_mean = np.mean(train_scores)

        validation_mean = np.mean(
            validation_scores
        )

        validation_std = np.std(
            validation_scores
        )

        gap = train_mean - validation_mean

        experiment_summary[
            f"train_{metric}"
        ] = train_mean

        experiment_summary[
            f"validation_{metric}"
        ] = validation_mean

        experiment_summary[
            f"std_{metric}"
        ] = validation_std

        experiment_summary[
            f"gap_{metric}"
        ] = gap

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

    experiment_results.append(
        experiment_summary
    )

    # ------------------------------------------------------
    # 8.3 Save individual fold performance
    # ------------------------------------------------------

    for fold_index in range(N_FOLDS):

        fold_summary = {

            "experiment": experiment_name,

            "fold": fold_index + 1,

            "retained_features":
                fold_feature_counts[fold_index],

            "fit_time":
                cv_results["fit_time"][fold_index],

            "score_time":
                cv_results["score_time"][fold_index]

        }

        for metric in scoring:

            fold_summary[
                f"train_{metric}"
            ] = cv_results[
                f"train_{metric}"
            ][fold_index]

            fold_summary[
                f"validation_{metric}"
            ] = cv_results[
                f"test_{metric}"
            ][fold_index]

        fold_results.append(
            fold_summary
        )

    print(
        f"\nExperiment time: "
        f"{elapsed_time:.2f} seconds"
    )


total_experiment_time = (
    time.perf_counter() - experiment_start
)


# ==========================================================
# 9. SAVE CROSS-VALIDATION RESULTS
# ==========================================================

results_df = pd.DataFrame(
    experiment_results
)

results_df.to_csv(

    RESULTS_DIR / "feature_selection_results.csv",

    index=False

)

fold_results_df = pd.DataFrame(
    fold_results
)

fold_results_df.to_csv(

    RESULTS_DIR / "feature_selection_folds.csv",

    index=False

)

selected_features_df = pd.DataFrame(
    selected_feature_records
)

selected_features_df.to_csv(

    RESULTS_DIR / "selected_features_by_fold.csv",

    index=False

)


# ==========================================================
# 10. RANK FEATURE SELECTION CONFIGURATIONS
# ==========================================================

ranked_results = results_df.sort_values(

    by="validation_balanced_accuracy",

    ascending=False

).reset_index(drop=True)

ranked_results.insert(

    0,

    "rank",

    np.arange(1, len(ranked_results) + 1)

)

ranked_results.to_csv(

    RESULTS_DIR / "ranked_configurations.csv",

    index=False

)

print("\n" + "=" * 60)
print("FEATURE SELECTION CONFIGURATION RANKING")
print("=" * 60)

display_columns = [

    "rank",

    "experiment",

    "retained_features_mean",

    "train_balanced_accuracy",

    "validation_balanced_accuracy",

    "std_balanced_accuracy",

    "validation_roc_auc",

    "gap_balanced_accuracy"

]

print(

    ranked_results[
        display_columns
    ].round(4).to_string(index=False)

)


# ==========================================================
# 11. IDENTIFY BEST FEATURE CONFIGURATION
# ==========================================================

best_result = ranked_results.iloc[0]

best_experiment = best_result["experiment"]

if pd.isna(best_result["requested_features"]):

    best_n_features = None

else:

    best_n_features = int(
        best_result["requested_features"]
    )

print("\n" + "=" * 60)
print("BEST FEATURE SELECTION CONFIGURATION")
print("=" * 60)

print(
    "Best experiment:",
    best_experiment
)

print(
    "Mean retained features:",
    best_result["retained_features_mean"]
)

print(
    f"Validation accuracy: "
    f"{best_result['validation_accuracy']:.4f}"
)

print(
    f"Validation balanced accuracy: "
    f"{best_result['validation_balanced_accuracy']:.4f}"
)

print(
    f"Validation sensitivity: "
    f"{best_result['validation_recall']:.4f}"
)

print(
    f"Validation specificity: "
    f"{best_result['validation_specificity']:.4f}"
)

print(
    f"Validation F1-score: "
    f"{best_result['validation_f1']:.4f}"
)

print(
    f"Validation ROC-AUC: "
    f"{best_result['validation_roc_auc']:.4f}"
)

print(
    f"Balanced accuracy generalization gap: "
    f"{best_result['gap_balanced_accuracy']:.4f}"
)


# ==========================================================
# 12. COMPARE BASELINE, OPTIMIZED, AND SELECTED MODELS
# ==========================================================

baseline_summary = pd.read_csv(

    BASELINE_DIR / "cross_validation_results.csv"

).set_index("metric")

optimized_summary = pd.read_csv(

    OPTIMIZED_DIR / "optimized_cv_results.csv"

).set_index("metric")

comparison_records = []

for metric in scoring:

    # Specificity was not directly recorded in
    # the original baseline CV summary.
    if metric == "specificity":

        baseline_validation = (

            2 * baseline_summary.loc[
                "balanced_accuracy",
                "validation_mean"
            ]

            - baseline_summary.loc[
                "recall",
                "validation_mean"
            ]

        )

        baseline_training = (

            2 * baseline_summary.loc[
                "balanced_accuracy",
                "training_mean"
            ]

            - baseline_summary.loc[
                "recall",
                "training_mean"
            ]

        )

    else:

        baseline_validation = baseline_summary.loc[
            metric,
            "validation_mean"
        ]

        baseline_training = baseline_summary.loc[
            metric,
            "training_mean"
        ]

    optimized_validation = optimized_summary.loc[
        metric,
        "validation_mean"
    ]

    optimized_training = optimized_summary.loc[
        metric,
        "training_mean"
    ]

    selected_validation = best_result[
        f"validation_{metric}"
    ]

    selected_training = best_result[
        f"train_{metric}"
    ]

    comparison_records.append({

        "metric": metric,

        "baseline_validation":
            baseline_validation,

        "optimized_validation":
            optimized_validation,

        "selected_validation":
            selected_validation,

        "improvement_vs_baseline":
            selected_validation
            - baseline_validation,

        "improvement_vs_optimized":
            selected_validation
            - optimized_validation,

        "baseline_gap":
            baseline_training
            - baseline_validation,

        "optimized_gap":
            optimized_training
            - optimized_validation,

        "selected_gap":
            selected_training
            - selected_validation

    })

comparison_df = pd.DataFrame(
    comparison_records
)

comparison_df.to_csv(

    RESULTS_DIR / "model_comparison.csv",

    index=False

)

print("\n" + "=" * 60)
print("BASELINE VS OPTIMIZED VS FEATURE SELECTION")
print("=" * 60)

print(

    comparison_df[[

        "metric",

        "baseline_validation",

        "optimized_validation",

        "selected_validation",

        "improvement_vs_optimized"

    ]].round(4).to_string(index=False)

)


# ==========================================================
# 13. ANALYZE FEATURE SELECTION STABILITY
# ==========================================================

# Count how frequently each feature is selected
# across the five cross-validation folds.

feature_frequency = (

    selected_features_df

    .groupby([
        "experiment",
        "feature"
    ])

    .size()

    .reset_index(
        name="folds_selected"
    )

)

feature_frequency["selection_frequency"] = (

    feature_frequency["folds_selected"]
    / N_FOLDS

)

feature_frequency["selection_percentage"] = (

    feature_frequency["selection_frequency"]
    * 100

)

feature_frequency = feature_frequency.sort_values(

    by=[
        "experiment",
        "folds_selected",
        "feature"
    ],

    ascending=[
        True,
        False,
        True
    ]

)

feature_frequency.to_csv(

    RESULTS_DIR / "feature_selection_frequency.csv",

    index=False

)

best_feature_frequency = feature_frequency.loc[

    feature_frequency["experiment"]
    == best_experiment

].copy()

best_feature_frequency.to_csv(

    RESULTS_DIR / "best_configuration_feature_frequency.csv",

    index=False

)

stable_features = best_feature_frequency.loc[

    best_feature_frequency["folds_selected"]
    == N_FOLDS

]

print("\n" + "=" * 60)
print("FEATURE SELECTION STABILITY")
print("=" * 60)

print("Best experiment:", best_experiment)

print(
    "Unique features retained across folds:",
    len(best_feature_frequency)
)

print(
    "Features retained in all five folds:",
    len(stable_features)
)

if best_n_features is None:

    print(
        "\nAll available features were retained. "
        "Selection frequency represents "
        "preprocessing retention, not supervised "
        "feature selection stability."
    )

else:

    print("\nMost consistently selected features:")

    print(

        best_feature_frequency[[

            "feature",

            "folds_selected",

            "selection_percentage"

        ]].head(20).to_string(index=False)

    )


# ==========================================================
# 14. REFIT BEST CONFIGURATION ON ALL TRAINING DATA
# ==========================================================

print("\n" + "=" * 60)
print("REFITTING BEST FEATURE CONFIGURATION")
print("=" * 60)

best_pipeline = create_pipeline(
    best_n_features
)

start_time = time.perf_counter()

best_pipeline.fit(
    X_train,
    y_train
)

refit_time = time.perf_counter() - start_time

final_features = get_selected_features(

    best_pipeline,

    X_train.columns

)

print(
    "Final retained features:",
    len(final_features)
)

print(
    f"Final refit time: "
    f"{refit_time:.4f} seconds"
)

pd.DataFrame({

    "feature": final_features

}).to_csv(

    RESULTS_DIR / "final_selected_features.csv",

    index=False

)


# ==========================================================
# 15. FINAL FEATURE IMPORTANCE
# ==========================================================

trained_classifier = best_pipeline.named_steps[
    "classifier"
]

importance_df = pd.DataFrame({

    "feature": final_features,

    "importance":
        trained_classifier.feature_importances_

})

importance_df = importance_df.sort_values(

    "importance",

    ascending=False

).reset_index(drop=True)

importance_df = importance_df.merge(

    best_feature_frequency[[

        "feature",

        "folds_selected",

        "selection_percentage"

    ]],

    on="feature",

    how="left"

)

importance_df[[
    "folds_selected",
    "selection_percentage"
]] = importance_df[[
    "folds_selected",
    "selection_percentage"
]].fillna(0)

importance_df.to_csv(

    RESULTS_DIR / "final_feature_importance.csv",

    index=False

)

print("\n" + "=" * 60)
print("FINAL MODEL TOP BIOMECHANICAL FEATURES")
print("=" * 60)

print(

    importance_df.head(15).round(4).to_string(
        index=False
    )

)


# ==========================================================
# 16. SAVE BEST CONFIGURATION
# ==========================================================

best_configuration = {

    "experiment": best_experiment,

    "requested_features": best_n_features,

    "final_retained_features":
        int(len(final_features)),

    "feature_selection_method":
        (
            "none"
            if best_n_features is None
            else "SelectFromModel_RandomForest"
        ),

    "primary_metric": PRIMARY_METRIC,

    "validation_balanced_accuracy":
        float(
            best_result[
                "validation_balanced_accuracy"
            ]
        ),

    "validation_roc_auc":
        float(
            best_result[
                "validation_roc_auc"
            ]
        ),

    "classifier_hyperparameters":
        optimized_params,

    "random_state": RANDOM_STATE,

    "cross_validation_folds": N_FOLDS

}

with open(

    RESULTS_DIR / "best_feature_configuration.json",

    "w"

) as file:

    json.dump(

        best_configuration,

        file,

        indent=4

    )


# ==========================================================
# 17. PLOT VALIDATION PERFORMANCE VS FEATURE COUNT
# ==========================================================

plot_df = results_df.sort_values(
    "retained_features_mean"
)

plt.figure(figsize=(10, 6))

plt.errorbar(

    plot_df["retained_features_mean"],

    plot_df["validation_balanced_accuracy"],

    yerr=plot_df["std_balanced_accuracy"],

    marker="o",

    linewidth=2,

    capsize=5,

    label="Balanced accuracy"

)

plt.errorbar(

    plot_df["retained_features_mean"],

    plot_df["validation_roc_auc"],

    yerr=plot_df["std_roc_auc"],

    marker="s",

    linewidth=2,

    capsize=5,

    label="ROC-AUC"

)

plt.axhline(

    baseline_summary.loc[
        "balanced_accuracy",
        "validation_mean"
    ],

    linestyle="--",

    color="gray",

    label="Baseline balanced accuracy"

)

plt.axhline(

    0.5,

    linestyle=":",

    color="black",

    label="Chance-level reference"

)

plt.xlabel("Number of Retained Features")

plt.ylabel("Mean Validation Score")

plt.title(

    "Random Forest Performance "
    "vs Number of Features"

)

plt.xticks(
    plot_df["retained_features_mean"]
)

plt.legend()

plt.grid(alpha=0.3)

plt.tight_layout()

plt.savefig(

    RESULTS_DIR / "performance_vs_feature_count.png",

    dpi=300,

    bbox_inches="tight"

)

plt.close()


# ==========================================================
# 18. PLOT GENERALIZATION GAP VS FEATURE COUNT
# ==========================================================

plt.figure(figsize=(10, 6))

plt.plot(

    plot_df["retained_features_mean"],

    plot_df["train_balanced_accuracy"],

    marker="o",

    linewidth=2,

    label="Training balanced accuracy"

)

plt.plot(

    plot_df["retained_features_mean"],

    plot_df["validation_balanced_accuracy"],

    marker="s",

    linewidth=2,

    label="Validation balanced accuracy"

)

plt.fill_between(

    plot_df["retained_features_mean"],

    plot_df["validation_balanced_accuracy"],

    plot_df["train_balanced_accuracy"],

    alpha=0.15,

    label="Generalization gap"

)

plt.xlabel("Number of Retained Features")

plt.ylabel("Balanced Accuracy")

plt.title(

    "Effect of Feature Selection "
    "on Random Forest Generalization"

)

plt.xticks(
    plot_df["retained_features_mean"]
)

plt.ylim(0.4, 1.02)

plt.legend()

plt.grid(alpha=0.3)

plt.tight_layout()

plt.savefig(

    RESULTS_DIR / "generalization_vs_feature_count.png",

    dpi=300,

    bbox_inches="tight"

)

plt.close()


# ==========================================================
# 19. PLOT SENSITIVITY AND SPECIFICITY
# ==========================================================

plt.figure(figsize=(10, 6))

plt.plot(

    plot_df["retained_features_mean"],

    plot_df["validation_recall"],

    marker="o",

    linewidth=2,

    label="Sensitivity (Injured)"

)

plt.plot(

    plot_df["retained_features_mean"],

    plot_df["validation_specificity"],

    marker="s",

    linewidth=2,

    label="Specificity (Healthy)"

)

plt.plot(

    plot_df["retained_features_mean"],

    plot_df["validation_balanced_accuracy"],

    marker="^",

    linestyle="--",

    linewidth=2,

    label="Balanced accuracy"

)

plt.xlabel("Number of Retained Features")

plt.ylabel("Mean Validation Score")

plt.title(

    "Effect of Feature Selection "
    "on Class-Specific Performance"

)

plt.xticks(
    plot_df["retained_features_mean"]
)

plt.ylim(0, 1.02)

plt.legend()

plt.grid(alpha=0.3)

plt.tight_layout()

plt.savefig(

    RESULTS_DIR / "sensitivity_specificity.png",

    dpi=300,

    bbox_inches="tight"

)

plt.close()


# ==========================================================
# 20. PLOT ALL CONFIGURATION METRICS
# ==========================================================

metric_columns = [

    "validation_accuracy",

    "validation_balanced_accuracy",

    "validation_precision",

    "validation_recall",

    "validation_specificity",

    "validation_f1",

    "validation_roc_auc"

]

metric_plot = results_df.set_index(
    "experiment"
)[metric_columns]

metric_plot.columns = [

    "Accuracy",

    "Balanced Accuracy",

    "Precision",

    "Sensitivity",

    "Specificity",

    "F1-score",

    "ROC-AUC"

]

ax = metric_plot.plot(

    kind="bar",

    figsize=(13, 7),

    width=0.85

)

ax.set_title(

    "Random Forest Feature Selection "
    "Cross-Validation Performance"

)

ax.set_xlabel("Feature Selection Configuration")

ax.set_ylabel("Mean Validation Score")

ax.set_ylim(0, 1.05)

plt.xticks(
    rotation=0
)

plt.legend(

    loc="upper center",

    bbox_to_anchor=(0.5, -0.12),

    ncol=4

)

plt.tight_layout()

plt.savefig(

    RESULTS_DIR / "all_configuration_metrics.png",

    dpi=300,

    bbox_inches="tight"

)

plt.close()


# ==========================================================
# 21. PLOT BASELINE VS OPTIMIZED VS SELECTED MODEL
# ==========================================================

comparison_plot = comparison_df.set_index(
    "metric"
)[[

    "baseline_validation",

    "optimized_validation",

    "selected_validation"

]]

comparison_plot.columns = [

    "Baseline RF",

    "Optimized RF",

    f"Best Configuration ({best_experiment})"

]

ax = comparison_plot.plot(

    kind="bar",

    figsize=(12, 7),

    width=0.8

)

ax.set_title(

    "Random Forest Experimental Progression\n"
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

        fontsize=7

    )

plt.legend()

plt.tight_layout()

plt.savefig(

    RESULTS_DIR / "model_comparison.png",

    dpi=300,

    bbox_inches="tight"

)

plt.close()


# ==========================================================
# 22. PLOT GENERALIZATION GAP COMPARISON
# ==========================================================

gap_plot = comparison_df.set_index(
    "metric"
)[[

    "baseline_gap",

    "optimized_gap",

    "selected_gap"

]]

gap_plot.columns = [

    "Baseline RF",

    "Optimized RF",

    f"Best Configuration ({best_experiment})"

]

ax = gap_plot.plot(

    kind="bar",

    figsize=(12, 7),

    width=0.8

)

ax.set_title(

    "Random Forest Generalization Gap Comparison"

)

ax.set_ylabel(
    "Training Score Minus Validation Score"
)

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

plt.legend()

plt.tight_layout()

plt.savefig(

    RESULTS_DIR / "generalization_gap_comparison.png",

    dpi=300,

    bbox_inches="tight"

)

plt.close()


# ==========================================================
# 23. PLOT FEATURE SELECTION STABILITY
# ==========================================================

# Stability is meaningful only when supervised
# feature selection was actually performed.

if best_n_features is not None:

    stability_plot = (

        best_feature_frequency

        .head(20)

        .sort_values(
            "selection_percentage",
            ascending=True
        )

    )

    plt.figure(figsize=(10, 8))

    plt.barh(

        stability_plot["feature"],

        stability_plot["selection_percentage"]

    )

    plt.xlabel("Cross-Validation Selection Frequency (%)")

    plt.ylabel("Biomechanical Feature")

    plt.title(

        f"Feature Selection Stability: "
        f"{best_experiment}"

    )

    plt.xlim(0, 105)

    plt.xticks(
        [0, 20, 40, 60, 80, 100]
    )

    plt.tight_layout()

    plt.savefig(

        RESULTS_DIR / "feature_selection_stability.png",

        dpi=300,

        bbox_inches="tight"

    )

    plt.close()


# ==========================================================
# 24. PLOT FINAL FEATURE IMPORTANCE
# ==========================================================

top_features = importance_df.head(15)

plt.figure(figsize=(10, 8))

plt.barh(

    top_features["feature"],

    top_features["importance"]

)

plt.gca().invert_yaxis()

plt.xlabel("Mean Decrease in Impurity")

plt.ylabel("Biomechanical Feature")

plt.title(

    f"Random Forest Feature Importance: "
    f"{best_experiment}"

)

plt.tight_layout()

plt.savefig(

    RESULTS_DIR / "final_feature_importance.png",

    dpi=300,

    bbox_inches="tight"

)

plt.close()


# ==========================================================
# 25. SAVE COMPUTATIONAL PERFORMANCE
# ==========================================================

pd.DataFrame([{

    "configurations_evaluated":
        len(FEATURE_COUNTS),

    "cross_validation_folds":
        N_FOLDS,

    "cross_validation_pipeline_fits":
        len(FEATURE_COUNTS) * N_FOLDS,

    "total_experiment_time_seconds":
        total_experiment_time,

    "final_refit_time_seconds":
        refit_time

}]).to_csv(

    RESULTS_DIR / "computational_performance.csv",

    index=False

)


# ==========================================================
# 26. FINAL SUMMARY
# ==========================================================

baseline_balanced_accuracy = baseline_summary.loc[

    "balanced_accuracy",

    "validation_mean"

]

optimized_balanced_accuracy = optimized_summary.loc[

    "balanced_accuracy",

    "validation_mean"

]

selected_balanced_accuracy = best_result[
    "validation_balanced_accuracy"
]

print("\n" + "=" * 60)
print("RANDOM FOREST FEATURE SELECTION COMPLETE")
print("=" * 60)

print(
    f"\nBaseline validation balanced accuracy: "
    f"{baseline_balanced_accuracy:.4f}"
)

print(
    f"Optimized validation balanced accuracy: "
    f"{optimized_balanced_accuracy:.4f}"
)

print(
    f"Best feature configuration balanced accuracy: "
    f"{selected_balanced_accuracy:.4f}"
)

print(
    f"\nImprovement over baseline: "
    f"{(selected_balanced_accuracy - baseline_balanced_accuracy) * 100:+.2f} "
    f"percentage points"
)

print(
    f"Improvement over optimized model: "
    f"{(selected_balanced_accuracy - optimized_balanced_accuracy) * 100:+.2f} "
    f"percentage points"
)

print(
    f"\nBest feature configuration: "
    f"{best_experiment}"
)

print(
    f"Final retained features: "
    f"{len(final_features)}"
)

print(
    f"Validation ROC-AUC: "
    f"{best_result['validation_roc_auc']:.4f}"
)

print(
    f"Validation sensitivity: "
    f"{best_result['validation_recall']:.4f}"
)

print(
    f"Validation specificity: "
    f"{best_result['validation_specificity']:.4f}"
)

print(
    f"Balanced accuracy generalization gap: "
    f"{best_result['gap_balanced_accuracy']:.4f}"
)

print(
    f"\nTotal experiment time: "
    f"{total_experiment_time:.2f} seconds"
)

print(
    f"\nResults saved to:\n{RESULTS_DIR}"
)

print("\nTesting dataset has not been evaluated.")

print(

    "Review feature selection results before "
    "proceeding to classification threshold "
    "optimization."

)
