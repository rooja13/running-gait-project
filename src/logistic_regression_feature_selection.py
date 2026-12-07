
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import (
    VarianceThreshold,
    SelectFromModel
)
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score
)


# ============================================================
# 1. CONFIGURATION
# ============================================================

RANDOM_STATE = 42
N_SPLITS = 5

FEATURE_COUNTS = [10, 20, 30, 40, 50, None]

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data" / "processed"

BASELINE_DIR = (
    PROJECT_ROOT / "results" / "logistic_regression"
)

OPTIMIZED_DIR = (
    PROJECT_ROOT / "results" / "logistic_regression_optimized"
)

RESULTS_DIR = (
    PROJECT_ROOT
    / "results"
    / "logistic_regression_feature_selection"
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
print("LOGISTIC REGRESSION FEATURE SELECTION")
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
# 4. LOAD OPTIMIZED HYPERPARAMETERS
# ============================================================

with open(
    OPTIMIZED_DIR / "best_hyperparameters.json",
    "r"
) as file:

    optimized_params = json.load(file)

# JSON converts integer dictionary keys into strings.
# Restore integer class labels if custom weights were selected.

if isinstance(
    optimized_params.get("class_weight"), dict
):

    optimized_params["class_weight"] = {
        int(key): value
        for key, value in
        optimized_params["class_weight"].items()
    }

optimized_params.update({
    "solver": "saga",
    "max_iter": 10000,
    "random_state": RANDOM_STATE,
    "tol": 1e-4
})

print("\nOptimized Logistic Regression parameters:")

for parameter, value in optimized_params.items():

    print(f"{parameter}: {value}")


# ============================================================
# 5. CREATE CLASSIFICATION PIPELINE
# ============================================================

def create_pipeline(n_features=None):

    if n_features is None:

        selector = "passthrough"

    else:

        selector = SelectFromModel(
            estimator=LogisticRegression(
                **optimized_params
            ),
            threshold=-np.inf,
            max_features=n_features
        )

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
            "feature_selection",
            selector
        ),
        (
            "classifier",
            LogisticRegression(
                **optimized_params
            )
        )
    ])

    return pipeline


# ============================================================
# 6. EXTRACT RETAINED FEATURE NAMES
# ============================================================

def get_selected_features(model):

    constant_mask = model.named_steps[
        "constant_removal"
    ].get_support()

    nonconstant_features = feature_names[
        constant_mask
    ]

    duplicate_mask = model.named_steps[
        "duplicate_removal"
    ].get_support()

    retained_features = nonconstant_features[
        duplicate_mask
    ]

    selector = model.named_steps[
        "feature_selection"
    ]

    if isinstance(selector, str):

        return retained_features

    selection_mask = selector.get_support()

    return retained_features[selection_mask]


# ============================================================
# 7. EVALUATION METRICS
# ============================================================

def calculate_metrics(y_true, probabilities):

    predictions = (
        probabilities > 0.5
    ).astype(int)

    return {
        "accuracy": accuracy_score(
            y_true, predictions
        ),
        "balanced_accuracy": balanced_accuracy_score(
            y_true, predictions
        ),
        "precision": precision_score(
            y_true,
            predictions,
            zero_division=0
        ),
        "sensitivity": recall_score(
            y_true,
            predictions,
            pos_label=1,
            zero_division=0
        ),
        "specificity": recall_score(
            y_true,
            predictions,
            pos_label=0,
            zero_division=0
        ),
        "f1": f1_score(
            y_true,
            predictions,
            zero_division=0
        ),
        "roc_auc": roc_auc_score(
            y_true, probabilities
        ),
        "average_precision": average_precision_score(
            y_true, probabilities
        )
    }


METRICS = [
    "accuracy",
    "balanced_accuracy",
    "precision",
    "sensitivity",
    "specificity",
    "f1",
    "roc_auc",
    "average_precision"
]


# ============================================================
# 8. CROSS-VALIDATION CONFIGURATION
# ============================================================

cv = StratifiedKFold(
    n_splits=N_SPLITS,
    shuffle=True,
    random_state=RANDOM_STATE
)

# Store identical folds for every experiment.

cv_splits = list(
    cv.split(X_train, y_train)
)

experiment_results = []
fold_results = []
selected_features_by_fold = []

print("\nFeature selection experiments:")

for count in FEATURE_COUNTS:

    if count is None:
        print("All retained features")
    else:
        print(f"Top {count} features")

print(
    f"\nTotal cross-validation pipelines: "
    f"{len(FEATURE_COUNTS) * N_SPLITS}"
)


# ============================================================
# 9. RUN FEATURE SELECTION EXPERIMENTS
# ============================================================

for n_features in FEATURE_COUNTS:

    experiment_start = time.perf_counter()

    experiment_name = (
        "All Features"
        if n_features is None
        else f"Top {n_features}"
    )

    print("\n" + "-" * 70)
    print(f"EXPERIMENT: {experiment_name}")
    print("-" * 70)

    current_fold_results = []

    for fold, (
        train_indices,
        validation_indices
    ) in enumerate(cv_splits, start=1):

        X_fold_train = X_train.iloc[
            train_indices
        ]

        y_fold_train = y_train.iloc[
            train_indices
        ]

        X_fold_validation = X_train.iloc[
            validation_indices
        ]

        y_fold_validation = y_train.iloc[
            validation_indices
        ]

        model = create_pipeline(n_features)

        fit_start = time.perf_counter()

        model.fit(
            X_fold_train,
            y_fold_train
        )

        fit_time = (
            time.perf_counter() - fit_start
        )

        train_probabilities = model.predict_proba(
            X_fold_train
        )[:, 1]

        validation_probabilities = model.predict_proba(
            X_fold_validation
        )[:, 1]

        training_metrics = calculate_metrics(
            y_fold_train,
            train_probabilities
        )

        validation_metrics = calculate_metrics(
            y_fold_validation,
            validation_probabilities
        )

        selected_features = get_selected_features(
            model
        )

        classifier = model.named_steps[
            "classifier"
        ]

        coefficients = classifier.coef_[0]

        fold_row = {
            "experiment": experiment_name,
            "fold": fold,
            "retained_features": len(
                selected_features
            ),
            "fit_time_seconds": fit_time,
            "solver_iterations": int(
                classifier.n_iter_[0]
            )
        }

        for metric in METRICS:

            fold_row[f"train_{metric}"] = (
                training_metrics[metric]
            )

            fold_row[f"validation_{metric}"] = (
                validation_metrics[metric]
            )

        fold_results.append(fold_row)

        current_fold_results.append(
            fold_row
        )

        # Record features and their coefficients
        # for this independently trained fold.

        for feature, coefficient in zip(
            selected_features,
            coefficients
        ):

            selected_features_by_fold.append({
                "experiment": experiment_name,
                "fold": fold,
                "feature": feature,
                "coefficient": coefficient,
                "absolute_coefficient": abs(
                    coefficient
                )
            })

        print(
            f"Fold {fold}: "
            f"Features={len(selected_features)}, "
            f"Train BA="
            f"{training_metrics['balanced_accuracy']:.4f}, "
            f"Validation BA="
            f"{validation_metrics['balanced_accuracy']:.4f}, "
            f"AUC="
            f"{validation_metrics['roc_auc']:.4f}"
        )

    fold_df = pd.DataFrame(
        current_fold_results
    )

    experiment_time = (
        time.perf_counter() - experiment_start
    )

    summary = {
        "experiment": experiment_name,
        "requested_features": (
            "all"
            if n_features is None
            else n_features
        ),
        "retained_features_mean": (
            fold_df["retained_features"].mean()
        ),
        "retained_features_min": (
            fold_df["retained_features"].min()
        ),
        "retained_features_max": (
            fold_df["retained_features"].max()
        ),
        "time_seconds": experiment_time
    }

    for metric in METRICS:

        train_mean = fold_df[
            f"train_{metric}"
        ].mean()

        validation_mean = fold_df[
            f"validation_{metric}"
        ].mean()

        validation_std = fold_df[
            f"validation_{metric}"
        ].std(ddof=0)

        summary[f"train_{metric}"] = (
            train_mean
        )

        summary[f"validation_{metric}"] = (
            validation_mean
        )

        summary[f"std_{metric}"] = (
            validation_std
        )

        summary[f"gap_{metric}"] = (
            train_mean - validation_mean
        )

    experiment_results.append(summary)

    print(
        "\nMean validation balanced accuracy: "
        f"{summary['validation_balanced_accuracy']:.4f}"
    )

    print(
        "Mean validation ROC-AUC: "
        f"{summary['validation_roc_auc']:.4f}"
    )

    print(
        "Balanced accuracy generalization gap: "
        f"{summary['gap_balanced_accuracy']:.4f}"
    )

    print(
        f"Experiment time: "
        f"{experiment_time:.2f} seconds"
    )


# ============================================================
# 10. SAVE EXPERIMENT RESULTS
# ============================================================

results_df = pd.DataFrame(
    experiment_results
)

fold_results_df = pd.DataFrame(
    fold_results
)

selected_features_df = pd.DataFrame(
    selected_features_by_fold
)

results_df.to_csv(
    RESULTS_DIR / "feature_selection_results.csv",
    index=False
)

fold_results_df.to_csv(
    RESULTS_DIR / "feature_selection_folds.csv",
    index=False
)

selected_features_df.to_csv(
    RESULTS_DIR / "selected_features_by_fold.csv",
    index=False
)

display_columns = [
    "experiment",
    "retained_features_mean",
    "train_balanced_accuracy",
    "validation_balanced_accuracy",
    "std_balanced_accuracy",
    "validation_roc_auc",
    "gap_balanced_accuracy"
]

print("\n" + "=" * 70)
print("FEATURE SELECTION RESULTS")
print("=" * 70)

print(
    results_df[display_columns]
    .round(4)
    .to_string(index=False)
)


# ============================================================
# 11. RANK FEATURE CONFIGURATIONS
# ============================================================

# Primary criterion: highest validation balanced accuracy.
# Tie-breaker: fewer retained features.

ranked_results = results_df.sort_values(
    [
        "validation_balanced_accuracy",
        "retained_features_mean"
    ],
    ascending=[False, True]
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

best_result = ranked_results.iloc[0]

best_experiment = best_result["experiment"]

best_feature_count = (
    None
    if best_experiment == "All Features"
    else int(best_result["requested_features"])
)

print("\n" + "=" * 70)
print("RANKED FEATURE CONFIGURATIONS")
print("=" * 70)

print(
    ranked_results[
        ["rank"] + display_columns
    ].round(4).to_string(index=False)
)

print("\nBest configuration:")
print(f"Experiment: {best_experiment}")

print(
    "Retained features: "
    f"{best_result['retained_features_mean']:.0f}"
)

print(
    "Validation balanced accuracy: "
    f"{best_result['validation_balanced_accuracy']:.4f}"
)

print(
    "Validation ROC-AUC: "
    f"{best_result['validation_roc_auc']:.4f}"
)


# ============================================================
# 12. FEATURE SELECTION FREQUENCY
# ============================================================

frequency_df = (
    selected_features_df
    .groupby(
        ["experiment", "feature"]
    )["fold"]
    .nunique()
    .reset_index(name="folds_selected")
)

frequency_df["selection_frequency"] = (
    frequency_df["folds_selected"]
    / N_SPLITS
)

frequency_df["selection_percentage"] = (
    frequency_df["selection_frequency"]
    * 100
)

frequency_df = frequency_df.sort_values(
    [
        "experiment",
        "folds_selected",
        "feature"
    ],
    ascending=[True, False, True]
)

frequency_df.to_csv(
    RESULTS_DIR / "feature_selection_frequency.csv",
    index=False
)

best_frequency = frequency_df[
    frequency_df["experiment"]
    == best_experiment
].copy()

best_frequency.to_csv(
    RESULTS_DIR
    / "best_configuration_feature_frequency.csv",
    index=False
)

# Examine the strongest reduced-feature configuration
# even if the all-feature model wins.

reduced_results = ranked_results[
    ranked_results["experiment"]
    != "All Features"
]

best_reduced = reduced_results.iloc[0]

best_reduced_experiment = (
    best_reduced["experiment"]
)

reduced_frequency = frequency_df[
    frequency_df["experiment"]
    == best_reduced_experiment
].copy()

reduced_frequency.to_csv(
    RESULTS_DIR
    / "best_reduced_configuration_feature_frequency.csv",
    index=False
)

print("\n" + "=" * 70)
print("BEST REDUCED-FEATURE CONFIGURATION")
print("=" * 70)

print(f"Experiment: {best_reduced_experiment}")

print(
    "Validation balanced accuracy: "
    f"{best_reduced['validation_balanced_accuracy']:.4f}"
)

print(
    "Validation ROC-AUC: "
    f"{best_reduced['validation_roc_auc']:.4f}"
)

print("\nMost consistently selected features:")

print(
    reduced_frequency[
        [
            "feature",
            "folds_selected",
            "selection_percentage"
        ]
    ].head(20).to_string(index=False)
)

print(
    "\nUnique features selected across folds: "
    f"{len(reduced_frequency)}"
)

print(
    "Features selected in all five folds: "
    f"{(reduced_frequency['folds_selected'] == 5).sum()}"
)

print(
    "Features selected in at least four folds: "
    f"{(reduced_frequency['folds_selected'] >= 4).sum()}"
)


# ============================================================
# 13. FIT BEST CONFIGURATION ON FULL TRAINING DATA
# ============================================================

final_model = create_pipeline(
    best_feature_count
)

final_fit_start = time.perf_counter()

final_model.fit(
    X_train,
    y_train
)

final_fit_time = (
    time.perf_counter() - final_fit_start
)

final_selected_features = get_selected_features(
    final_model
)

final_classifier = final_model.named_steps[
    "classifier"
]

final_coefficients = (
    final_classifier.coef_[0]
)

coefficient_df = pd.DataFrame({
    "feature": final_selected_features,
    "coefficient": final_coefficients,
    "absolute_coefficient": np.abs(
        final_coefficients
    ),
    "odds_ratio": np.exp(
        np.clip(final_coefficients, -700, 700)
    )
})

coefficient_df = coefficient_df.sort_values(
    "absolute_coefficient",
    ascending=False
).reset_index(drop=True)

coefficient_df.insert(
    0,
    "rank",
    np.arange(1, len(coefficient_df) + 1)
)

coefficient_df.to_csv(
    RESULTS_DIR / "final_feature_coefficients.csv",
    index=False
)

pd.DataFrame({
    "feature": final_selected_features
}).to_csv(
    RESULTS_DIR / "final_selected_features.csv",
    index=False
)

print("\n" + "=" * 70)
print("FINAL SELECTED FEATURES")
print("=" * 70)

print(
    "Features retained after fitting "
    "the full training dataset: "
    f"{len(final_selected_features)}"
)

print("\nTop 20 standardized coefficients:")

print(
    coefficient_df.head(20)
    .round(6)
    .to_string(index=False)
)


# ============================================================
# 14. SAVE BEST CONFIGURATION
# ============================================================

best_configuration = {
    "experiment": best_experiment,
    "requested_features": best_feature_count,
    "retained_features": int(
        len(final_selected_features)
    ),
    "validation_balanced_accuracy": float(
        best_result["validation_balanced_accuracy"]
    ),
    "validation_roc_auc": float(
        best_result["validation_roc_auc"]
    ),
    "validation_sensitivity": float(
        best_result["validation_sensitivity"]
    ),
    "validation_specificity": float(
        best_result["validation_specificity"]
    ),
    "generalization_gap": float(
        best_result["gap_balanced_accuracy"]
    ),
    "hyperparameters": optimized_params,
    "best_reduced_configuration": {
        "experiment": best_reduced_experiment,
        "requested_features": int(
            best_reduced["requested_features"]
        ),
        "validation_balanced_accuracy": float(
            best_reduced["validation_balanced_accuracy"]
        )
    }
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


# ============================================================
# 15. COMPARE BASELINE, OPTIMIZED, AND SELECTED MODELS
# ============================================================

comparison_rows = []

previous_models = [
    (
        "Baseline",
        BASELINE_DIR / "cross_validation_results.csv"
    ),
    (
        "Optimized",
        OPTIMIZED_DIR / "optimized_cv_results.csv"
    )
]

for model_name, file_path in previous_models:

    if not file_path.exists():

        print(f"Warning: Missing {file_path}")

        continue

    previous_results = pd.read_csv(
        file_path
    )

    previous_results["metric"] = (
        previous_results["metric"].replace({
            "recall": "sensitivity",
            "f1_score": "f1"
        })
    )

    previous_results = previous_results.set_index(
        "metric"
    )

    row = {
        "model": model_name,
        "retained_features": 79
    }

    for metric in METRICS:

        if metric not in previous_results.index:

            row[f"validation_{metric}"] = np.nan
            row[f"train_{metric}"] = np.nan
            row[f"gap_{metric}"] = np.nan

            continue

        train_mean = previous_results.loc[
            metric, "training_mean"
        ]

        validation_mean = previous_results.loc[
            metric, "validation_mean"
        ]

        row[f"train_{metric}"] = train_mean

        row[f"validation_{metric}"] = (
            validation_mean
        )

        row[f"gap_{metric}"] = (
            train_mean - validation_mean
        )

    comparison_rows.append(row)

for model_name, result in [
    (
        f"Best Reduced ({best_reduced_experiment})",
        best_reduced
    ),
    (
        f"Selected ({best_experiment})",
        best_result
    )
]:

    row = {
        "model": model_name,
        "retained_features": result[
            "retained_features_mean"
        ]
    }

    for metric in METRICS:

        row[f"train_{metric}"] = result[
            f"train_{metric}"
        ]

        row[f"validation_{metric}"] = result[
            f"validation_{metric}"
        ]

        row[f"gap_{metric}"] = result[
            f"gap_{metric}"
        ]

    comparison_rows.append(row)

comparison_df = pd.DataFrame(
    comparison_rows
)

comparison_df.to_csv(
    RESULTS_DIR / "model_comparison.csv",
    index=False
)

print("\n" + "=" * 70)
print("MODEL COMPARISON")
print("=" * 70)

print(
    comparison_df[
        [
            "model",
            "retained_features",
            "validation_accuracy",
            "validation_balanced_accuracy",
            "validation_sensitivity",
            "validation_specificity",
            "validation_roc_auc",
            "gap_balanced_accuracy"
        ]
    ].round(4).to_string(index=False)
)


# ============================================================
# 16. PERFORMANCE VS FEATURE COUNT
# ============================================================

plot_df = results_df.sort_values(
    "retained_features_mean"
).copy()

x = plot_df["retained_features_mean"]

fig, ax = plt.subplots(figsize=(9, 5))

ax.errorbar(
    x,
    plot_df["validation_balanced_accuracy"],
    yerr=plot_df["std_balanced_accuracy"],
    marker="o",
    linewidth=2,
    capsize=5,
    label="Balanced Accuracy"
)

ax.errorbar(
    x,
    plot_df["validation_roc_auc"],
    yerr=plot_df["std_roc_auc"],
    marker="s",
    linewidth=2,
    capsize=5,
    label="ROC-AUC"
)

ax.set_xticks(x)

ax.set_xlabel("Number of Retained Features")
ax.set_ylabel("Cross-Validation Performance")
ax.set_title("Classification Performance vs. Feature Count")

ax.legend()

fig.tight_layout()

fig.savefig(
    RESULTS_DIR / "performance_vs_feature_count.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)


# ============================================================
# 17. GENERALIZATION VS FEATURE COUNT
# ============================================================

fig, ax = plt.subplots(figsize=(9, 5))

ax.plot(
    x,
    plot_df["train_balanced_accuracy"],
    marker="o",
    linewidth=2,
    label="Training Balanced Accuracy"
)

ax.plot(
    x,
    plot_df["validation_balanced_accuracy"],
    marker="s",
    linewidth=2,
    label="Validation Balanced Accuracy"
)

ax.fill_between(
    x.to_numpy(),
    plot_df["train_balanced_accuracy"].to_numpy(),
    plot_df["validation_balanced_accuracy"].to_numpy(),
    alpha=0.15,
    label="Generalization Gap"
)

ax.set_xticks(x)

ax.set_xlabel("Number of Retained Features")
ax.set_ylabel("Balanced Accuracy")
ax.set_title("Generalization vs. Feature Count")

ax.legend()

fig.tight_layout()

fig.savefig(
    RESULTS_DIR / "generalization_vs_feature_count.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)


# ============================================================
# 18. SENSITIVITY AND SPECIFICITY
# ============================================================

fig, ax = plt.subplots(figsize=(9, 5))

ax.plot(
    x,
    plot_df["validation_sensitivity"],
    marker="o",
    linewidth=2,
    label="Sensitivity"
)

ax.plot(
    x,
    plot_df["validation_specificity"],
    marker="s",
    linewidth=2,
    label="Specificity"
)

ax.plot(
    x,
    plot_df["validation_balanced_accuracy"],
    marker="^",
    linewidth=2,
    linestyle="--",
    label="Balanced Accuracy"
)

ax.set_xticks(x)

ax.set_xlabel("Number of Retained Features")
ax.set_ylabel("Cross-Validation Performance")
ax.set_title("Sensitivity and Specificity vs. Feature Count")

ax.set_ylim(0, 1)

ax.legend()

fig.tight_layout()

fig.savefig(
    RESULTS_DIR / "sensitivity_specificity.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)


# ============================================================
# 19. ALL CONFIGURATION METRICS
# ============================================================

heatmap_columns = [
    "validation_accuracy",
    "validation_balanced_accuracy",
    "validation_precision",
    "validation_sensitivity",
    "validation_specificity",
    "validation_f1",
    "validation_roc_auc",
    "validation_average_precision"
]

heatmap_data = results_df.set_index(
    "experiment"
)[heatmap_columns]

heatmap_data.columns = [
    "Accuracy",
    "Balanced Accuracy",
    "Precision",
    "Sensitivity",
    "Specificity",
    "F1-score",
    "ROC-AUC",
    "Average Precision"
]

fig, ax = plt.subplots(figsize=(12, 5))

sns.heatmap(
    heatmap_data,
    annot=True,
    fmt=".3f",
    cmap="YlGnBu",
    vmin=0.0,
    vmax=1.0,
    ax=ax
)

ax.set_title(
    "Feature Selection Cross-Validation Performance"
)

ax.set_xlabel("")
ax.set_ylabel("Feature Configuration")

plt.xticks(rotation=35, ha="right")

fig.tight_layout()

fig.savefig(
    RESULTS_DIR / "all_configuration_metrics.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)


# ============================================================
# 20. MODEL COMPARISON
# ============================================================

comparison_metrics = [
    "validation_accuracy",
    "validation_balanced_accuracy",
    "validation_sensitivity",
    "validation_specificity",
    "validation_roc_auc"
]

comparison_labels = [
    "Accuracy",
    "Balanced Accuracy",
    "Sensitivity",
    "Specificity",
    "ROC-AUC"
]

fig, ax = plt.subplots(figsize=(12, 6))

positions = np.arange(
    len(comparison_metrics)
)

width = 0.8 / len(comparison_df)

for i, (_, row) in enumerate(
    comparison_df.iterrows()
):

    offset = (
        i - (len(comparison_df) - 1) / 2
    ) * width

    values = [
        row[metric]
        for metric in comparison_metrics
    ]

    ax.bar(
        positions + offset,
        values,
        width,
        label=row["model"]
    )

ax.set_xticks(positions)

ax.set_xticklabels(
    comparison_labels,
    rotation=20,
    ha="right"
)

ax.set_ylabel("Cross-Validation Performance")
ax.set_title("Logistic Regression Model Comparison")

ax.set_ylim(0, 1)

ax.legend()

fig.tight_layout()

fig.savefig(
    RESULTS_DIR / "model_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)


# ============================================================
# 21. GENERALIZATION GAP COMPARISON
# ============================================================

fig, ax = plt.subplots(figsize=(10, 5))

ax.bar(
    comparison_df["model"],
    comparison_df["gap_balanced_accuracy"]
)

ax.set_ylabel(
    "Training - Validation Balanced Accuracy"
)

ax.set_title("Generalization Gap Comparison")

ax.axhline(
    0,
    color="black",
    linewidth=0.8
)

plt.xticks(rotation=20, ha="right")

fig.tight_layout()

fig.savefig(
    RESULTS_DIR / "generalization_gap_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)


# ============================================================
# 22. FEATURE SELECTION FREQUENCY VISUALIZATION
# ============================================================

frequency_plot = (
    reduced_frequency
    .head(25)
    .sort_values("folds_selected")
)

fig, ax = plt.subplots(figsize=(10, 9))

ax.barh(
    frequency_plot["feature"],
    frequency_plot["selection_percentage"]
)

ax.set_xlabel("Selection Frequency Across CV Folds (%)")

ax.set_ylabel("Biomechanical Feature")

ax.set_title(
    f"Feature Selection Stability: "
    f"{best_reduced_experiment}"
)

ax.set_xlim(0, 105)

ax.set_xticks(
    [0, 20, 40, 60, 80, 100]
)

fig.tight_layout()

fig.savefig(
    RESULTS_DIR / "feature_selection_frequency.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)


# ============================================================
# 23. FINAL MODEL COEFFICIENT VISUALIZATION
# ============================================================

top_features = coefficient_df.head(20).copy()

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

ax.axvline(
    0,
    color="black",
    linewidth=1
)

ax.set_xlabel(
    "Standardized Logistic Regression Coefficient"
)

ax.set_ylabel("Biomechanical Feature")

ax.set_title(
    f"Top Model Coefficients: {best_experiment}"
)

from matplotlib.patches import Patch

ax.legend(handles=[
    Patch(
        color="firebrick",
        label="Positive Modeled Association"
    ),
    Patch(
        color="steelblue",
        label="Negative Modeled Association"
    )
])

fig.tight_layout()

fig.savefig(
    RESULTS_DIR / "final_feature_coefficients.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)


# ============================================================
# 24. COMPUTATIONAL PERFORMANCE
# ============================================================

total_time = (
    time.perf_counter() - total_start
)

computational_performance = pd.DataFrame([{
    "configurations_evaluated": len(
        FEATURE_COUNTS
    ),
    "cross_validation_folds": N_SPLITS,
    "total_cv_pipelines": (
        len(FEATURE_COUNTS) * N_SPLITS
    ),
    "total_experiment_seconds": (
        results_df["time_seconds"].sum()
    ),
    "final_model_fit_seconds": final_fit_time,
    "total_execution_seconds": total_time,
    "selected_features": len(
        final_selected_features
    ),
    "final_solver_iterations": int(
        final_classifier.n_iter_[0]
    )
}])

computational_performance.to_csv(
    RESULTS_DIR / "computational_performance.csv",
    index=False
)


# ============================================================
# 25. FINAL SUMMARY
# ============================================================

all_features_result = results_df[
    results_df["experiment"] == "All Features"
].iloc[0]

all_feature_count = (
    all_features_result["retained_features_mean"]
)

reduced_feature_count = (
    best_reduced["retained_features_mean"]
)

feature_reduction = (
    1 - reduced_feature_count / all_feature_count
) * 100

reduced_performance_difference = (
    best_reduced["validation_balanced_accuracy"]
    - all_features_result[
        "validation_balanced_accuracy"
    ]
) * 100

print("\n" + "=" * 70)
print("FEATURE SELECTION COMPLETE")
print("=" * 70)

print(
    f"Configurations evaluated: "
    f"{len(FEATURE_COUNTS)}"
)

print(
    f"Total CV pipelines: "
    f"{len(FEATURE_COUNTS) * N_SPLITS}"
)

print(f"\nSelected configuration: {best_experiment}")

print(
    f"Selected features: "
    f"{len(final_selected_features)}"
)

print(
    "Best validation balanced accuracy: "
    f"{best_result['validation_balanced_accuracy']:.4f}"
)

print(
    "Best validation ROC-AUC: "
    f"{best_result['validation_roc_auc']:.4f}"
)

print(
    f"\nBest reduced configuration: "
    f"{best_reduced_experiment}"
)

print(
    f"Feature reduction: "
    f"{feature_reduction:.2f}%"
)

print(
    "Balanced accuracy difference relative "
    "to all features: "
    f"{reduced_performance_difference:+.2f} pp"
)

print(
    f"\nTotal execution time: "
    f"{total_time:.2f} seconds"
)

print(f"\nResults saved to:\n{RESULTS_DIR}")

print(
    "\nNo testing data was accessed "
    "during feature selection."
)

print("=" * 70)
