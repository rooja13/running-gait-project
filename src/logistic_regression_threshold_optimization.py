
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
    average_precision_score,
    confusion_matrix,
    roc_curve
)


# ============================================================
# 1. CONFIGURATION
# ============================================================

RANDOM_STATE = 42
N_SPLITS = 5

DEFAULT_THRESHOLD = 0.50

THRESHOLDS = np.round(
    np.arange(0.10, 0.91, 0.01),
    2
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data" / "processed"

BASELINE_DIR = (
    PROJECT_ROOT / "results" / "logistic_regression"
)

OPTIMIZED_DIR = (
    PROJECT_ROOT
    / "results"
    / "logistic_regression_optimized"
)

FEATURE_SELECTION_DIR = (
    PROJECT_ROOT
    / "results"
    / "logistic_regression_feature_selection"
)

RESULTS_DIR = (
    PROJECT_ROOT
    / "results"
    / "logistic_regression_threshold_optimization"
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
            keep_indices,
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


# ============================================================
# 3. LOAD TRAINING DATA
# ============================================================

print("\n" + "=" * 70)
print("LOGISTIC REGRESSION THRESHOLD OPTIMIZATION")
print("=" * 70)

X_train = pd.read_csv(
    DATA_DIR / "X_train.csv"
)

y_train = pd.read_csv(
    DATA_DIR / "y_train.csv"
)["injury_label"].astype(int)

feature_names = np.asarray(
    X_train.columns
)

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
# 4. LOAD OPTIMIZED CONFIGURATION
# ============================================================

with open(
    OPTIMIZED_DIR / "best_hyperparameters.json",
    "r"
) as file:

    optimized_params = json.load(file)

if isinstance(
    optimized_params.get("class_weight"),
    dict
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

with open(
    FEATURE_SELECTION_DIR
    / "best_feature_configuration.json",
    "r"
) as file:

    feature_configuration = json.load(file)

best_reduced_count = int(
    feature_configuration[
        "best_reduced_configuration"
    ]["requested_features"]
)

MODEL_CONFIGURATIONS = {
    "All Features": None,
    f"Top {best_reduced_count}": best_reduced_count
}

print("\nOptimized Logistic Regression parameters:")

for parameter, value in optimized_params.items():

    print(f"{parameter}: {value}")

print("\nModel configurations:")

for model_name, count in MODEL_CONFIGURATIONS.items():

    print(f"{model_name}: {count or 'All'} features")

print("\nThreshold search:")

print(f"Minimum threshold: {THRESHOLDS.min():.2f}")
print(f"Maximum threshold: {THRESHOLDS.max():.2f}")
print("Threshold increment: 0.01")
print(f"Thresholds per model: {len(THRESHOLDS)}")

print(
    "Total model-threshold configurations: "
    f"{len(MODEL_CONFIGURATIONS) * len(THRESHOLDS)}"
)


# ============================================================
# 5. CREATE MODEL PIPELINE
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

    return Pipeline([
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


# ============================================================
# 6. EXTRACT SELECTED FEATURE NAMES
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

    return retained_features[
        selector.get_support()
    ]


# ============================================================
# 7. EVALUATION METRICS
# ============================================================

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


def calculate_metrics(
    y_true,
    probabilities,
    threshold,
    roc_auc=None,
    average_precision=None
):

    predictions = (
        probabilities > threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1]
    ).ravel()

    if roc_auc is None:

        roc_auc = roc_auc_score(
            y_true,
            probabilities
        )

    if average_precision is None:

        average_precision = average_precision_score(
            y_true,
            probabilities
        )

    return {
        "accuracy": accuracy_score(
            y_true,
            predictions
        ),
        "balanced_accuracy": balanced_accuracy_score(
            y_true,
            predictions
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
        "roc_auc": roc_auc,
        "average_precision": average_precision,
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp)
    }


# ============================================================
# 8. CROSS-VALIDATION CONFIGURATION
# ============================================================

cv = StratifiedKFold(
    n_splits=N_SPLITS,
    shuffle=True,
    random_state=RANDOM_STATE
)

cv_splits = list(
    cv.split(X_train, y_train)
)

threshold_fold_results = []

oof_prediction_rows = []

selected_feature_rows = []

execution_time_rows = []

print("\nStarting threshold optimization...")

print(
    "Total CV pipeline fits: "
    f"{len(MODEL_CONFIGURATIONS) * N_SPLITS}"
)


# ============================================================
# 9. GENERATE OUT-OF-FOLD PREDICTIONS
# ============================================================

for model_name, n_features in MODEL_CONFIGURATIONS.items():

    model_start = time.perf_counter()

    print("\n" + "-" * 70)
    print(f"MODEL: {model_name}")
    print("-" * 70)

    oof_probabilities = np.full(
        len(y_train),
        np.nan
    )

    oof_folds = np.zeros(
        len(y_train),
        dtype=int
    )

    fit_times = []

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

        model = create_pipeline(
            n_features
        )

        fit_start = time.perf_counter()

        model.fit(
            X_fold_train,
            y_fold_train
        )

        fit_time = (
            time.perf_counter() - fit_start
        )

        fit_times.append(fit_time)

        train_probabilities = model.predict_proba(
            X_fold_train
        )[:, 1]

        validation_probabilities = model.predict_proba(
            X_fold_validation
        )[:, 1]

        oof_probabilities[
            validation_indices
        ] = validation_probabilities

        oof_folds[
            validation_indices
        ] = fold

        selected_features = get_selected_features(
            model
        )

        for feature in selected_features:

            selected_feature_rows.append({
                "model": model_name,
                "fold": fold,
                "feature": feature
            })

        # ROC-AUC and average precision do not
        # depend on the classification threshold.

        train_auc = roc_auc_score(
            y_fold_train,
            train_probabilities
        )

        validation_auc = roc_auc_score(
            y_fold_validation,
            validation_probabilities
        )

        train_ap = average_precision_score(
            y_fold_train,
            train_probabilities
        )

        validation_ap = average_precision_score(
            y_fold_validation,
            validation_probabilities
        )

        default_metrics = calculate_metrics(
            y_fold_validation,
            validation_probabilities,
            DEFAULT_THRESHOLD,
            roc_auc=validation_auc,
            average_precision=validation_ap
        )

        print(
            f"Fold {fold}: "
            f"Features={len(selected_features)}, "
            f"Default BA="
            f"{default_metrics['balanced_accuracy']:.4f}, "
            f"AUC={validation_auc:.4f}, "
            f"Fit time={fit_time:.4f}s"
        )

        # Evaluate every threshold using the
        # same fitted model and probabilities.

        for threshold in THRESHOLDS:

            training_metrics = calculate_metrics(
                y_fold_train,
                train_probabilities,
                threshold,
                roc_auc=train_auc,
                average_precision=train_ap
            )

            validation_metrics = calculate_metrics(
                y_fold_validation,
                validation_probabilities,
                threshold,
                roc_auc=validation_auc,
                average_precision=validation_ap
            )

            row = {
                "model": model_name,
                "fold": fold,
                "threshold": float(threshold),
                "retained_features": len(
                    selected_features
                )
            }

            for metric, value in training_metrics.items():

                row[f"train_{metric}"] = value

            for metric, value in validation_metrics.items():

                row[f"validation_{metric}"] = value

            threshold_fold_results.append(row)

    # Every training participant must receive
    # exactly one out-of-fold prediction per model.

    assert not np.isnan(oof_probabilities).any()
    assert np.all(oof_folds > 0)

    for i in range(len(y_train)):

        oof_prediction_rows.append({
            "model": model_name,
            "training_row": i,
            "fold": int(oof_folds[i]),
            "actual_label": int(y_train.iloc[i]),
            "injured_probability": float(
                oof_probabilities[i]
            ),
            "healthy_probability": float(
                1 - oof_probabilities[i]
            )
        })

    model_time = (
        time.perf_counter() - model_start
    )

    execution_time_rows.append({
        "model": model_name,
        "cv_pipeline_fits": N_SPLITS,
        "total_fit_seconds": sum(fit_times),
        "mean_fit_seconds": np.mean(fit_times),
        "total_execution_seconds": model_time
    })

    print(
        f"\nModel execution time: "
        f"{model_time:.2f} seconds"
    )


# ============================================================
# 10. SAVE FOLD-LEVEL RESULTS
# ============================================================

fold_results_df = pd.DataFrame(
    threshold_fold_results
)

oof_df = pd.DataFrame(
    oof_prediction_rows
)

selected_features_df = pd.DataFrame(
    selected_feature_rows
)

fold_results_df.to_csv(
    RESULTS_DIR / "threshold_results_by_fold.csv",
    index=False
)

oof_df.to_csv(
    RESULTS_DIR / "out_of_fold_predictions.csv",
    index=False
)

selected_features_df.to_csv(
    RESULTS_DIR / "selected_features_by_fold.csv",
    index=False
)


# ============================================================
# 11. AGGREGATE THRESHOLD RESULTS
# ============================================================

summary_rows = []

for (
    model_name,
    threshold
), group in fold_results_df.groupby(
    ["model", "threshold"]
):

    row = {
        "model": model_name,
        "threshold": float(threshold),
        "retained_features_mean": group[
            "retained_features"
        ].mean()
    }

    for metric in METRICS:

        train_mean = group[
            f"train_{metric}"
        ].mean()

        validation_mean = group[
            f"validation_{metric}"
        ].mean()

        validation_std = group[
            f"validation_{metric}"
        ].std(ddof=0)

        row[f"train_{metric}"] = train_mean

        row[f"validation_{metric}"] = (
            validation_mean
        )

        row[f"std_{metric}"] = validation_std

        row[f"gap_{metric}"] = (
            train_mean - validation_mean
        )

    for outcome in [
        "true_negatives",
        "false_positives",
        "false_negatives",
        "true_positives"
    ]:

        row[f"validation_{outcome}"] = int(
            group[f"validation_{outcome}"].sum()
        )

    summary_rows.append(row)

threshold_results = pd.DataFrame(
    summary_rows
)

threshold_results.to_csv(
    RESULTS_DIR / "threshold_results.csv",
    index=False
)


# ============================================================
# 12. IDENTIFY BEST THRESHOLD FOR EACH MODEL
# ============================================================

# Primary criterion:
# Highest mean validation balanced accuracy.
#
# Tie-breakers:
# 1. Threshold closest to 0.50.
# 2. Lower threshold if still tied.

def select_best_threshold(results):

    ranked = results.copy()

    ranked["distance_from_default"] = (
        ranked["threshold"] - DEFAULT_THRESHOLD
    ).abs().round(8)

    ranked = ranked.sort_values(
        [
            "validation_balanced_accuracy",
            "distance_from_default",
            "threshold"
        ],
        ascending=[False, True, True]
    )

    return ranked.iloc[0]


best_threshold_rows = []

comparison_rows = []

print("\n" + "=" * 70)
print("BEST THRESHOLD BY MODEL")
print("=" * 70)

for model_name in MODEL_CONFIGURATIONS:

    model_results = threshold_results[
        threshold_results["model"] == model_name
    ].copy()

    default_result = model_results[
        np.isclose(
            model_results["threshold"],
            DEFAULT_THRESHOLD
        )
    ].iloc[0]

    optimized_result = select_best_threshold(
        model_results
    )

    best_threshold_rows.append(
        optimized_result.to_dict()
    )

    for threshold_type, result in [
        ("Default", default_result),
        ("Optimized", optimized_result)
    ]:

        row = result.to_dict()

        row["threshold_type"] = threshold_type

        row["configuration"] = (
            f"{model_name} - {threshold_type}"
        )

        comparison_rows.append(row)

    print(f"\n{model_name}:")

    print(
        f"Default threshold: "
        f"{DEFAULT_THRESHOLD:.2f}"
    )

    print(
        "Default validation balanced accuracy: "
        f"{default_result['validation_balanced_accuracy']:.4f}"
    )

    print(
        "Optimized threshold: "
        f"{optimized_result['threshold']:.2f}"
    )

    print(
        "Optimized validation balanced accuracy: "
        f"{optimized_result['validation_balanced_accuracy']:.4f}"
    )

    improvement = (
        optimized_result["validation_balanced_accuracy"]
        - default_result["validation_balanced_accuracy"]
    ) * 100

    print(
        f"Balanced accuracy improvement: "
        f"{improvement:+.2f} pp"
    )

    print(
        "Optimized sensitivity: "
        f"{optimized_result['validation_sensitivity']:.4f}"
    )

    print(
        "Optimized specificity: "
        f"{optimized_result['validation_specificity']:.4f}"
    )

    print(
        "Optimized ROC-AUC: "
        f"{optimized_result['validation_roc_auc']:.4f}"
    )

best_threshold_df = pd.DataFrame(
    best_threshold_rows
)

best_threshold_df.to_csv(
    RESULTS_DIR / "best_threshold_by_model.csv",
    index=False
)

comparison_df = pd.DataFrame(
    comparison_rows
)

comparison_df.to_csv(
    RESULTS_DIR / "model_threshold_comparison.csv",
    index=False
)


# ============================================================
# 13. RANK FINAL MODEL CONFIGURATIONS
# ============================================================

ranked_configurations = comparison_df.copy()

ranked_configurations["distance_from_default"] = (
    ranked_configurations["threshold"]
    - DEFAULT_THRESHOLD
).abs().round(8)

# Select by validation balanced accuracy.
# If tied, prefer fewer features, then a
# threshold closer to the default threshold.

ranked_configurations = ranked_configurations.sort_values(
    [
        "validation_balanced_accuracy",
        "retained_features_mean",
        "distance_from_default",
        "threshold"
    ],
    ascending=[False, True, True, True]
).reset_index(drop=True)

ranked_configurations.insert(
    0,
    "rank",
    np.arange(
        1,
        len(ranked_configurations) + 1
    )
)

ranked_configurations.to_csv(
    RESULTS_DIR / "ranked_configurations.csv",
    index=False
)

display_columns = [
    "rank",
    "configuration",
    "threshold",
    "retained_features_mean",
    "validation_accuracy",
    "validation_balanced_accuracy",
    "validation_sensitivity",
    "validation_specificity",
    "validation_f1",
    "validation_roc_auc"
]

print("\n" + "=" * 70)
print("RANKED MODEL CONFIGURATIONS")
print("=" * 70)

print(
    ranked_configurations[display_columns]
    .round(4)
    .to_string(index=False)
)

best_result = ranked_configurations.iloc[0]

best_model_name = best_result["model"]

best_threshold = float(
    best_result["threshold"]
)

best_feature_count = MODEL_CONFIGURATIONS[
    best_model_name
]

print("\n" + "=" * 70)
print("SELECTED FINAL MODEL CONFIGURATION")
print("=" * 70)

print(f"Model: {best_model_name}")

print(
    "Retained features: "
    f"{best_result['retained_features_mean']:.0f}"
)

print(
    f"Classification threshold: "
    f"{best_threshold:.2f}"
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
# 14. DETAILED SELECTED MODEL PERFORMANCE
# ============================================================

selected_metric_rows = []

for metric in METRICS:

    selected_metric_rows.append({
        "metric": metric,
        "training_mean": float(
            best_result[f"train_{metric}"]
        ),
        "validation_mean": float(
            best_result[f"validation_{metric}"]
        ),
        "validation_std": float(
            best_result[f"std_{metric}"]
        ),
        "generalization_gap": float(
            best_result[f"gap_{metric}"]
        )
    })

selected_metrics_df = pd.DataFrame(
    selected_metric_rows
)

selected_metrics_df.to_csv(
    RESULTS_DIR / "selected_model_cv_results.csv",
    index=False
)

print("\nSelected model cross-validation results:")

print(
    selected_metrics_df
    .round(4)
    .to_string(index=False)
)


# ============================================================
# 15. SAVE FINAL MODEL CONFIGURATION
# ============================================================

best_configuration = {
    "model": best_model_name,
    "configuration": best_result["configuration"],
    "requested_features": best_feature_count,
    "retained_features": int(
        round(
            best_result["retained_features_mean"]
        )
    ),
    "classification_threshold": best_threshold,
    "hyperparameters": optimized_params,
    "selection_metric": "balanced_accuracy",
    "cross_validation_folds": N_SPLITS,
    "random_state": RANDOM_STATE,
    "validation_metrics": {
        metric: float(
            best_result[f"validation_{metric}"]
        )
        for metric in METRICS
    },
    "training_metrics": {
        metric: float(
            best_result[f"train_{metric}"]
        )
        for metric in METRICS
    },
    "validation_standard_deviations": {
        metric: float(
            best_result[f"std_{metric}"]
        )
        for metric in METRICS
    },
    "generalization_gaps": {
        metric: float(
            best_result[f"gap_{metric}"]
        )
        for metric in METRICS
    }
}

with open(
    RESULTS_DIR / "best_model_configuration.json",
    "w"
) as file:

    json.dump(
        best_configuration,
        file,
        indent=4
    )


# ============================================================
# 16. COMPARE EXPERIMENTAL PROGRESSION
# ============================================================

progression_rows = []

previous_experiments = [
    (
        "Baseline",
        BASELINE_DIR / "cross_validation_results.csv"
    ),
    (
        "Hyperparameter Optimization",
        OPTIMIZED_DIR / "optimized_cv_results.csv"
    )
]

for experiment_name, file_path in previous_experiments:

    if not file_path.exists():

        print(f"Warning: Missing {file_path}")

        continue

    previous_df = pd.read_csv(file_path)

    previous_df["metric"] = previous_df[
        "metric"
    ].replace({
        "recall": "sensitivity",
        "f1_score": "f1"
    })

    previous_df = previous_df.set_index(
        "metric"
    )

    row = {
        "experiment": experiment_name,
        "retained_features": 79,
        "threshold": DEFAULT_THRESHOLD
    }

    for metric in METRICS:

        if metric in previous_df.index:

            training_mean = previous_df.loc[
                metric,
                "training_mean"
            ]

            validation_mean = previous_df.loc[
                metric,
                "validation_mean"
            ]

            row[f"train_{metric}"] = (
                training_mean
            )

            row[f"validation_{metric}"] = (
                validation_mean
            )

            row[f"gap_{metric}"] = (
                training_mean - validation_mean
            )

    progression_rows.append(row)

feature_results = pd.read_csv(
    FEATURE_SELECTION_DIR
    / "feature_selection_results.csv"
)

best_feature_result = feature_results[
    feature_results["experiment"]
    == feature_configuration["experiment"]
].iloc[0]

feature_row = {
    "experiment": "Feature Selection",
    "retained_features": best_feature_result[
        "retained_features_mean"
    ],
    "threshold": DEFAULT_THRESHOLD
}

for metric in METRICS:

    for prefix in [
        "train",
        "validation",
        "gap"
    ]:

        feature_row[f"{prefix}_{metric}"] = (
            best_feature_result[
                f"{prefix}_{metric}"
            ]
        )

progression_rows.append(feature_row)

final_row = {
    "experiment": "Threshold Optimization",
    "retained_features": best_result[
        "retained_features_mean"
    ],
    "threshold": best_threshold
}

for metric in METRICS:

    for prefix in [
        "train",
        "validation",
        "gap"
    ]:

        final_row[f"{prefix}_{metric}"] = (
            best_result[f"{prefix}_{metric}"]
        )

progression_rows.append(final_row)

progression_df = pd.DataFrame(
    progression_rows
)

progression_df.to_csv(
    RESULTS_DIR / "experimental_progression.csv",
    index=False
)

print("\n" + "=" * 70)
print("LOGISTIC REGRESSION EXPERIMENTAL PROGRESSION")
print("=" * 70)

print(
    progression_df[
        [
            "experiment",
            "retained_features",
            "threshold",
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
# 17. BALANCED ACCURACY VS THRESHOLD
# ============================================================

fig, ax = plt.subplots(figsize=(10, 6))

for model_name in MODEL_CONFIGURATIONS:

    subset = threshold_results[
        threshold_results["model"] == model_name
    ].sort_values("threshold")

    best_model_threshold = best_threshold_df[
        best_threshold_df["model"] == model_name
    ].iloc[0]

    line, = ax.plot(
        subset["threshold"],
        subset["validation_balanced_accuracy"],
        linewidth=2,
        label=model_name
    )

    ax.scatter(
        best_model_threshold["threshold"],
        best_model_threshold[
            "validation_balanced_accuracy"
        ],
        color=line.get_color(),
        marker="*",
        s=200,
        edgecolor="black",
        zorder=5
    )

ax.axvline(
    DEFAULT_THRESHOLD,
    color="gray",
    linestyle="--",
    label="Default Threshold"
)

ax.axhline(
    0.50,
    color="black",
    linestyle=":",
    label="Majority-Class Balanced Accuracy"
)

ax.set_xlabel("Classification Threshold")

ax.set_ylabel(
    "Mean Validation Balanced Accuracy"
)

ax.set_title(
    "Logistic Regression Balanced Accuracy vs. Threshold"
)

ax.legend()

fig.tight_layout()

fig.savefig(
    RESULTS_DIR
    / "balanced_accuracy_vs_threshold.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)


# ============================================================
# 18. SENSITIVITY AND SPECIFICITY VS THRESHOLD
# ============================================================

for model_name in MODEL_CONFIGURATIONS:

    subset = threshold_results[
        threshold_results["model"] == model_name
    ].sort_values("threshold")

    best_model_threshold = best_threshold_df[
        best_threshold_df["model"] == model_name
    ].iloc[0]["threshold"]

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.plot(
        subset["threshold"],
        subset["validation_sensitivity"],
        linewidth=2,
        label="Sensitivity"
    )

    ax.plot(
        subset["threshold"],
        subset["validation_specificity"],
        linewidth=2,
        label="Specificity"
    )

    ax.plot(
        subset["threshold"],
        subset["validation_balanced_accuracy"],
        linewidth=2,
        linestyle="--",
        label="Balanced Accuracy"
    )

    ax.axvline(
        DEFAULT_THRESHOLD,
        color="gray",
        linestyle=":",
        label="Default Threshold"
    )

    ax.axvline(
        best_model_threshold,
        color="black",
        linestyle="--",
        label=(
            f"Optimized Threshold "
            f"({best_model_threshold:.2f})"
        )
    )

    ax.set_xlabel("Classification Threshold")
    ax.set_ylabel("Validation Performance")

    ax.set_title(
        f"Sensitivity and Specificity: {model_name}"
    )

    ax.set_ylim(0, 1)

    ax.legend()

    fig.tight_layout()

    filename = (
        model_name.lower()
        .replace(" ", "_")
    )

    fig.savefig(
        RESULTS_DIR
        / f"sensitivity_specificity_{filename}.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)


# ============================================================
# 19. GENERALIZATION GAP VS THRESHOLD
# ============================================================

fig, ax = plt.subplots(figsize=(10, 6))

for model_name in MODEL_CONFIGURATIONS:

    subset = threshold_results[
        threshold_results["model"] == model_name
    ].sort_values("threshold")

    ax.plot(
        subset["threshold"],
        subset["gap_balanced_accuracy"],
        linewidth=2,
        label=model_name
    )

ax.axvline(
    DEFAULT_THRESHOLD,
    color="gray",
    linestyle="--",
    label="Default Threshold"
)

ax.axhline(
    0,
    color="black",
    linewidth=0.8
)

ax.set_xlabel("Classification Threshold")

ax.set_ylabel(
    "Training - Validation Balanced Accuracy"
)

ax.set_title(
    "Generalization Gap vs. Classification Threshold"
)

ax.legend()

fig.tight_layout()

fig.savefig(
    RESULTS_DIR / "generalization_gap_vs_threshold.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)


# ============================================================
# 20. OUT-OF-FOLD ROC CURVE COMPARISON
# ============================================================

fig, ax = plt.subplots(figsize=(8, 7))

for model_name in MODEL_CONFIGURATIONS:

    subset = oof_df[
        oof_df["model"] == model_name
    ]

    fpr, tpr, _ = roc_curve(
        subset["actual_label"],
        subset["injured_probability"]
    )

    pooled_auc = roc_auc_score(
        subset["actual_label"],
        subset["injured_probability"]
    )

    ax.plot(
        fpr,
        tpr,
        linewidth=2,
        label=(
            f"{model_name} "
            f"(Pooled AUC = {pooled_auc:.4f})"
        )
    )

ax.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    color="gray",
    label="Random Classifier"
)

ax.set_xlabel("False Positive Rate")
ax.set_ylabel("True Positive Rate")

ax.set_title(
    "Out-of-Fold ROC Curve Comparison"
)

ax.set_xlim(0, 1)
ax.set_ylim(0, 1.02)

ax.legend(loc="lower right")

fig.tight_layout()

fig.savefig(
    RESULTS_DIR / "roc_curve_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)


# ============================================================
# 21. CLASSIFICATION SCORE DISTRIBUTIONS
# ============================================================

for model_name in MODEL_CONFIGURATIONS:

    subset = oof_df[
        oof_df["model"] == model_name
    ].copy()

    subset["actual_class"] = subset[
        "actual_label"
    ].map({
        0: "Healthy",
        1: "Injured"
    })

    best_model_threshold = best_threshold_df[
        best_threshold_df["model"] == model_name
    ].iloc[0]["threshold"]

    fig, ax = plt.subplots(figsize=(10, 6))

    sns.histplot(
        data=subset,
        x="injured_probability",
        hue="actual_class",
        bins=30,
        binrange=(0, 1),
        stat="density",
        common_norm=False,
        element="step",
        fill=True,
        alpha=0.35,
        ax=ax
    )

    ax.axvline(
        DEFAULT_THRESHOLD,
        color="gray",
        linestyle=":",
        linewidth=2
    )

    ax.axvline(
        best_model_threshold,
        color="black",
        linestyle="--",
        linewidth=2
    )

    ax.set_xlabel(
        "Predicted Injury Score"
    )

    ax.set_ylabel("Density")

    ax.set_title(
        f"Out-of-Fold Score Distribution: {model_name}"
    )

    ax.text(
        0.02,
        0.97,
        (
            f"Default threshold: "
            f"{DEFAULT_THRESHOLD:.2f}\n"
            f"Optimized threshold: "
            f"{best_model_threshold:.2f}"
        ),
        transform=ax.transAxes,
        verticalalignment="top"
    )

    ax.set_xlim(0, 1)

    fig.tight_layout()

    filename = (
        model_name.lower()
        .replace(" ", "_")
    )

    fig.savefig(
        RESULTS_DIR
        / f"score_distribution_{filename}.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)


# ============================================================
# 22. CONFUSION MATRIX COMPARISON
# ============================================================

confusion_rows = []

for _, result in comparison_df.iterrows():

    model_name = result["model"]

    threshold_type = result["threshold_type"]

    threshold = float(
        result["threshold"]
    )

    subset = oof_df[
        oof_df["model"] == model_name
    ]

    predictions = (
        subset["injured_probability"]
        > threshold
    ).astype(int)

    matrix = confusion_matrix(
        subset["actual_label"],
        predictions,
        labels=[0, 1]
    )

    tn, fp, fn, tp = matrix.ravel()

    confusion_rows.append({
        "configuration": result["configuration"],
        "threshold": threshold,
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp),
        "pooled_balanced_accuracy": (
            balanced_accuracy_score(
                subset["actual_label"],
                predictions
            )
        )
    })

    fig, ax = plt.subplots(figsize=(6, 5))

    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        xticklabels=["Healthy", "Injured"],
        yticklabels=["Healthy", "Injured"],
        ax=ax
    )

    ax.set_xlabel("Predicted Class")
    ax.set_ylabel("Actual Class")

    ax.set_title(
        f"{model_name} - {threshold_type}\n"
        f"Threshold = {threshold:.2f}"
    )

    fig.tight_layout()

    filename = (
        model_name.lower()
        .replace(" ", "_")
    )

    fig.savefig(
        RESULTS_DIR
        / (
            f"confusion_matrix_{filename}_"
            f"{threshold_type.lower()}.png"
        ),
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

confusion_df = pd.DataFrame(
    confusion_rows
)

confusion_df.to_csv(
    RESULTS_DIR / "confusion_matrix_comparison.csv",
    index=False
)

print("\n" + "=" * 70)
print("OUT-OF-FOLD CONFUSION MATRIX COMPARISON")
print("=" * 70)

print(
    confusion_df
    .round(4)
    .to_string(index=False)
)


# ============================================================
# 23. MODEL-THRESHOLD COMPARISON
# ============================================================

comparison_metrics = [
    "validation_accuracy",
    "validation_balanced_accuracy",
    "validation_sensitivity",
    "validation_specificity",
    "validation_f1",
    "validation_roc_auc"
]

comparison_labels = [
    "Accuracy",
    "Balanced Accuracy",
    "Sensitivity",
    "Specificity",
    "F1-score",
    "ROC-AUC"
]

fig, ax = plt.subplots(figsize=(13, 6))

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
        label=(
            f"{row['configuration']} "
            f"({row['threshold']:.2f})"
        )
    )

ax.set_xticks(positions)

ax.set_xticklabels(
    comparison_labels,
    rotation=20,
    ha="right"
)

ax.set_ylabel("Cross-Validation Performance")

ax.set_title(
    "Logistic Regression Model and Threshold Comparison"
)

ax.set_ylim(0, 1)

ax.legend()

fig.tight_layout()

fig.savefig(
    RESULTS_DIR / "model_threshold_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)


# ============================================================
# 24. EXPERIMENTAL PROGRESSION VISUALIZATION
# ============================================================

fig, ax = plt.subplots(figsize=(11, 6))

positions = np.arange(
    len(progression_df)
)

width = 0.35

ax.bar(
    positions - width / 2,
    progression_df["train_balanced_accuracy"],
    width,
    label="Training Balanced Accuracy"
)

ax.bar(
    positions + width / 2,
    progression_df["validation_balanced_accuracy"],
    width,
    label="Validation Balanced Accuracy"
)

ax.set_xticks(positions)

ax.set_xticklabels(
    progression_df["experiment"],
    rotation=20,
    ha="right"
)

ax.set_ylabel("Balanced Accuracy")

ax.set_title(
    "Logistic Regression Experimental Progression"
)

ax.set_ylim(0, 1)

ax.legend()

fig.tight_layout()

fig.savefig(
    RESULTS_DIR / "experimental_progression.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)


# ============================================================
# 25. COMPUTATIONAL PERFORMANCE
# ============================================================

execution_time_df = pd.DataFrame(
    execution_time_rows
)

execution_time_df.to_csv(
    RESULTS_DIR / "model_execution_times.csv",
    index=False
)

total_time = (
    time.perf_counter() - total_start
)

computational_performance = pd.DataFrame([{
    "model_configurations": len(
        MODEL_CONFIGURATIONS
    ),
    "thresholds_per_model": len(
        THRESHOLDS
    ),
    "total_model_threshold_configurations": (
        len(MODEL_CONFIGURATIONS)
        * len(THRESHOLDS)
    ),
    "cross_validation_folds": N_SPLITS,
    "total_cv_pipeline_fits": (
        len(MODEL_CONFIGURATIONS)
        * N_SPLITS
    ),
    "total_fold_threshold_evaluations": len(
        fold_results_df
    ),
    "total_model_fit_seconds": execution_time_df[
        "total_fit_seconds"
    ].sum(),
    "total_execution_seconds": total_time
}])

computational_performance.to_csv(
    RESULTS_DIR / "computational_performance.csv",
    index=False
)


# ============================================================
# 26. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("THRESHOLD OPTIMIZATION COMPLETE")
print("=" * 70)

print(
    f"Model configurations: "
    f"{len(MODEL_CONFIGURATIONS)}"
)

print(
    f"Thresholds per model: "
    f"{len(THRESHOLDS)}"
)

print(
    "Total model-threshold configurations: "
    f"{len(MODEL_CONFIGURATIONS) * len(THRESHOLDS)}"
)

print(
    "Total CV pipeline fits: "
    f"{len(MODEL_CONFIGURATIONS) * N_SPLITS}"
)

print(f"\nSelected model: {best_model_name}")

print(
    "Selected features: "
    f"{best_result['retained_features_mean']:.0f}"
)

print(
    f"Selected threshold: "
    f"{best_threshold:.2f}"
)

print(
    "Validation balanced accuracy: "
    f"{best_result['validation_balanced_accuracy']:.4f}"
)

print(
    "Validation sensitivity: "
    f"{best_result['validation_sensitivity']:.4f}"
)

print(
    "Validation specificity: "
    f"{best_result['validation_specificity']:.4f}"
)

print(
    "Validation ROC-AUC: "
    f"{best_result['validation_roc_auc']:.4f}"
)

print(
    "Balanced accuracy generalization gap: "
    f"{best_result['gap_balanced_accuracy']:.4f}"
)

print(
    f"\nTotal execution time: "
    f"{total_time:.2f} seconds"
)

print(f"\nResults saved to:\n{RESULTS_DIR}")

print(
    "\nNo testing data was accessed "
    "during threshold optimization."
)

print("=" * 70)
