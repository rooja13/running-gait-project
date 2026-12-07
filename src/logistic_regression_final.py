
import json
import time
from pathlib import Path

import joblib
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
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report,
    roc_curve,
    precision_recall_curve
)


# ============================================================
# 1. CONFIGURATION
# ============================================================

RANDOM_STATE = 42
N_PERMUTATION_REPEATS = 30

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data" / "processed"

BASELINE_DIR = (
    PROJECT_ROOT / "results" / "logistic_regression"
)

THRESHOLD_DIR = (
    PROJECT_ROOT
    / "results"
    / "logistic_regression_threshold_optimization"
)

RESULTS_DIR = (
    PROJECT_ROOT
    / "results"
    / "logistic_regression_final"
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
# 3. LOAD TRAINING AND TESTING DATA
# ============================================================

print("\n" + "=" * 70)
print("FINAL LOGISTIC REGRESSION EVALUATION")
print("=" * 70)

X_train = pd.read_csv(
    DATA_DIR / "X_train.csv"
)

X_test = pd.read_csv(
    DATA_DIR / "X_test.csv"
)

y_train = pd.read_csv(
    DATA_DIR / "y_train.csv"
)["injury_label"].astype(int)

y_test = pd.read_csv(
    DATA_DIR / "y_test.csv"
)["injury_label"].astype(int)

feature_names = np.asarray(
    X_train.columns
)

assert len(X_train) == len(y_train)
assert len(X_test) == len(y_test)

assert X_train.columns.equals(
    X_test.columns
)

assert X_train.columns.is_unique

assert set(y_train.unique()) == {0, 1}
assert set(y_test.unique()) == {0, 1}

print("\nTraining dataset:")

print(f"Samples: {X_train.shape[0]}")
print(f"Original features: {X_train.shape[1]}")
print(f"Missing values: {X_train.isna().sum().sum()}")

print("\nTraining class distribution:")
print(y_train.value_counts().sort_index())

print("\nTesting dataset:")

print(f"Samples: {X_test.shape[0]}")
print(f"Original features: {X_test.shape[1]}")
print(f"Missing values: {X_test.isna().sum().sum()}")

print("\nTesting class distribution:")
print(y_test.value_counts().sort_index())


# ============================================================
# 4. LOAD FINAL MODEL CONFIGURATION
# ============================================================

with open(
    THRESHOLD_DIR / "best_model_configuration.json",
    "r"
) as file:

    configuration = json.load(file)

model_name = configuration["model"]

n_features = configuration["requested_features"]

classification_threshold = float(
    configuration["classification_threshold"]
)

optimized_params = configuration[
    "hyperparameters"
].copy()

if isinstance(
    optimized_params.get("class_weight"),
    dict
):

    optimized_params["class_weight"] = {
        int(key): value
        for key, value in
        optimized_params["class_weight"].items()
    }

print("\n" + "=" * 70)
print("SELECTED MODEL CONFIGURATION")
print("=" * 70)

print(f"Model: {model_name}")

print(
    f"Requested features: "
    f"{n_features if n_features is not None else 'All'}"
)

print(
    f"Classification threshold: "
    f"{classification_threshold:.2f}"
)

print("\nOptimized hyperparameters:")

for parameter, value in optimized_params.items():

    print(f"{parameter}: {value}")

print(
    "\nAll model settings were selected "
    "before final testing."
)


# ============================================================
# 5. CREATE FINAL MODEL PIPELINE
# ============================================================

if n_features is None:

    selector = "passthrough"

else:

    selector = SelectFromModel(
        estimator=LogisticRegression(
            **optimized_params
        ),
        threshold=-np.inf,
        max_features=int(n_features)
    )

model = Pipeline([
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
# 6. TRAIN FINAL MODEL
# ============================================================

print("\n" + "=" * 70)
print("TRAINING FINAL MODEL")
print("=" * 70)

fit_start = time.perf_counter()

model.fit(
    X_train,
    y_train
)

fit_time = (
    time.perf_counter() - fit_start
)

classifier = model.named_steps[
    "classifier"
]

print(
    f"Training completed in "
    f"{fit_time:.4f} seconds."
)

print(
    f"Solver iterations: "
    f"{classifier.n_iter_[0]}"
)


# ============================================================
# 7. EXTRACT FEATURE PREPROCESSING RESULTS
# ============================================================

constant_mask = model.named_steps[
    "constant_removal"
].get_support()

removed_constant_features = feature_names[
    ~constant_mask
]

nonconstant_features = feature_names[
    constant_mask
]

duplicate_mask = model.named_steps[
    "duplicate_removal"
].get_support()

removed_duplicate_features = (
    nonconstant_features[~duplicate_mask]
)

preprocessed_features = (
    nonconstant_features[duplicate_mask]
)

fitted_selector = model.named_steps[
    "feature_selection"
]

if isinstance(fitted_selector, str):

    selected_features = preprocessed_features

    excluded_features = np.array([])

else:

    selection_mask = fitted_selector.get_support()

    selected_features = preprocessed_features[
        selection_mask
    ]

    excluded_features = preprocessed_features[
        ~selection_mask
    ]

assert len(selected_features) == (
    classifier.coef_.shape[1]
)

assert len(selected_features) == (
    configuration["retained_features"]
)

print("\nFeature preprocessing:")

print(
    f"Original features: "
    f"{len(feature_names)}"
)

print(
    f"Constant features removed: "
    f"{len(removed_constant_features)}"
)

print(
    f"Duplicate features removed: "
    f"{len(removed_duplicate_features)}"
)

print(
    f"Features available after preprocessing: "
    f"{len(preprocessed_features)}"
)

print(
    f"Features excluded by feature selection: "
    f"{len(excluded_features)}"
)

print(
    f"Final retained features: "
    f"{len(selected_features)}"
)

print(
    f"Nonzero coefficients: "
    f"{np.count_nonzero(classifier.coef_)}"
)

feature_reduction = (
    1 - len(selected_features)
    / len(preprocessed_features)
) * 100

print(
    f"Feature selection reduction: "
    f"{feature_reduction:.2f}%"
)

feature_exports = {
    "retained_features.csv": selected_features,
    "removed_constant_features.csv": (
        removed_constant_features
    ),
    "removed_duplicate_features.csv": (
        removed_duplicate_features
    ),
    "excluded_features.csv": excluded_features,
    "preprocessed_features.csv": (
        preprocessed_features
    )
}

for filename, features in feature_exports.items():

    pd.DataFrame({
        "feature": features
    }).to_csv(
        RESULTS_DIR / filename,
        index=False
    )


# ============================================================
# 8. GENERATE TRAINING AND TESTING PREDICTIONS
# ============================================================

assert np.array_equal(
    classifier.classes_,
    np.array([0, 1])
)

train_probabilities = model.predict_proba(
    X_train
)[:, 1]

prediction_start = time.perf_counter()

test_probabilities = model.predict_proba(
    X_test
)[:, 1]

test_predictions = (
    test_probabilities > classification_threshold
).astype(int)

prediction_time = (
    time.perf_counter() - prediction_start
)

train_predictions = (
    train_probabilities > classification_threshold
).astype(int)

print(
    f"\nTesting prediction time: "
    f"{prediction_time:.6f} seconds"
)


# ============================================================
# 9. EVALUATION METRICS
# ============================================================

def calculate_metrics(
    y_true,
    predictions,
    probabilities
):

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1]
    ).ravel()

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
        "f1_score": f1_score(
            y_true,
            predictions,
            zero_division=0
        ),
        "roc_auc": roc_auc_score(
            y_true,
            probabilities
        ),
        "average_precision": average_precision_score(
            y_true,
            probabilities
        ),
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp)
    }


train_metrics = calculate_metrics(
    y_train,
    train_predictions,
    train_probabilities
)

test_metrics = calculate_metrics(
    y_test,
    test_predictions,
    test_probabilities
)

metrics_df = pd.DataFrame({
    "Training": train_metrics,
    "Testing": test_metrics
})

metrics_df.index.name = "metric"

metrics_df.to_csv(
    RESULTS_DIR / "model_metrics.csv"
)

print("\n" + "=" * 70)
print("FINAL MODEL PERFORMANCE")
print("=" * 70)

print(
    metrics_df.round(4).to_string()
)


# ============================================================
# 10. GENERALIZATION GAP
# ============================================================

PERFORMANCE_METRICS = [
    "accuracy",
    "balanced_accuracy",
    "precision",
    "sensitivity",
    "specificity",
    "f1_score",
    "roc_auc",
    "average_precision"
]

generalization_rows = []

for metric in PERFORMANCE_METRICS:

    generalization_rows.append({
        "metric": metric,
        "training": train_metrics[metric],
        "testing": test_metrics[metric],
        "generalization_gap": (
            train_metrics[metric]
            - test_metrics[metric]
        )
    })

generalization_df = pd.DataFrame(
    generalization_rows
)

generalization_df.to_csv(
    RESULTS_DIR / "generalization_gap.csv",
    index=False
)

print("\n" + "=" * 70)
print("TRAINING-TESTING GENERALIZATION GAP")
print("=" * 70)

print(
    generalization_df
    .round(4)
    .to_string(index=False)
)


# ============================================================
# 11. MAJORITY-CLASS BASELINE
# ============================================================

majority_class = int(
    y_train.value_counts().idxmax()
)

majority_predictions = np.full(
    len(y_test),
    majority_class,
    dtype=int
)

# A constant score produces ROC-AUC = 0.5.

majority_probabilities = np.full(
    len(y_test),
    y_train.mean(),
    dtype=float
)

majority_metrics = calculate_metrics(
    y_test,
    majority_predictions,
    majority_probabilities
)

comparison_models = {
    "Majority Class": majority_metrics
}

baseline_metrics_path = (
    BASELINE_DIR / "model_metrics.csv"
)

if baseline_metrics_path.exists():

    baseline_df = pd.read_csv(
        baseline_metrics_path,
        index_col=0
    )

    baseline_df.index = (
        baseline_df.index.to_series()
        .replace({
            "recall": "sensitivity",
            "f1": "f1_score"
        })
    )

    comparison_models[
        "Baseline Logistic Regression"
    ] = baseline_df["Testing"].to_dict()

else:

    print(
        "\nWarning: Baseline model metrics "
        "were not found."
    )

comparison_models[
    "Final Logistic Regression"
] = test_metrics

baseline_comparison_df = pd.DataFrame(
    comparison_models
)

baseline_comparison_df.index.name = "metric"

baseline_comparison_df.to_csv(
    RESULTS_DIR / "baseline_comparison.csv"
)

print("\n" + "=" * 70)
print("TESTING PERFORMANCE COMPARISON")
print("=" * 70)

print(
    baseline_comparison_df
    .round(4)
    .to_string()
)


# ============================================================
# 12. CROSS-VALIDATION VS TESTING PERFORMANCE
# ============================================================

cv_metrics = configuration[
    "validation_metrics"
]

validation_testing_rows = []

for metric in PERFORMANCE_METRICS:

    cv_metric = (
        "f1"
        if metric == "f1_score"
        else metric
    )

    validation_value = float(
        cv_metrics[cv_metric]
    )

    testing_value = test_metrics[metric]

    validation_testing_rows.append({
        "metric": metric,
        "cross_validation": validation_value,
        "testing": testing_value,
        "testing_minus_validation": (
            testing_value - validation_value
        )
    })

validation_testing_df = pd.DataFrame(
    validation_testing_rows
)

validation_testing_df.to_csv(
    RESULTS_DIR
    / "validation_testing_comparison.csv",
    index=False
)

print("\n" + "=" * 70)
print("CROSS-VALIDATION VS TESTING PERFORMANCE")
print("=" * 70)

print(
    validation_testing_df
    .round(4)
    .to_string(index=False)
)


# ============================================================
# 13. CLASSIFICATION REPORT
# ============================================================

report = classification_report(
    y_test,
    test_predictions,
    labels=[0, 1],
    target_names=["Healthy", "Injured"],
    zero_division=0,
    output_dict=True
)

report_df = pd.DataFrame(
    report
).transpose()

report_df.to_csv(
    RESULTS_DIR / "classification_report.csv"
)

print("\n" + "=" * 70)
print("TESTING CLASSIFICATION REPORT")
print("=" * 70)

print(
    classification_report(
        y_test,
        test_predictions,
        labels=[0, 1],
        target_names=["Healthy", "Injured"],
        zero_division=0
    )
)


# ============================================================
# 14. SAVE INDIVIDUAL TESTING PREDICTIONS
# ============================================================

predictions_df = pd.DataFrame({
    "testing_row": np.arange(len(y_test)),
    "actual_label": y_test.to_numpy(),
    "predicted_label": test_predictions,
    "injured_probability": test_probabilities,
    "healthy_probability": (
        1 - test_probabilities
    ),
    "classification_threshold": (
        classification_threshold
    ),
    "correct_prediction": (
        y_test.to_numpy() == test_predictions
    )
})

predictions_df["actual_class"] = (
    predictions_df["actual_label"].map({
        0: "Healthy",
        1: "Injured"
    })
)

predictions_df["predicted_class"] = (
    predictions_df["predicted_label"].map({
        0: "Healthy",
        1: "Injured"
    })
)

predictions_df["classification_outcome"] = (
    np.select(
        [
            (
                (predictions_df["actual_label"] == 0)
                & (predictions_df["predicted_label"] == 0)
            ),
            (
                (predictions_df["actual_label"] == 0)
                & (predictions_df["predicted_label"] == 1)
            ),
            (
                (predictions_df["actual_label"] == 1)
                & (predictions_df["predicted_label"] == 0)
            ),
            (
                (predictions_df["actual_label"] == 1)
                & (predictions_df["predicted_label"] == 1)
            )
        ],
        [
            "True Negative",
            "False Positive",
            "False Negative",
            "True Positive"
        ],
        default="Unknown"
    )
)

predictions_df.to_csv(
    RESULTS_DIR / "test_predictions.csv",
    index=False
)


# ============================================================
# 15. CONFUSION MATRIX
# ============================================================

test_matrix = confusion_matrix(
    y_test,
    test_predictions,
    labels=[0, 1]
)

matrix_df = pd.DataFrame(
    test_matrix,
    index=["Actual Healthy", "Actual Injured"],
    columns=["Predicted Healthy", "Predicted Injured"]
)

matrix_df.to_csv(
    RESULTS_DIR / "confusion_matrix.csv"
)

fig, ax = plt.subplots(figsize=(6, 5))

sns.heatmap(
    test_matrix,
    annot=True,
    fmt="d",
    cmap="Blues",
    cbar=False,
    xticklabels=["Healthy", "Injured"],
    yticklabels=["Healthy", "Injured"],
    annot_kws={"size": 15},
    ax=ax
)

ax.set_xlabel("Predicted Class")
ax.set_ylabel("Actual Class")

ax.set_title(
    "Final Logistic Regression Confusion Matrix"
)

fig.tight_layout()

fig.savefig(
    RESULTS_DIR / "confusion_matrix.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)


# ============================================================
# 16. NORMALIZED CONFUSION MATRIX
# ============================================================

normalized_matrix = confusion_matrix(
    y_test,
    test_predictions,
    labels=[0, 1],
    normalize="true"
)

fig, ax = plt.subplots(figsize=(6, 5))

sns.heatmap(
    normalized_matrix,
    annot=True,
    fmt=".1%",
    cmap="Blues",
    vmin=0,
    vmax=1,
    cbar=False,
    xticklabels=["Healthy", "Injured"],
    yticklabels=["Healthy", "Injured"],
    annot_kws={"size": 15},
    ax=ax
)

ax.set_xlabel("Predicted Class")
ax.set_ylabel("Actual Class")

ax.set_title(
    "Normalized Logistic Regression Confusion Matrix"
)

fig.tight_layout()

fig.savefig(
    RESULTS_DIR / "normalized_confusion_matrix.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)


# ============================================================
# 17. ROC CURVE
# ============================================================

fpr, tpr, roc_thresholds = roc_curve(
    y_test,
    test_probabilities
)

pd.DataFrame({
    "false_positive_rate": fpr,
    "true_positive_rate": tpr,
    "threshold": roc_thresholds
}).to_csv(
    RESULTS_DIR / "roc_curve_data.csv",
    index=False
)

fig, ax = plt.subplots(figsize=(7, 6))

ax.plot(
    fpr,
    tpr,
    linewidth=2,
    label=(
        f"Logistic Regression "
        f"(AUC = {test_metrics['roc_auc']:.4f})"
    )
)

ax.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    color="gray",
    label="Random Classifier"
)

ax.scatter(
    1 - test_metrics["specificity"],
    test_metrics["sensitivity"],
    color="black",
    marker="o",
    s=70,
    label=(
        f"Selected Threshold "
        f"({classification_threshold:.2f})"
    ),
    zorder=5
)

ax.set_xlabel("False Positive Rate")
ax.set_ylabel("True Positive Rate")

ax.set_title(
    "Final Logistic Regression ROC Curve"
)

ax.set_xlim(0, 1)
ax.set_ylim(0, 1.02)

ax.legend(loc="lower right")

fig.tight_layout()

fig.savefig(
    RESULTS_DIR / "roc_curve.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)


# ============================================================
# 18. PRECISION-RECALL CURVE
# ============================================================

precision_values, recall_values, pr_thresholds = (
    precision_recall_curve(
        y_test,
        test_probabilities
    )
)

pd.DataFrame({
    "precision": precision_values,
    "recall": recall_values,
    "threshold": np.append(
        pr_thresholds,
        np.nan
    )
}).to_csv(
    RESULTS_DIR
    / "precision_recall_curve_data.csv",
    index=False
)

fig, ax = plt.subplots(figsize=(7, 6))

ax.plot(
    recall_values,
    precision_values,
    linewidth=2,
    label=(
        f"Logistic Regression "
        f"(AP = {test_metrics['average_precision']:.4f})"
    )
)

ax.axhline(
    y_test.mean(),
    color="gray",
    linestyle="--",
    label=(
        f"Class Prevalence "
        f"({y_test.mean():.4f})"
    )
)

ax.scatter(
    test_metrics["sensitivity"],
    test_metrics["precision"],
    color="black",
    s=70,
    label="Selected Threshold",
    zorder=5
)

ax.set_xlabel("Recall")
ax.set_ylabel("Precision")

ax.set_title(
    "Final Logistic Regression Precision-Recall Curve"
)

ax.set_xlim(0, 1)
ax.set_ylim(0, 1.02)

ax.legend(loc="lower left")

fig.tight_layout()

fig.savefig(
    RESULTS_DIR / "precision_recall_curve.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)


# ============================================================
# 19. CLASSIFICATION SCORE DISTRIBUTION
# ============================================================

fig, ax = plt.subplots(figsize=(9, 6))

sns.histplot(
    data=predictions_df,
    x="injured_probability",
    hue="actual_class",
    bins=25,
    binrange=(0, 1),
    stat="density",
    common_norm=False,
    element="step",
    fill=True,
    alpha=0.35,
    ax=ax
)

ax.axvline(
    classification_threshold,
    color="black",
    linestyle="--",
    linewidth=2
)

ax.text(
    0.02,
    0.97,
    f"Threshold = {classification_threshold:.2f}",
    transform=ax.transAxes,
    verticalalignment="top"
)

ax.set_xlabel("Predicted Injury Score")
ax.set_ylabel("Density")

ax.set_title(
    "Testing Classification Score Distribution"
)

ax.set_xlim(0, 1)

fig.tight_layout()

fig.savefig(
    RESULTS_DIR / "score_distribution.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)


# ============================================================
# 20. STANDARDIZED FEATURE COEFFICIENTS
# ============================================================

coefficients = classifier.coef_[0]

coefficient_df = pd.DataFrame({
    "feature": selected_features,
    "coefficient": coefficients,
    "absolute_coefficient": np.abs(
        coefficients
    ),
    "odds_ratio": np.exp(
        np.clip(coefficients, -700, 700)
    )
})

coefficient_df["modeled_odds_change_percent"] = (
    coefficient_df["odds_ratio"] - 1
) * 100

coefficient_df["association_direction"] = (
    np.select(
        [
            coefficient_df["coefficient"] > 0,
            coefficient_df["coefficient"] < 0
        ],
        [
            "Positive",
            "Negative"
        ],
        default="Zero"
    )
)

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
    RESULTS_DIR / "feature_coefficients.csv",
    index=False
)

print("\n" + "=" * 70)
print("TOP 20 STANDARDIZED FEATURE COEFFICIENTS")
print("=" * 70)

print(
    coefficient_df[
        [
            "rank",
            "feature",
            "coefficient",
            "odds_ratio",
            "modeled_odds_change_percent"
        ]
    ].head(20).round(6).to_string(index=False)
)

print(
    f"\nPositive coefficients: "
    f"{(coefficients > 0).sum()}"
)

print(
    f"Negative coefficients: "
    f"{(coefficients < 0).sum()}"
)

print(
    f"Model intercept: "
    f"{classifier.intercept_[0]:.6f}"
)


# ============================================================
# 21. FEATURE COEFFICIENT VISUALIZATION
# ============================================================

top_coefficients = (
    coefficient_df.head(20)
    .sort_values("absolute_coefficient")
)

colors = [
    "firebrick" if value > 0 else "steelblue"
    for value in top_coefficients["coefficient"]
]

fig, ax = plt.subplots(figsize=(10, 8))

ax.barh(
    top_coefficients["feature"],
    top_coefficients["coefficient"],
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
    "Final Logistic Regression Feature Coefficients"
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
    RESULTS_DIR / "feature_coefficients.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)


# ============================================================
# 22. ODDS RATIO VISUALIZATION
# ============================================================

fig, ax = plt.subplots(figsize=(10, 8))

ax.scatter(
    top_coefficients["odds_ratio"],
    top_coefficients["feature"],
    c=colors,
    s=65
)

ax.axvline(
    1,
    color="black",
    linestyle="--"
)

ax.set_xlabel(
    "Modeled Odds Ratio per Standard Deviation"
)

ax.set_ylabel("Biomechanical Feature")

ax.set_title(
    "Logistic Regression Feature Odds Ratios"
)

fig.tight_layout()

fig.savefig(
    RESULTS_DIR / "feature_odds_ratios.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)


# ============================================================
# 23. PERMUTATION FEATURE IMPORTANCE
# ============================================================

print("\n" + "=" * 70)
print("PERMUTATION FEATURE IMPORTANCE")
print("=" * 70)

print(
    f"Permutation repeats per feature: "
    f"{N_PERMUTATION_REPEATS}"
)

print(
    "Evaluating importance on the testing dataset."
)

# Transform testing data using the fitted training
# preprocessing and feature selection operations.
#
# Permute the selected standardized features rather
# than features removed during preprocessing.

X_test_processed = model[:-1].transform(
    X_test
)

assert X_test_processed.shape[1] == (
    len(selected_features)
)


def threshold_balanced_accuracy(
    estimator,
    X,
    y
):

    probabilities = estimator.predict_proba(
        X
    )[:, 1]

    predictions = (
        probabilities > classification_threshold
    ).astype(int)

    return balanced_accuracy_score(
        y,
        predictions
    )


permutation_start = time.perf_counter()

permutation_results = permutation_importance(
    estimator=classifier,
    X=X_test_processed,
    y=y_test,
    scoring={
        "balanced_accuracy": (
            threshold_balanced_accuracy
        ),
        "roc_auc": "roc_auc"
    },
    n_repeats=N_PERMUTATION_REPEATS,
    random_state=RANDOM_STATE,
    n_jobs=-1
)

permutation_time = (
    time.perf_counter() - permutation_start
)

ba_importance = permutation_results[
    "balanced_accuracy"
]

auc_importance = permutation_results[
    "roc_auc"
]

permutation_df = pd.DataFrame({
    "feature": selected_features,
    "balanced_accuracy_importance_mean": (
        ba_importance.importances_mean
    ),
    "balanced_accuracy_importance_std": (
        ba_importance.importances_std
    ),
    "roc_auc_importance_mean": (
        auc_importance.importances_mean
    ),
    "roc_auc_importance_std": (
        auc_importance.importances_std
    )
})

permutation_df = permutation_df.sort_values(
    "balanced_accuracy_importance_mean",
    ascending=False
).reset_index(drop=True)

permutation_df.insert(
    0,
    "rank",
    np.arange(1, len(permutation_df) + 1)
)

permutation_df.to_csv(
    RESULTS_DIR / "permutation_feature_importance.csv",
    index=False
)

permutation_repeat_rows = []

for i, feature in enumerate(selected_features):

    for repeat in range(N_PERMUTATION_REPEATS):

        permutation_repeat_rows.append({
            "feature": feature,
            "repeat": repeat + 1,
            "balanced_accuracy_importance": (
                ba_importance.importances[i, repeat]
            ),
            "roc_auc_importance": (
                auc_importance.importances[i, repeat]
            )
        })

pd.DataFrame(
    permutation_repeat_rows
).to_csv(
    RESULTS_DIR / "permutation_importance_repeats.csv",
    index=False
)

print(
    "\nTop 20 features by balanced accuracy "
    "permutation importance:"
)

print(
    permutation_df.head(20)
    .round(6)
    .to_string(index=False)
)

positive_count = (
    permutation_df[
        "balanced_accuracy_importance_mean"
    ] > 0
).sum()

negative_count = (
    permutation_df[
        "balanced_accuracy_importance_mean"
    ] < 0
).sum()

zero_count = (
    permutation_df[
        "balanced_accuracy_importance_mean"
    ] == 0
).sum()

print(
    f"\nPositive mean BA importance: "
    f"{positive_count}"
)

print(
    f"Negative mean BA importance: "
    f"{negative_count}"
)

print(
    f"Zero mean BA importance: "
    f"{zero_count}"
)

print(
    f"Permutation importance execution time: "
    f"{permutation_time:.2f} seconds"
)


# ============================================================
# 24. PERMUTATION IMPORTANCE VISUALIZATIONS
# ============================================================

for metric, label in [
    ("balanced_accuracy", "Balanced Accuracy"),
    ("roc_auc", "ROC-AUC")
]:

    mean_column = f"{metric}_importance_mean"

    std_column = f"{metric}_importance_std"

    plot_data = (
        permutation_df
        .nlargest(20, mean_column)
        .sort_values(mean_column)
    )

    fig, ax = plt.subplots(figsize=(10, 8))

    ax.barh(
        plot_data["feature"],
        plot_data[mean_column],
        xerr=plot_data[std_column],
        capsize=3
    )

    ax.axvline(
        0,
        color="black",
        linewidth=1
    )

    ax.set_xlabel(
        f"Mean Decrease in {label}"
    )

    ax.set_ylabel("Biomechanical Feature")

    ax.set_title(
        f"Permutation Feature Importance: {label}"
    )

    fig.tight_layout()

    fig.savefig(
        RESULTS_DIR
        / f"permutation_importance_{metric}.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)


# ============================================================
# 25. COMPARE FEATURE IMPORTANCE METHODS
# ============================================================

importance_comparison_df = (
    coefficient_df.rename(
        columns={
            "rank": "coefficient_rank"
        }
    ).merge(
        permutation_df.rename(
            columns={
                "rank": "permutation_rank"
            }
        ),
        on="feature",
        how="inner"
    )
)

importance_comparison_df["auc_permutation_rank"] = (
    importance_comparison_df[
        "roc_auc_importance_mean"
    ].rank(
        ascending=False,
        method="average"
    )
)

importance_comparison_df.to_csv(
    RESULTS_DIR / "feature_importance_comparison.csv",
    index=False
)

ba_rank_correlation = (
    importance_comparison_df[
        "absolute_coefficient"
    ].corr(
        importance_comparison_df[
            "balanced_accuracy_importance_mean"
        ],
        method="spearman"
    )
)

auc_rank_correlation = (
    importance_comparison_df[
        "absolute_coefficient"
    ].corr(
        importance_comparison_df[
            "roc_auc_importance_mean"
        ],
        method="spearman"
    )
)

print("\n" + "=" * 70)
print("FEATURE IMPORTANCE AGREEMENT")
print("=" * 70)

print(
    "Spearman correlation between absolute "
    "coefficients and BA permutation importance: "
    f"{ba_rank_correlation:.4f}"
)

print(
    "Spearman correlation between absolute "
    "coefficients and AUC permutation importance: "
    f"{auc_rank_correlation:.4f}"
)

fig, ax = plt.subplots(figsize=(8, 6))

ax.scatter(
    importance_comparison_df[
        "absolute_coefficient"
    ],
    importance_comparison_df[
        "balanced_accuracy_importance_mean"
    ],
    alpha=0.75
)

ax.axhline(
    0,
    color="gray",
    linestyle="--"
)

ax.set_xlabel(
    "Absolute Standardized Coefficient"
)

ax.set_ylabel(
    "Balanced Accuracy Permutation Importance"
)

ax.set_title(
    "Coefficient Magnitude vs. Permutation Importance"
)

ax.text(
    0.03,
    0.97,
    f"Spearman correlation = {ba_rank_correlation:.3f}",
    transform=ax.transAxes,
    verticalalignment="top"
)

fig.tight_layout()

fig.savefig(
    RESULTS_DIR / "feature_importance_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)


# ============================================================
# 26. BILATERAL FEATURE IMPORTANCE
# ============================================================

bilateral_source = (
    importance_comparison_df.copy()
)

bilateral_source["measurement"] = (
    bilateral_source["feature"].str.replace(
        r"^(left_|right_)",
        "",
        regex=True
    )
)

bilateral_df = (
    bilateral_source
    .groupby("measurement")
    .agg(
        selected_feature_count=(
            "feature",
            "count"
        ),
        combined_absolute_coefficient=(
            "absolute_coefficient",
            "sum"
        ),
        summed_signed_coefficient=(
            "coefficient",
            "sum"
        ),
        summed_ba_permutation_importance=(
            "balanced_accuracy_importance_mean",
            "sum"
        ),
        summed_auc_permutation_importance=(
            "roc_auc_importance_mean",
            "sum"
        )
    )
    .reset_index()
)

bilateral_df = bilateral_df.sort_values(
    "combined_absolute_coefficient",
    ascending=False
).reset_index(drop=True)

bilateral_df.insert(
    0,
    "rank",
    np.arange(1, len(bilateral_df) + 1)
)

bilateral_df.to_csv(
    RESULTS_DIR / "bilateral_feature_importance.csv",
    index=False
)

print("\n" + "=" * 70)
print("TOP BILATERAL BIOMECHANICAL MEASUREMENTS")
print("=" * 70)

print(
    bilateral_df.head(15)
    .round(6)
    .to_string(index=False)
)

bilateral_plot = (
    bilateral_df.head(15)
    .sort_values("combined_absolute_coefficient")
)

fig, ax = plt.subplots(figsize=(10, 7))

ax.barh(
    bilateral_plot["measurement"],
    bilateral_plot[
        "combined_absolute_coefficient"
    ]
)

ax.set_xlabel(
    "Combined Absolute Standardized Coefficient"
)

ax.set_ylabel("Biomechanical Measurement")

ax.set_title(
    "Bilateral Logistic Regression Feature Importance"
)

fig.tight_layout()

fig.savefig(
    RESULTS_DIR / "bilateral_feature_importance.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)


# ============================================================
# 27. PERFORMANCE COMPARISON VISUALIZATIONS
# ============================================================

plot_metrics = [
    "accuracy",
    "balanced_accuracy",
    "precision",
    "sensitivity",
    "specificity",
    "f1_score",
    "roc_auc"
]

plot_labels = [
    "Accuracy",
    "Balanced Accuracy",
    "Precision",
    "Sensitivity",
    "Specificity",
    "F1-score",
    "ROC-AUC"
]


def create_comparison_plot(
    data,
    title,
    filename
):

    fig, ax = plt.subplots(figsize=(12, 6))

    positions = np.arange(
        len(plot_metrics)
    )

    width = 0.8 / len(data)

    for i, (label, values) in enumerate(
        data.items()
    ):

        offset = (
            i - (len(data) - 1) / 2
        ) * width

        ax.bar(
            positions + offset,
            [
                values.get(metric, np.nan)
                for metric in plot_metrics
            ],
            width,
            label=label
        )

    ax.set_xticks(positions)

    ax.set_xticklabels(
        plot_labels,
        rotation=25,
        ha="right"
    )

    ax.set_ylabel("Performance")
    ax.set_title(title)

    ax.set_ylim(0, 1.05)

    ax.legend()

    fig.tight_layout()

    fig.savefig(
        RESULTS_DIR / filename,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)


create_comparison_plot(
    {
        "Training": train_metrics,
        "Testing": test_metrics
    },
    "Final Logistic Regression Training vs. Testing",
    "training_testing_comparison.png"
)

create_comparison_plot(
    comparison_models,
    "Logistic Regression Testing Performance Comparison",
    "baseline_comparison.png"
)

validation_metrics_plot = {
    metric: float(
        cv_metrics[
            "f1" if metric == "f1_score" else metric
        ]
    )
    for metric in PERFORMANCE_METRICS
}

create_comparison_plot(
    {
        "Cross-Validation": validation_metrics_plot,
        "Testing": test_metrics
    },
    "Logistic Regression Cross-Validation vs. Testing",
    "validation_testing_comparison.png"
)


# ============================================================
# 28. SAVE FINAL MODEL
# ============================================================

# Save the complete fitted pipeline so that future
# predictions use exactly the same preprocessing,
# standardization, feature selection, and classifier.

model_path = (
    RESULTS_DIR
    / "final_logistic_regression_model.joblib"
)

model_bundle = {
    "pipeline": model,
    "classification_threshold": (
        classification_threshold
    ),
    "input_features": feature_names.tolist(),
    "selected_features": selected_features.tolist(),
    "class_labels": {
        0: "Healthy",
        1: "Injured"
    }
}

joblib.dump(
    model_bundle,
    model_path
)

print(f"\nFinal model saved to:\n{model_path}")


# ============================================================
# 29. COMPUTATIONAL PERFORMANCE
# ============================================================

total_time = (
    time.perf_counter() - total_start
)

computational_df = pd.DataFrame([{
    "training_samples": len(X_train),
    "testing_samples": len(X_test),
    "original_features": len(feature_names),
    "preprocessed_features": len(
        preprocessed_features
    ),
    "selected_features": len(selected_features),
    "training_time_seconds": fit_time,
    "testing_prediction_time_seconds": (
        prediction_time
    ),
    "prediction_time_per_sample_seconds": (
        prediction_time / len(X_test)
    ),
    "permutation_repeats": (
        N_PERMUTATION_REPEATS
    ),
    "permutation_importance_time_seconds": (
        permutation_time
    ),
    "solver_iterations": int(
        classifier.n_iter_[0]
    ),
    "total_execution_seconds": total_time
}])

computational_df.to_csv(
    RESULTS_DIR / "computational_performance.csv",
    index=False
)


# ============================================================
# 30. SAVE FINAL MODEL SUMMARY
# ============================================================

final_summary = {
    "model": "Logistic Regression",
    "selected_configuration": model_name,
    "hyperparameters": optimized_params,
    "classification_threshold": (
        classification_threshold
    ),
    "training_samples": len(X_train),
    "testing_samples": len(X_test),
    "original_features": len(feature_names),
    "preprocessed_features": len(
        preprocessed_features
    ),
    "selected_features": len(selected_features),
    "feature_reduction_percent": (
        float(feature_reduction)
    ),
    "selected_feature_names": (
        selected_features.tolist()
    ),
    "intercept": float(
        classifier.intercept_[0]
    ),
    "cross_validation_metrics": cv_metrics,
    "training_metrics": train_metrics,
    "testing_metrics": test_metrics,
    "majority_class_metrics": majority_metrics,
    "balanced_accuracy_generalization_gap": (
        train_metrics["balanced_accuracy"]
        - test_metrics["balanced_accuracy"]
    ),
    "coefficient_ba_permutation_correlation": (
        float(ba_rank_correlation)
        if np.isfinite(ba_rank_correlation)
        else None
    ),
    "coefficient_auc_permutation_correlation": (
        float(auc_rank_correlation)
        if np.isfinite(auc_rank_correlation)
        else None
    ),
    "training_time_seconds": fit_time,
    "testing_prediction_time_seconds": (
        prediction_time
    ),
    "total_execution_seconds": total_time
}

with open(
    RESULTS_DIR / "final_model_summary.json",
    "w"
) as file:

    json.dump(
        final_summary,
        file,
        indent=4,
        allow_nan=False
    )


# ============================================================
# 31. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("FINAL LOGISTIC REGRESSION EVALUATION COMPLETE")
print("=" * 70)

print(f"Selected configuration: {model_name}")

print(
    f"Selected features: "
    f"{len(selected_features)}"
)

print(
    f"Classification threshold: "
    f"{classification_threshold:.2f}"
)

print(
    f"\nTraining participants: "
    f"{len(X_train)}"
)

print(
    f"Testing participants: "
    f"{len(X_test)}"
)

print("\nFinal testing performance:")

for metric in PERFORMANCE_METRICS:

    print(
        f"{metric}: "
        f"{test_metrics[metric]:.4f}"
    )

print(
    "\nBalanced accuracy generalization gap: "
    f"{train_metrics['balanced_accuracy'] - test_metrics['balanced_accuracy']:.4f}"
)

print(
    "\nBalanced accuracy improvement "
    "over majority-class baseline: "
    f"{(test_metrics['balanced_accuracy'] - majority_metrics['balanced_accuracy']) * 100:+.2f} pp"
)

if "Baseline Logistic Regression" in comparison_models:

    baseline_ba = comparison_models[
        "Baseline Logistic Regression"
    ]["balanced_accuracy"]

    print(
        "Balanced accuracy improvement "
        "over baseline Logistic Regression: "
        f"{(test_metrics['balanced_accuracy'] - baseline_ba) * 100:+.2f} pp"
    )

print(
    f"\nTraining time: "
    f"{fit_time:.4f} seconds"
)

print(
    f"Testing prediction time: "
    f"{prediction_time:.6f} seconds"
)

print(
    f"Permutation importance time: "
    f"{permutation_time:.2f} seconds"
)

print(
    f"Total execution time: "
    f"{total_time:.2f} seconds"
)

print(f"\nResults saved to:\n{RESULTS_DIR}")

print(
    "\nNo model optimization was performed "
    "using the testing dataset."
)

print("=" * 70)
