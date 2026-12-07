
"""
Running Gait Analysis
CompE 510 - Machine Learning for Engineers

Baseline Logistic Regression Classifier

Purpose:
    1. Use the shared training and testing datasets.
    2. Preprocess biomechanical features.
    3. Train a basic Logistic Regression classifier.
    4. Evaluate performance using stratified cross-validation.
    5. Evaluate performance on the testing dataset.
    6. Compare performance against a majority-class baseline.
    7. Examine Logistic Regression coefficients.

Class labels:
    0 = Healthy
    1 = Injured
"""

from pathlib import Path
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import LogisticRegression
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import VarianceThreshold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from sklearn.model_selection import (
    StratifiedKFold,
    cross_validate
)

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
    average_precision_score,
    confusion_matrix,
    classification_report,
    make_scorer
)


# ==========================================================
# 1. FILE PATHS AND CONFIGURATION
# ==========================================================

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data" / "processed"

RESULTS_DIR = ROOT / "results" / "logistic_regression"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42

N_FOLDS = 5

CLASSIFICATION_THRESHOLD = 0.50

sns.set_theme(style="whitegrid")

experiment_start = time.perf_counter()

print("\n" + "=" * 60)
print("BASELINE LOGISTIC REGRESSION CLASSIFIER")
print("=" * 60)


# ==========================================================
# 2. LOAD TRAINING AND TESTING DATA
# ==========================================================

X_train = pd.read_csv(DATA_DIR / "X_train.csv")

X_test = pd.read_csv(DATA_DIR / "X_test.csv")

y_train = pd.read_csv(
    DATA_DIR / "y_train.csv"
)["injury_label"]

y_test = pd.read_csv(
    DATA_DIR / "y_test.csv"
)["injury_label"]

train_metadata = pd.read_csv(
    DATA_DIR / "train_dataset.csv"
)

test_metadata = pd.read_csv(
    DATA_DIR / "test_dataset.csv"
)


# ==========================================================
# 3. VALIDATE DATASETS
# ==========================================================

assert len(X_train) == len(y_train)

assert len(X_test) == len(y_test)

assert X_train.columns.equals(X_test.columns)

assert X_train.columns.is_unique

assert set(y_train.unique()) == {0, 1}

assert set(y_test.unique()) == {0, 1}

assert all(
    pd.api.types.is_numeric_dtype(X_train[col])
    for col in X_train.columns
)

assert all(
    pd.api.types.is_numeric_dtype(X_test[col])
    for col in X_test.columns
)

# Verify that metadata and feature files have
# identical participant ordering.

pd.testing.assert_frame_equal(
    train_metadata[X_train.columns].reset_index(drop=True),
    X_train.reset_index(drop=True),
    check_dtype=False
)

pd.testing.assert_frame_equal(
    test_metadata[X_test.columns].reset_index(drop=True),
    X_test.reset_index(drop=True),
    check_dtype=False
)

assert np.array_equal(
    train_metadata["injury_label"].to_numpy(),
    y_train.to_numpy()
)

assert np.array_equal(
    test_metadata["injury_label"].to_numpy(),
    y_test.to_numpy()
)

assert train_metadata["sub_id"].is_unique

assert test_metadata["sub_id"].is_unique

overlapping_participants = set(
    train_metadata["sub_id"]
).intersection(
    set(test_metadata["sub_id"])
)

assert len(overlapping_participants) == 0

print("\nTraining predictors:", X_train.shape)

print("Testing predictors:", X_test.shape)

print(
    "Missing training values:",
    X_train.isna().sum().sum()
)

print(
    "Missing testing values:",
    X_test.isna().sum().sum()
)

print(
    "Overlapping participants:",
    len(overlapping_participants)
)

for dataset_name, labels in [
    ("Training", y_train),
    ("Testing", y_test)
]:

    print(f"\n{dataset_name} class distribution:")

    for label, name in [(0, "Healthy"), (1, "Injured")]:

        count = (labels == label).sum()

        print(
            f"{name}: {count} "
            f"({count / len(labels):.2%})"
        )


# ==========================================================
# 4. CUSTOM DUPLICATE FEATURE REMOVAL
# ==========================================================

class DuplicateFeatureRemover(
    BaseEstimator,
    TransformerMixin
):

    def fit(self, X, y=None):

        X = np.asarray(X)

        self.n_features_in_ = X.shape[1]

        self.keep_indices_ = []

        for i in range(X.shape[1]):

            duplicate = False

            for j in self.keep_indices_:

                if np.array_equal(X[:, i], X[:, j]):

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

        return np.asarray(X)[:, self.keep_indices_]

    def get_support(self):

        mask = np.zeros(
            self.n_features_in_,
            dtype=bool
        )

        mask[self.keep_indices_] = True

        return mask


# ==========================================================
# 5. CREATE LOGISTIC REGRESSION PIPELINE
# ==========================================================

logistic_pipeline = Pipeline([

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
    ),

    (
        "scaler",
        StandardScaler()
    ),

    (
        "classifier",
        LogisticRegression(
            C=1.0,
            solver="lbfgs",
            max_iter=1000,
            class_weight="balanced",
            random_state=RANDOM_STATE
        )
    )

])

print("\n" + "=" * 60)
print("LOGISTIC REGRESSION CONFIGURATION")
print("=" * 60)

print("Regularization: L2 (default)")
print("C: 1.0")
print("Solver: lbfgs")
print("Maximum iterations: 1000")
print("Class weight: balanced")
print("Feature standardization: True")
print("Classification threshold: 0.50")
print("Hyperparameter optimization: None")


# ==========================================================
# 6. STRATIFIED CROSS-VALIDATION
# ==========================================================

cv = StratifiedKFold(
    n_splits=N_FOLDS,
    shuffle=True,
    random_state=RANDOM_STATE
)

scoring = {

    "accuracy":
        "accuracy",

    "balanced_accuracy":
        "balanced_accuracy",

    "precision":
        make_scorer(
            precision_score,
            zero_division=0
        ),

    "sensitivity":
        make_scorer(
            recall_score,
            pos_label=1,
            zero_division=0
        ),

    "specificity":
        make_scorer(
            recall_score,
            pos_label=0,
            zero_division=0
        ),

    "f1_score":
        make_scorer(
            f1_score,
            zero_division=0
        ),

    "roc_auc":
        "roc_auc",

    "average_precision":
        "average_precision"

}

print("\n" + "=" * 60)
print("5-FOLD STRATIFIED CROSS-VALIDATION")
print("=" * 60)

cv_start = time.perf_counter()

cv_results = cross_validate(

    logistic_pipeline,

    X_train,

    y_train,

    cv=cv,

    scoring=scoring,

    return_train_score=True,

    n_jobs=1,

    error_score="raise"

)

cv_time = time.perf_counter() - cv_start

cv_summary = []

for metric in scoring:

    training_mean = np.mean(
        cv_results[f"train_{metric}"]
    )

    validation_mean = np.mean(
        cv_results[f"test_{metric}"]
    )

    validation_std = np.std(
        cv_results[f"test_{metric}"]
    )

    cv_summary.append({

        "metric": metric,

        "training_mean": training_mean,

        "validation_mean": validation_mean,

        "validation_std": validation_std,

        "generalization_gap":
            training_mean - validation_mean

    })

cv_df = pd.DataFrame(cv_summary)

print("\n", cv_df.round(4).to_string(index=False))

cv_df.to_csv(

    RESULTS_DIR / "cross_validation_results.csv",

    index=False

)

fold_df = pd.DataFrame({

    "fold": np.arange(1, N_FOLDS + 1),

    **cv_results

})

fold_df.to_csv(

    RESULTS_DIR / "cross_validation_folds.csv",

    index=False

)

print(
    f"\nCross-validation time: {cv_time:.4f} seconds"
)


# ==========================================================
# 7. TRAIN FINAL LOGISTIC REGRESSION MODEL
# ==========================================================

print("\n" + "=" * 60)
print("TRAINING LOGISTIC REGRESSION")
print("=" * 60)

training_start = time.perf_counter()

logistic_pipeline.fit(
    X_train,
    y_train
)

training_time = (
    time.perf_counter() - training_start
)

classifier = logistic_pipeline.named_steps[
    "classifier"
]

print("\nTraining complete.")

print(
    f"Training time: {training_time:.4f} seconds"
)

print(
    "Solver iterations:",
    classifier.n_iter_[0]
)


# ==========================================================
# 8. RECOVER RETAINED FEATURE NAMES
# ==========================================================

original_features = np.array(
    X_train.columns
)

variance_mask = logistic_pipeline.named_steps[
    "variance"
].get_support()

features_after_variance = original_features[
    variance_mask
]

duplicate_mask = logistic_pipeline.named_steps[
    "duplicates"
].get_support()

retained_features = features_after_variance[
    duplicate_mask
]

print("\n" + "=" * 60)
print("FEATURE PREPROCESSING SUMMARY")
print("=" * 60)

print(
    "Original features:",
    len(original_features)
)

print(
    "Constant features removed:",
    (~variance_mask).sum()
)

print(
    "Duplicate features removed:",
    (~duplicate_mask).sum()
)

print(
    "Final retained features:",
    len(retained_features)
)

pd.DataFrame({

    "feature": retained_features

}).to_csv(

    RESULTS_DIR / "retained_features.csv",

    index=False

)


# ==========================================================
# 9. GENERATE CLASSIFICATION PREDICTIONS
# ==========================================================

train_probabilities = logistic_pipeline.predict_proba(
    X_train
)[:, 1]

prediction_start = time.perf_counter()

test_probabilities = logistic_pipeline.predict_proba(
    X_test
)[:, 1]

prediction_time = (
    time.perf_counter() - prediction_start
)

train_predictions = (
    train_probabilities > CLASSIFICATION_THRESHOLD
).astype(int)

test_predictions = (
    test_probabilities > CLASSIFICATION_THRESHOLD
).astype(int)


# ==========================================================
# 10. CALCULATE PERFORMANCE METRICS
# ==========================================================

def calculate_metrics(
    y_true,
    predictions,
    probabilities
):

    cm = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1]
    )

    tn, fp, fn, tp = cm.ravel()

    return {

        "accuracy":
            accuracy_score(
                y_true, predictions
            ),

        "balanced_accuracy":
            balanced_accuracy_score(
                y_true, predictions
            ),

        "precision":
            precision_score(
                y_true, predictions,
                zero_division=0
            ),

        "sensitivity":
            recall_score(
                y_true, predictions,
                pos_label=1,
                zero_division=0
            ),

        "specificity":
            recall_score(
                y_true, predictions,
                pos_label=0,
                zero_division=0
            ),

        "f1_score":
            f1_score(
                y_true, predictions,
                zero_division=0
            ),

        "roc_auc":
            roc_auc_score(
                y_true, probabilities
            ),

        "average_precision":
            average_precision_score(
                y_true, probabilities
            ),

        "true_negatives": tn,

        "false_positives": fp,

        "false_negatives": fn,

        "true_positives": tp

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

print("\n" + "=" * 60)
print("LOGISTIC REGRESSION PERFORMANCE")
print("=" * 60)

print(metrics_df.round(4).to_string())


# ==========================================================
# 11. GENERALIZATION GAP
# ==========================================================

score_metrics = list(scoring.keys())

generalization_df = metrics_df.loc[
    score_metrics
].copy()

generalization_df["Generalization Gap"] = (

    generalization_df["Training"]

    - generalization_df["Testing"]

)

generalization_df.to_csv(

    RESULTS_DIR / "generalization_gap.csv"

)

print("\nGeneralization gaps:")

print(
    generalization_df.round(4).to_string()
)


# ==========================================================
# 12. MAJORITY-CLASS BASELINE
# ==========================================================

majority_class = int(
    y_train.mode().iloc[0]
)

majority_predictions = np.full(

    len(y_test),

    majority_class

)

majority_probabilities = np.full(

    len(y_test),

    float(majority_class)

)

majority_metrics = calculate_metrics(

    y_test,

    majority_predictions,

    majority_probabilities

)

comparison_df = pd.DataFrame({

    "Majority Class": majority_metrics,

    "Logistic Regression": test_metrics

})

comparison_df.index.name = "metric"

comparison_df.to_csv(

    RESULTS_DIR / "baseline_comparison.csv"

)

print("\n" + "=" * 60)
print("MAJORITY-CLASS BASELINE COMPARISON")
print("=" * 60)

print(
    comparison_df.round(4).to_string()
)


# ==========================================================
# 13. CROSS-VALIDATION AND TESTING COMPARISON
# ==========================================================

validation_metrics = cv_df.set_index(
    "metric"
)["validation_mean"]

validation_comparison = pd.DataFrame({

    "Cross-Validation": validation_metrics,

    "Final Training": pd.Series(train_metrics),

    "Final Testing": pd.Series(test_metrics)

}).loc[score_metrics]

validation_comparison.to_csv(

    RESULTS_DIR / "validation_testing_comparison.csv"

)

print("\n" + "=" * 60)
print("CROSS-VALIDATION VS FINAL TESTING")
print("=" * 60)

print(
    validation_comparison.round(4).to_string()
)


# ==========================================================
# 14. CLASSIFICATION REPORT
# ==========================================================

print("\n" + "=" * 60)
print("TESTING CLASSIFICATION REPORT")
print("=" * 60)

print(

    classification_report(

        y_test,

        test_predictions,

        labels=[0, 1],

        target_names=["Healthy", "Injured"],

        zero_division=0

    )

)

report_dict = classification_report(

    y_test,

    test_predictions,

    labels=[0, 1],

    target_names=["Healthy", "Injured"],

    output_dict=True,

    zero_division=0

)

pd.DataFrame(
    report_dict
).transpose().to_csv(

    RESULTS_DIR / "classification_report.csv"

)


# ==========================================================
# 15. CONFUSION MATRIX
# ==========================================================

cm = confusion_matrix(

    y_test,

    test_predictions,

    labels=[0, 1]

)

print("\n" + "=" * 60)
print("TESTING CONFUSION MATRIX")
print("=" * 60)

print(cm)

pd.DataFrame(

    cm,

    index=["Actual Healthy", "Actual Injured"],

    columns=["Predicted Healthy", "Predicted Injured"]

).to_csv(

    RESULTS_DIR / "confusion_matrix.csv"

)

plt.figure(figsize=(7, 6))

sns.heatmap(

    cm,

    annot=True,

    fmt="d",

    cmap="Blues",

    xticklabels=["Healthy", "Injured"],

    yticklabels=["Healthy", "Injured"]

)

plt.xlabel("Predicted Class")

plt.ylabel("Actual Class")

plt.title("Logistic Regression Confusion Matrix")

plt.tight_layout()

plt.savefig(

    RESULTS_DIR / "confusion_matrix.png",

    dpi=300

)

plt.close()


# ==========================================================
# 16. ROC CURVE
# ==========================================================

train_fpr, train_tpr, _ = roc_curve(

    y_train,

    train_probabilities

)

test_fpr, test_tpr, roc_thresholds = roc_curve(

    y_test,

    test_probabilities

)

pd.DataFrame({

    "false_positive_rate": test_fpr,

    "true_positive_rate": test_tpr,

    "threshold": roc_thresholds

}).to_csv(

    RESULTS_DIR / "roc_curve_data.csv",

    index=False

)

plt.figure(figsize=(8, 7))

plt.plot(

    train_fpr,

    train_tpr,

    linestyle="--",

    label=f"Training (AUC = {train_metrics['roc_auc']:.3f})"

)

plt.plot(

    test_fpr,

    test_tpr,

    linewidth=2,

    label=f"Testing (AUC = {test_metrics['roc_auc']:.3f})"

)

plt.plot(

    [0, 1],

    [0, 1],

    linestyle=":",

    color="gray",

    label="Random Classifier"

)

plt.xlabel("False Positive Rate")

plt.ylabel("True Positive Rate")

plt.title("Logistic Regression ROC Curve")

plt.legend()

plt.tight_layout()

plt.savefig(

    RESULTS_DIR / "roc_curve.png",

    dpi=300

)

plt.close()


# ==========================================================
# 17. PRECISION-RECALL CURVE
# ==========================================================

pr_precision, pr_recall, pr_thresholds = (
    precision_recall_curve(
        y_test,
        test_probabilities
    )
)

pd.DataFrame({

    "precision": pr_precision,

    "recall": pr_recall,

    "threshold": np.append(
        pr_thresholds,
        np.nan
    )

}).to_csv(

    RESULTS_DIR / "precision_recall_curve_data.csv",

    index=False

)

plt.figure(figsize=(8, 7))

plt.plot(

    pr_recall,

    pr_precision,

    linewidth=2,

    label=f"Logistic Regression (AP = {test_metrics['average_precision']:.3f})"

)

plt.axhline(

    y_test.mean(),

    linestyle="--",

    color="gray",

    label="Positive Class Prevalence"

)

plt.xlabel("Recall")

plt.ylabel("Precision")

plt.title("Logistic Regression Precision-Recall Curve")

plt.legend()

plt.tight_layout()

plt.savefig(

    RESULTS_DIR / "precision_recall_curve.png",

    dpi=300

)

plt.close()


# ==========================================================
# 18. TRAINING AND TESTING PERFORMANCE FIGURE
# ==========================================================

ax = validation_comparison.plot(

    kind="bar",

    figsize=(13, 7),

    width=0.8

)

ax.set_title(
    "Logistic Regression Classification Performance"
)

ax.set_ylabel("Score")

ax.set_ylim(0, 1.08)

for bars in ax.containers:

    ax.bar_label(
        bars,
        fmt="%.3f",
        fontsize=8
    )

plt.xticks(
    rotation=30,
    ha="right"
)

plt.tight_layout()

plt.savefig(

    RESULTS_DIR / "performance_comparison.png",

    dpi=300

)

plt.close()


# ==========================================================
# 19. LOGISTIC REGRESSION COEFFICIENT ANALYSIS
# ==========================================================

coefficients = classifier.coef_[0]

coefficient_df = pd.DataFrame({

    "feature": retained_features,

    "coefficient": coefficients,

    "absolute_coefficient": np.abs(coefficients),

    "odds_ratio": np.exp(coefficients)

})

coefficient_df["association_direction"] = np.where(

    coefficient_df["coefficient"] > 0,

    "Higher predicted injury odds",

    np.where(

        coefficient_df["coefficient"] < 0,

        "Lower predicted injury odds",

        "Neutral"

    )

)

coefficient_df = coefficient_df.sort_values(

    "absolute_coefficient",

    ascending=False

).reset_index(drop=True)

coefficient_df.insert(

    0,

    "rank",

    np.arange(
        1,
        len(coefficient_df) + 1
    )

)

coefficient_df.to_csv(

    RESULTS_DIR / "feature_coefficients.csv",

    index=False

)

print("\n" + "=" * 60)
print("TOP 20 LOGISTIC REGRESSION COEFFICIENTS")
print("=" * 60)

print(

    coefficient_df.head(20)

    .round(6)

    .to_string(index=False)

)

plot_df = coefficient_df.head(20).sort_values(
    "coefficient"
)

colors = np.where(

    plot_df["coefficient"] > 0,

    "indianred",

    "steelblue"

)

plt.figure(figsize=(11, 9))

plt.barh(

    plot_df["feature"],

    plot_df["coefficient"],

    color=colors

)

plt.axvline(
    0,
    color="black",
    linewidth=1
)

plt.xlabel("Standardized Logistic Regression Coefficient")

plt.ylabel("Biomechanical Feature")

plt.title("Top 20 Logistic Regression Coefficients")

plt.tight_layout()

plt.savefig(

    RESULTS_DIR / "feature_coefficients.png",

    dpi=300

)

plt.close()


# ==========================================================
# 20. SAVE INDIVIDUAL TEST PREDICTIONS
# ==========================================================

prediction_df = pd.DataFrame({

    "testing_row": np.arange(len(X_test)),

    "actual_label": y_test.to_numpy(),

    "predicted_label": test_predictions,

    "injured_probability": test_probabilities,

    "correct_prediction":
        y_test.to_numpy() == test_predictions

})

prediction_df.to_csv(

    RESULTS_DIR / "test_predictions.csv",

    index=False

)


# ==========================================================
# 21. COMPUTATIONAL PERFORMANCE
# ==========================================================

total_time = time.perf_counter() - experiment_start

pd.DataFrame([{

    "training_participants": len(X_train),

    "testing_participants": len(X_test),

    "original_features": len(original_features),

    "retained_features": len(retained_features),

    "cross_validation_time_seconds": cv_time,

    "training_time_seconds": training_time,

    "testing_prediction_time_seconds": prediction_time,

    "total_experiment_time_seconds": total_time

}]).to_csv(

    RESULTS_DIR / "computational_performance.csv",

    index=False

)


# ==========================================================
# 22. FINAL SUMMARY
# ==========================================================

print("\n" + "=" * 60)
print("LOGISTIC REGRESSION EVALUATION COMPLETE")
print("=" * 60)

print("\nTraining participants:", len(X_train))

print("Testing participants:", len(X_test))

print("Retained features:", len(retained_features))

print("\nFINAL TESTING METRICS")

for metric in score_metrics:

    print(
        f"{metric}: {test_metrics[metric]:.4f}"
    )

print("\nBALANCED ACCURACY COMPARISON")

print(

    f"Majority-class baseline: "
    f"{majority_metrics['balanced_accuracy']:.4f}"

)

print(

    f"Logistic Regression cross-validation: "
    f"{validation_metrics['balanced_accuracy']:.4f}"

)

print(

    f"Logistic Regression testing: "
    f"{test_metrics['balanced_accuracy']:.4f}"

)

print(

    "\nBalanced accuracy generalization gap: "

    f"{train_metrics['balanced_accuracy'] - test_metrics['balanced_accuracy']:.4f}"

)

print("\nCOMPUTATIONAL PERFORMANCE")

print(
    f"Cross-validation time: {cv_time:.4f} seconds"
)

print(
    f"Training time: {training_time:.4f} seconds"
)

print(
    f"Testing prediction time: {prediction_time:.4f} seconds"
)

print(
    f"Total experiment time: {total_time:.4f} seconds"
)

print("\nResults saved to:")

print(RESULTS_DIR)
