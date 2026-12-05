
"""
Running Gait Analysis
CompE 510 - Machine Learning for Engineers

Random Forest Classification

Purpose:
    Identify injury-associated biomechanical patterns
    in runners using a Random Forest classifier.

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
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import VarianceThreshold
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
    confusion_matrix,
    classification_report,
    roc_curve
)

from sklearn.dummy import DummyClassifier


# ==========================================================
# 1. FILE PATHS AND CONFIGURATION
# ==========================================================

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data" / "processed"
RESULTS_DIR = ROOT / "results" / "random_forest"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
N_FOLDS = 5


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

print("\n" + "=" * 60)
print("RANDOM FOREST CLASSIFICATION")
print("=" * 60)

print("\nTraining predictors:", X_train.shape)
print("Testing predictors:", X_test.shape)
print("Training labels:", y_train.shape)
print("Testing labels:", y_test.shape)

assert len(X_train) == len(y_train)
assert len(X_test) == len(y_test)

assert X_train.columns.equals(X_test.columns)

assert y_train.isin([0, 1]).all()
assert y_test.isin([0, 1]).all()

print("\nMissing training values:",
      X_train.isna().sum().sum())

print("Missing testing values:",
      X_test.isna().sum().sum())


# ==========================================================
# 3. TRAINING CLASS DISTRIBUTION
# ==========================================================

print("\n" + "=" * 60)
print("TRAINING CLASS DISTRIBUTION")
print("=" * 60)

for label, name in [(0, "Healthy"), (1, "Injured")]:

    count = (y_train == label).sum()
    percentage = count / len(y_train) * 100

    print(f"{name}: {count} ({percentage:.2f}%)")


# ==========================================================
# 4. CUSTOM DUPLICATE FEATURE REMOVAL
# ==========================================================

class DuplicateFeatureRemover(
    BaseEstimator,
    TransformerMixin
):
    """
    Remove features that are exactly identical
    to previously retained features.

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
# 5. DEFINE RANDOM FOREST CLASSIFIER
# ==========================================================

rf_classifier = RandomForestClassifier(

    n_estimators=200,

    criterion="gini",

    max_depth=5,

    min_samples_split=10,

    min_samples_leaf=5,

    max_features="sqrt",

    bootstrap=True,

    class_weight="balanced",

    random_state=RANDOM_STATE,

    n_jobs=-1
)


# ==========================================================
# 6. CREATE PREPROCESSING AND MODEL PIPELINE
# ==========================================================

rf_pipeline = Pipeline([

    # Replace missing values using training medians.
    (
        "imputer",
        SimpleImputer(
            strategy="median",
            keep_empty_features=True
        )
    ),

    # Remove features with zero variance.
    (
        "variance",
        VarianceThreshold(threshold=0.0)
    ),

    # Remove exactly duplicated features.
    (
        "duplicates",
        DuplicateFeatureRemover()
    ),

    # Train Random Forest.
    (
        "classifier",
        rf_classifier
    )

])

print("\n" + "=" * 60)
print("RANDOM FOREST CONFIGURATION")
print("=" * 60)

print("Number of trees: 200")
print("Maximum tree depth: 5")
print("Minimum samples per split: 10")
print("Minimum samples per leaf: 5")
print("Maximum features: sqrt")
print("Class weighting: balanced")


# ==========================================================
# 7. STRATIFIED FIVE-FOLD CROSS-VALIDATION
# ==========================================================

cv = StratifiedKFold(

    n_splits=N_FOLDS,

    shuffle=True,

    random_state=RANDOM_STATE
)

scoring = {

    "accuracy": "accuracy",

    "balanced_accuracy": "balanced_accuracy",

    "precision": "precision",

    "recall": "recall",

    "f1": "f1",

    "roc_auc": "roc_auc"

}

print("\n" + "=" * 60)
print("FIVE-FOLD CROSS-VALIDATION")
print("=" * 60)

start_time = time.perf_counter()

cv_results = cross_validate(

    rf_pipeline,

    X_train,

    y_train,

    cv=cv,

    scoring=scoring,

    return_train_score=True,

    n_jobs=1,

    error_score="raise"
)

cv_time = time.perf_counter() - start_time

cv_summary = []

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

    cv_summary.append({

        "metric": metric,

        "training_mean": train_mean,

        "validation_mean": validation_mean,

        "validation_std": validation_std

    })

print(f"\nCross-validation time: {cv_time:.2f} s")

cv_summary_df = pd.DataFrame(cv_summary)

cv_summary_df.to_csv(

    RESULTS_DIR / "cross_validation_results.csv",

    index=False
)

pd.DataFrame(cv_results).to_csv(

    RESULTS_DIR / "cross_validation_folds.csv",

    index=False
)


# ==========================================================
# 8. TRAIN FINAL BASELINE RANDOM FOREST
# ==========================================================

print("\n" + "=" * 60)
print("TRAINING FINAL RANDOM FOREST")
print("=" * 60)

start_time = time.perf_counter()

rf_pipeline.fit(X_train, y_train)

training_time = time.perf_counter() - start_time

print(f"Training time: {training_time:.4f} s")


# ==========================================================
# 9. IDENTIFY RETAINED FEATURES
# ==========================================================

original_features = np.array(
    X_train.columns
)

variance_mask = rf_pipeline.named_steps[
    "variance"
].get_support()

features_after_variance = original_features[
    variance_mask
]

duplicate_mask = rf_pipeline.named_steps[
    "duplicates"
].get_support()

final_features = features_after_variance[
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
# 10. GENERATE PREDICTIONS
# ==========================================================

start_time = time.perf_counter()

y_train_pred = rf_pipeline.predict(
    X_train
)

y_test_pred = rf_pipeline.predict(
    X_test
)

prediction_time = time.perf_counter() - start_time

# Probability assigned to the injured class.
y_train_prob = rf_pipeline.predict_proba(
    X_train
)[:, 1]

y_test_prob = rf_pipeline.predict_proba(
    X_test
)[:, 1]

print(
    f"\nPrediction time: "
    f"{prediction_time:.4f} s"
)


# ==========================================================
# 11. MODEL PERFORMANCE METRICS
# ==========================================================

def calculate_metrics(
    y_true,
    y_pred,
    y_prob
):

    cm = confusion_matrix(

        y_true,

        y_pred,

        labels=[0, 1]
    )

    tn, fp, fn, tp = cm.ravel()

    specificity = (
        tn / (tn + fp)
        if (tn + fp) > 0
        else 0
    )

    return {

        "accuracy": accuracy_score(
            y_true, y_pred
        ),

        "balanced_accuracy":
            balanced_accuracy_score(
                y_true, y_pred
            ),

        "precision": precision_score(
            y_true, y_pred,
            zero_division=0
        ),

        "sensitivity": recall_score(
            y_true, y_pred,
            zero_division=0
        ),

        "specificity": specificity,

        "f1_score": f1_score(
            y_true, y_pred,
            zero_division=0
        ),

        "roc_auc": roc_auc_score(
            y_true, y_prob
        ),

        "true_negatives": tn,

        "false_positives": fp,

        "false_negatives": fn,

        "true_positives": tp

    }


train_metrics = calculate_metrics(

    y_train,

    y_train_pred,

    y_train_prob
)

test_metrics = calculate_metrics(

    y_test,

    y_test_pred,

    y_test_prob
)

metrics_df = pd.DataFrame({

    "Training": train_metrics,

    "Testing": test_metrics

})

print("\n" + "=" * 60)
print("RANDOM FOREST PERFORMANCE")
print("=" * 60)

print(metrics_df.round(4))

metrics_df.to_csv(

    RESULTS_DIR / "model_metrics.csv"
)


# ==========================================================
# 12. MAJORITY-CLASS BASELINE COMPARISON
# ==========================================================

dummy = DummyClassifier(

    strategy="most_frequent"
)

dummy.fit(X_train, y_train)

dummy_pred = dummy.predict(X_test)

dummy_prob = dummy.predict_proba(
    X_test
)[:, 1]

dummy_metrics = calculate_metrics(

    y_test,

    dummy_pred,

    dummy_prob
)

comparison_df = pd.DataFrame({

    "Majority_Class": dummy_metrics,

    "Random_Forest": test_metrics

})

print("\n" + "=" * 60)
print("MAJORITY-CLASS BASELINE COMPARISON")
print("=" * 60)

print(comparison_df.round(4))

comparison_df.to_csv(

    RESULTS_DIR / "baseline_comparison.csv"
)


# ==========================================================
# 13. CLASSIFICATION REPORT
# ==========================================================

print("\n" + "=" * 60)
print("TESTING CLASSIFICATION REPORT")
print("=" * 60)

print(

    classification_report(

        y_test,

        y_test_pred,

        labels=[0, 1],

        target_names=[
            "Healthy",
            "Injured"
        ],

        zero_division=0
    )

)

report = classification_report(

    y_test,

    y_test_pred,

    labels=[0, 1],

    target_names=[
        "Healthy",
        "Injured"
    ],

    output_dict=True,

    zero_division=0
)

pd.DataFrame(report).transpose().to_csv(

    RESULTS_DIR / "classification_report.csv"
)


# ==========================================================
# 14. CONFUSION MATRIX
# ==========================================================

cm = confusion_matrix(

    y_test,

    y_test_pred,

    labels=[0, 1]
)

plt.figure(figsize=(7, 6))

sns.heatmap(

    cm,

    annot=True,

    fmt="d",

    cmap="Blues",

    xticklabels=[
        "Healthy",
        "Injured"
    ],

    yticklabels=[
        "Healthy",
        "Injured"
    ],

    cbar=False,

    annot_kws={"size": 16}
)

plt.title("Random Forest Confusion Matrix")

plt.xlabel("Predicted Class")

plt.ylabel("Actual Class")

plt.tight_layout()

plt.savefig(

    RESULTS_DIR / "confusion_matrix.png",

    dpi=300,

    bbox_inches="tight"
)

plt.close()


# ==========================================================
# 15. ROC CURVE
# ==========================================================

fpr, tpr, thresholds = roc_curve(

    y_test,

    y_test_prob
)

auc_score = roc_auc_score(

    y_test,

    y_test_prob
)

plt.figure(figsize=(7, 6))

plt.plot(

    fpr,

    tpr,

    linewidth=2,

    label=f"Random Forest (AUC = {auc_score:.3f})"
)

plt.plot(

    [0, 1],

    [0, 1],

    linestyle="--",

    color="gray",

    label="Random classifier"
)

plt.xlabel("False Positive Rate")

plt.ylabel("True Positive Rate")

plt.title("Random Forest ROC Curve")

plt.xlim(0, 1)

plt.ylim(0, 1.02)

plt.legend(loc="lower right")

plt.grid(alpha=0.3)

plt.tight_layout()

plt.savefig(

    RESULTS_DIR / "roc_curve.png",

    dpi=300,

    bbox_inches="tight"
)

plt.close()


# ==========================================================
# 16. RANDOM FOREST FEATURE IMPORTANCE
# ==========================================================

trained_rf = rf_pipeline.named_steps[
    "classifier"
]

importance_df = pd.DataFrame({

    "feature": final_features,

    "importance":
        trained_rf.feature_importances_

})

importance_df = importance_df.sort_values(

    by="importance",

    ascending=False

).reset_index(drop=True)

importance_df.to_csv(

    RESULTS_DIR / "feature_importance.csv",

    index=False
)

print("\n" + "=" * 60)
print("TOP 15 BIOMECHANICAL FEATURES")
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

plt.title("Random Forest: Top 15 Features")

plt.tight_layout()

plt.savefig(

    RESULTS_DIR / "feature_importance.png",

    dpi=300,

    bbox_inches="tight"
)

plt.close()


# ==========================================================
# 17. TRAINING VS TESTING PERFORMANCE
# ==========================================================

plot_metrics = [

    "accuracy",

    "balanced_accuracy",

    "precision",

    "sensitivity",

    "specificity",

    "f1_score",

    "roc_auc"

]

plot_df = metrics_df.loc[plot_metrics]

ax = plot_df.plot(

    kind="bar",

    figsize=(11, 6),

    width=0.75
)

ax.set_title(
    "Random Forest Training vs Testing Performance"
)

ax.set_ylabel("Score")

ax.set_xlabel("Evaluation Metric")

ax.set_ylim(0, 1.1)

plt.xticks(rotation=30, ha="right")

for container in ax.containers:

    ax.bar_label(

        container,

        fmt="%.2f",

        fontsize=8
    )

plt.legend()

plt.tight_layout()

plt.savefig(

    RESULTS_DIR / "training_testing_comparison.png",

    dpi=300,

    bbox_inches="tight"
)

plt.close()


# ==========================================================
# 18. SAVE TESTING PREDICTIONS
# ==========================================================

predictions_df = pd.DataFrame({

    "actual_label": y_test.to_numpy(),

    "predicted_label": y_test_pred,

    "injured_probability": y_test_prob

})

predictions_df["correct_prediction"] = (

    predictions_df["actual_label"]
    == predictions_df["predicted_label"]
)

predictions_df.to_csv(

    RESULTS_DIR / "test_predictions.csv",

    index=False
)


# ==========================================================
# 19. SAVE COMPUTATIONAL PERFORMANCE
# ==========================================================

timing_df = pd.DataFrame({

    "operation": [

        "cross_validation",

        "final_training",

        "train_and_test_prediction"

    ],

    "time_seconds": [

        cv_time,

        training_time,

        prediction_time

    ]

})

timing_df.to_csv(

    RESULTS_DIR / "computational_performance.csv",

    index=False
)


# ==========================================================
# 20. FINAL SUMMARY
# ==========================================================

print("\n" + "=" * 60)
print("RANDOM FOREST IMPLEMENTATION COMPLETE")
print("=" * 60)

print(
    f"\nTesting accuracy: "
    f"{test_metrics['accuracy']:.4f}"
)

print(
    f"Testing balanced accuracy: "
    f"{test_metrics['balanced_accuracy']:.4f}"
)

print(
    f"Testing F1-score: "
    f"{test_metrics['f1_score']:.4f}"
)

print(
    f"Testing ROC-AUC: "
    f"{test_metrics['roc_auc']:.4f}"
)

print(
    f"\nFinal retained features: "
    f"{len(final_features)}"
)

print(f"\nResults saved to:\n{RESULTS_DIR}")
