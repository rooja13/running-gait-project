
"""
Running Gait Analysis
CompE 510 - Machine Learning for Engineers

Final Random Forest Classification Model

Purpose:
    1. Load the finalized Random Forest configuration.
    2. Train the model on all training participants.
    3. Evaluate the model on the held-out testing dataset.
    4. Compare performance against the baseline Random Forest
       and majority-class classifier.
    5. Calculate impurity-based and permutation feature importance.
    6. Generate final figures and tables.
    7. Save the trained model and preprocessing pipeline.

Class labels:
    0 = Healthy
    1 = Injured
"""

from pathlib import Path
import time
import json
import platform

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import sklearn

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import VarianceThreshold, SelectFromModel
from sklearn.pipeline import Pipeline
from sklearn.inspection import permutation_importance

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
    classification_report
)


# ==========================================================
# 1. FILE PATHS AND CONFIGURATION
# ==========================================================

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data" / "processed"

BASELINE_DIR = (
    ROOT / "results" / "random_forest"
)

THRESHOLD_DIR = (
    ROOT / "results" / "random_forest_threshold_optimization"
)

RESULTS_DIR = (
    ROOT / "results" / "random_forest_final"
)

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42

PERMUTATION_REPEATS = 30

TOP_FEATURES_TO_PLOT = 20

sns.set_theme(style="whitegrid")


# ==========================================================
# 2. CUSTOM DUPLICATE FEATURE REMOVAL
# ==========================================================

class DuplicateFeatureRemover(
    BaseEstimator,
    TransformerMixin
):
    """
    Remove feature columns that are exactly identical
    to previously retained columns.

    Duplicate detection is fitted using training data only.
    """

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
# 3. CLASSIFICATION METRICS
# ==========================================================

def calculate_metrics(
    y_true,
    probabilities,
    threshold
):
    """
    Convert predicted injury scores into binary predictions
    using the finalized classification threshold.
    """

    predictions = (
        probabilities > threshold
    ).astype(int)

    cm = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1]
    )

    tn, fp, fn, tp = cm.ravel()

    specificity = (
        tn / (tn + fp)
        if (tn + fp) > 0
        else 0.0
    )

    metrics = {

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
            specificity,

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

    return metrics


# ==========================================================
# 4. CUSTOM PERMUTATION IMPORTANCE SCORER
# ==========================================================

class ThresholdBalancedAccuracyScorer:
    """
    Evaluate balanced accuracy using the finalized
    classification threshold rather than the default 0.50.
    """

    def __init__(self, threshold):

        self.threshold = threshold

    def __call__(self, estimator, X, y):

        probabilities = estimator.predict_proba(X)[:, 1]

        predictions = (
            probabilities > self.threshold
        ).astype(int)

        return balanced_accuracy_score(
            y,
            predictions
        )


# ==========================================================
# 5. MAIN PROGRAM
# ==========================================================

def main():

    experiment_start = time.perf_counter()

    print("\n" + "=" * 60)
    print("FINAL RANDOM FOREST CLASSIFICATION MODEL")
    print("=" * 60)


    # ======================================================
    # 6. LOAD FINAL MODEL CONFIGURATION
    # ======================================================

    with open(
        THRESHOLD_DIR / "best_model_configuration.json",
        "r"
    ) as file:

        configuration = json.load(file)

    model_name = configuration["model"]

    requested_features = configuration["requested_features"]

    classification_threshold = float(
        configuration["classification_threshold"]
    )

    classifier_params = configuration[
        "classifier_hyperparameters"
    ].copy()

    classifier_params["n_jobs"] = 1

    classifier_params["random_state"] = RANDOM_STATE

    assert 0 < classification_threshold < 1

    print("\nFinal model:", model_name)

    print("Requested features:", requested_features)

    print(
        "Classification threshold:",
        classification_threshold
    )

    print("\nFinal hyperparameters:")

    for parameter, value in classifier_params.items():

        print(f"{parameter}: {value}")


    # ======================================================
    # 7. LOAD TRAINING AND TESTING DATASETS
    # ======================================================

    X_train = pd.read_csv(
        DATA_DIR / "X_train.csv"
    )

    X_test = pd.read_csv(
        DATA_DIR / "X_test.csv"
    )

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

    assert len(X_train) == len(y_train)

    assert len(X_test) == len(y_test)

    assert len(train_metadata) == len(X_train)

    assert len(test_metadata) == len(X_test)

    assert X_train.columns.equals(X_test.columns)

    assert X_train.columns.is_unique

    assert y_train.isin([0, 1]).all()

    assert y_test.isin([0, 1]).all()

    assert y_train.nunique() == 2

    assert y_test.nunique() == 2

    assert all(
        pd.api.types.is_numeric_dtype(X_train[col])
        for col in X_train.columns
    )

    assert all(
        pd.api.types.is_numeric_dtype(X_test[col])
        for col in X_test.columns
    )

    # Verify that the metadata and predictor files
    # have identical row ordering.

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

    # Verify participant-level separation.

    assert train_metadata["sub_id"].is_unique

    assert test_metadata["sub_id"].is_unique

    overlapping_participants = set(
        train_metadata["sub_id"]
    ).intersection(
        set(test_metadata["sub_id"])
    )

    assert len(overlapping_participants) == 0

    print("\n" + "=" * 60)
    print("DATASET SUMMARY")
    print("=" * 60)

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

        for label, name in [
            (0, "Healthy"),
            (1, "Injured")
        ]:

            count = (labels == label).sum()

            print(
                f"{name}: {count} "
                f"({count / len(labels):.2%})"
            )


    # ======================================================
    # 8. CONSTRUCT FINAL RANDOM FOREST PIPELINE
    # ======================================================

    pipeline_steps = [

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

    if requested_features is not None:

        selector = SelectFromModel(

            estimator=RandomForestClassifier(
                **classifier_params
            ),

            threshold=-np.inf,

            max_features=int(requested_features)

        )

        pipeline_steps.append(
            ("feature_selection", selector)
        )

    else:

        pipeline_steps.append(
            ("feature_selection", "passthrough")
        )

    pipeline_steps.append(

        (
            "classifier",
            RandomForestClassifier(
                **classifier_params
            )
        )

    )

    final_model = Pipeline(pipeline_steps)


    # ======================================================
    # 9. TRAIN FINAL RANDOM FOREST
    # ======================================================

    print("\n" + "=" * 60)
    print("TRAINING FINAL RANDOM FOREST")
    print("=" * 60)

    training_start = time.perf_counter()

    final_model.fit(
        X_train,
        y_train
    )

    training_time = (
        time.perf_counter() - training_start
    )

    print("\nTraining complete.")

    print(
        f"Training time: {training_time:.4f} seconds"
    )


    # ======================================================
    # 10. RECOVER RETAINED FEATURE NAMES
    # ======================================================

    original_features = np.array(
        X_train.columns
    )

    variance_mask = final_model.named_steps[
        "variance"
    ].get_support()

    features_after_variance = original_features[
        variance_mask
    ]

    constant_features = original_features[
        ~variance_mask
    ]

    duplicate_mask = final_model.named_steps[
        "duplicates"
    ].get_support()

    features_after_duplicates = features_after_variance[
        duplicate_mask
    ]

    duplicate_features = features_after_variance[
        ~duplicate_mask
    ]

    selector = final_model.named_steps[
        "feature_selection"
    ]

    if isinstance(selector, str):

        retained_features = features_after_duplicates

    else:

        retained_features = features_after_duplicates[
            selector.get_support()
        ]

    print("\n" + "=" * 60)
    print("FINAL FEATURE SUMMARY")
    print("=" * 60)

    print(
        "Original features:",
        len(original_features)
    )

    print(
        "Constant features removed:",
        len(constant_features)
    )

    print(
        "Duplicate features removed:",
        len(duplicate_features)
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

    pd.DataFrame({

        "feature": constant_features

    }).to_csv(

        RESULTS_DIR / "removed_constant_features.csv",

        index=False

    )

    pd.DataFrame({

        "feature": duplicate_features

    }).to_csv(

        RESULTS_DIR / "removed_duplicate_features.csv",

        index=False

    )


    # ======================================================
    # 11. GENERATE TRAINING AND TESTING PREDICTIONS
    # ======================================================

    prediction_start = time.perf_counter()

    train_probabilities = final_model.predict_proba(
        X_train
    )[:, 1]

    train_prediction_time = (
        time.perf_counter() - prediction_start
    )

    prediction_start = time.perf_counter()

    test_probabilities = final_model.predict_proba(
        X_test
    )[:, 1]

    test_prediction_time = (
        time.perf_counter() - prediction_start
    )

    train_predictions = (
        train_probabilities > classification_threshold
    ).astype(int)

    test_predictions = (
        test_probabilities > classification_threshold
    ).astype(int)


    # ======================================================
    # 12. CALCULATE FINAL CLASSIFICATION METRICS
    # ======================================================

    train_metrics = calculate_metrics(

        y_train,

        train_probabilities,

        classification_threshold

    )

    test_metrics = calculate_metrics(

        y_test,

        test_probabilities,

        classification_threshold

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
    print("FINAL RANDOM FOREST PERFORMANCE")
    print("=" * 60)

    print(
        metrics_df.round(4).to_string()
    )

    score_metrics = [

        "accuracy",

        "balanced_accuracy",

        "precision",

        "sensitivity",

        "specificity",

        "f1_score",

        "roc_auc",

        "average_precision"

    ]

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


    # ======================================================
    # 13. MAJORITY-CLASS BASELINE
    # ======================================================

    majority_class = int(
        y_train.mode().iloc[0]
    )

    majority_probabilities = np.full(

        len(y_test),

        float(majority_class)

    )

    majority_metrics = calculate_metrics(

        y_test,

        majority_probabilities,

        threshold=0.50

    )

    print("\n" + "=" * 60)
    print("MAJORITY-CLASS BASELINE")
    print("=" * 60)

    print(
        "Majority class:",
        "Injured" if majority_class == 1 else "Healthy"
    )

    print(
        pd.Series(majority_metrics).round(4).to_string()
    )


    # ======================================================
    # 14. COMPARE WITH ORIGINAL RANDOM FOREST BASELINE
    # ======================================================

    baseline_metrics_df = pd.read_csv(

        BASELINE_DIR / "model_metrics.csv",

        index_col=0

    )

    baseline_test_metrics = baseline_metrics_df[
        "Testing"
    ]

    comparison_df = pd.DataFrame({

        "Majority Class":
            pd.Series(majority_metrics),

        "Original Random Forest":
            baseline_test_metrics,

        "Final Random Forest":
            pd.Series(test_metrics)

    })

    comparison_df.index.name = "metric"

    comparison_df["Improvement vs Original RF"] = (

        comparison_df["Final Random Forest"]

        - comparison_df["Original Random Forest"]

    )

    comparison_df.to_csv(

        RESULTS_DIR / "baseline_comparison.csv"

    )

    print("\n" + "=" * 60)
    print("FINAL TESTING PERFORMANCE COMPARISON")
    print("=" * 60)

    print(
        comparison_df.round(4).to_string()
    )


    # ======================================================
    # 15. COMPARE CROSS-VALIDATION AND TESTING PERFORMANCE
    # ======================================================

    validation_metrics = {

        "accuracy":
            configuration["validation_accuracy"],

        "balanced_accuracy":
            configuration["validation_balanced_accuracy"],

        "precision":
            configuration["validation_precision"],

        "sensitivity":
            configuration["validation_sensitivity"],

        "specificity":
            configuration["validation_specificity"],

        "f1_score":
            configuration["validation_f1"],

        "roc_auc":
            configuration["validation_roc_auc"]

    }

    validation_comparison = pd.DataFrame({

        "Cross-Validation":
            pd.Series(validation_metrics),

        "Final Training":
            pd.Series(train_metrics),

        "Final Testing":
            pd.Series(test_metrics)

    }).loc[list(validation_metrics.keys())]

    validation_comparison.index.name = "metric"

    validation_comparison["Testing Minus Validation"] = (

        validation_comparison["Final Testing"]

        - validation_comparison["Cross-Validation"]

    )

    validation_comparison.to_csv(

        RESULTS_DIR / "validation_testing_comparison.csv"

    )

    print("\n" + "=" * 60)
    print("CROSS-VALIDATION VS FINAL TESTING")
    print("=" * 60)

    print(
        validation_comparison.round(4).to_string()
    )


    # ======================================================
    # 16. CLASSIFICATION REPORT
    # ======================================================

    report = classification_report(

        y_test,

        test_predictions,

        labels=[0, 1],

        target_names=["Healthy", "Injured"],

        zero_division=0

    )

    print("\n" + "=" * 60)
    print("FINAL TESTING CLASSIFICATION REPORT")
    print("=" * 60)

    print(report)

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


    # ======================================================
    # 17. SAVE INDIVIDUAL TESTING PREDICTIONS
    # ======================================================

    prediction_df = pd.DataFrame({

        "testing_row":
            np.arange(len(X_test)),

        "sub_id":
            test_metadata["sub_id"].to_numpy(),

        "actual_label":
            y_test.to_numpy(),

        "predicted_label":
            test_predictions,

        "injured_probability":
            test_probabilities,

        "healthy_probability":
            1 - test_probabilities,

        "classification_threshold":
            classification_threshold,

        "correct_prediction":
            y_test.to_numpy() == test_predictions

    })

    prediction_df["actual_class"] = (

        prediction_df["actual_label"].map({

            0: "Healthy",

            1: "Injured"

        })

    )

    prediction_df["predicted_class"] = (

        prediction_df["predicted_label"].map({

            0: "Healthy",

            1: "Injured"

        })

    )

    prediction_df["classification_outcome"] = np.select(

        [

            (prediction_df["actual_label"] == 0)
            & (prediction_df["predicted_label"] == 0),

            (prediction_df["actual_label"] == 0)
            & (prediction_df["predicted_label"] == 1),

            (prediction_df["actual_label"] == 1)
            & (prediction_df["predicted_label"] == 0),

            (prediction_df["actual_label"] == 1)
            & (prediction_df["predicted_label"] == 1)

        ],

        [

            "True Negative",

            "False Positive",

            "False Negative",

            "True Positive"

        ],

        default="Unknown"

    )

    prediction_df.to_csv(

        RESULTS_DIR / "test_predictions.csv",

        index=False

    )


    # ======================================================
    # 18. CONFUSION MATRICES
    # ======================================================

    cm = confusion_matrix(

        y_test,

        test_predictions,

        labels=[0, 1]

    )

    normalized_cm = (

        cm.astype(float)

        / cm.sum(axis=1, keepdims=True)

    )

    print("\n" + "=" * 60)
    print("FINAL TESTING CONFUSION MATRIX")
    print("=" * 60)

    print("\n", cm)

    print(
        "\nTrue negatives:",
        cm[0, 0]
    )

    print(
        "False positives:",
        cm[0, 1]
    )

    print(
        "False negatives:",
        cm[1, 0]
    )

    print(
        "True positives:",
        cm[1, 1]
    )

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

        yticklabels=["Healthy", "Injured"],

        annot_kws={"size": 16}

    )

    plt.xlabel("Predicted Class")

    plt.ylabel("Actual Class")

    plt.title(

        "Final Random Forest Confusion Matrix\n"

        f"Testing Dataset (n = {len(y_test)})"

    )

    plt.tight_layout()

    plt.savefig(

        RESULTS_DIR / "confusion_matrix.png",

        dpi=300,

        bbox_inches="tight"

    )

    plt.close()

    plt.figure(figsize=(7, 6))

    sns.heatmap(

        normalized_cm,

        annot=True,

        fmt=".1%",

        cmap="Blues",

        vmin=0,

        vmax=1,

        xticklabels=["Healthy", "Injured"],

        yticklabels=["Healthy", "Injured"],

        annot_kws={"size": 16}

    )

    plt.xlabel("Predicted Class")

    plt.ylabel("Actual Class")

    plt.title(

        "Normalized Random Forest Confusion Matrix\n"

        "Testing Dataset"

    )

    plt.tight_layout()

    plt.savefig(

        RESULTS_DIR / "normalized_confusion_matrix.png",

        dpi=300,

        bbox_inches="tight"

    )

    plt.close()


    # ======================================================
    # 19. ROC CURVE
    # ======================================================

    train_fpr, train_tpr, _ = roc_curve(

        y_train,

        train_probabilities

    )

    test_fpr, test_tpr, test_roc_thresholds = roc_curve(

        y_test,

        test_probabilities

    )

    pd.DataFrame({

        "false_positive_rate": test_fpr,

        "true_positive_rate": test_tpr,

        "threshold": test_roc_thresholds

    }).to_csv(

        RESULTS_DIR / "roc_curve_data.csv",

        index=False

    )

    plt.figure(figsize=(8, 7))

    plt.plot(

        train_fpr,

        train_tpr,

        linestyle="--",

        linewidth=2,

        label=(

            f"Training "
            f"(AUC = {train_metrics['roc_auc']:.3f})"

        )

    )

    plt.plot(

        test_fpr,

        test_tpr,

        linewidth=2.5,

        label=(

            f"Testing "
            f"(AUC = {test_metrics['roc_auc']:.3f})"

        )

    )

    plt.scatter(

        1 - test_metrics["specificity"],

        test_metrics["sensitivity"],

        s=90,

        zorder=5,

        label=(

            f"Selected threshold "
            f"({classification_threshold:.2f})"

        )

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

    plt.title("Final Random Forest ROC Curve")

    plt.xlim(0, 1)

    plt.ylim(0, 1.02)

    plt.legend()

    plt.tight_layout()

    plt.savefig(

        RESULTS_DIR / "roc_curve.png",

        dpi=300,

        bbox_inches="tight"

    )

    plt.close()


    # ======================================================
    # 20. PRECISION-RECALL CURVE
    # ======================================================

    test_precision, test_recall, pr_thresholds = (

        precision_recall_curve(

            y_test,

            test_probabilities

        )

    )

    positive_prevalence = y_test.mean()

    pd.DataFrame({

        "precision": test_precision,

        "recall": test_recall,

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

        test_recall,

        test_precision,

        linewidth=2.5,

        label=(

            f"Random Forest "
            f"(AP = {test_metrics['average_precision']:.3f})"

        )

    )

    plt.axhline(

        positive_prevalence,

        linestyle="--",

        color="gray",

        label=(

            f"Class Prevalence "
            f"({positive_prevalence:.3f})"

        )

    )

    plt.scatter(

        test_metrics["sensitivity"],

        test_metrics["precision"],

        s=90,

        zorder=5,

        label=(

            f"Selected Threshold "
            f"({classification_threshold:.2f})"

        )

    )

    plt.xlabel("Recall")

    plt.ylabel("Precision")

    plt.title(

        "Final Random Forest Precision-Recall Curve"

    )

    plt.xlim(0, 1)

    plt.ylim(0, 1.02)

    plt.legend()

    plt.tight_layout()

    plt.savefig(

        RESULTS_DIR / "precision_recall_curve.png",

        dpi=300,

        bbox_inches="tight"

    )

    plt.close()


    # ======================================================
    # 21. TESTING PREDICTION SCORE DISTRIBUTIONS
    # ======================================================

    plt.figure(figsize=(10, 6))

    for label, name in [

        (0, "Healthy"),

        (1, "Injured")

    ]:

        scores = test_probabilities[
            y_test.to_numpy() == label
        ]

        plt.hist(

            scores,

            bins=np.linspace(0, 1, 26),

            density=True,

            alpha=0.5,

            label=name

        )

    plt.axvline(

        classification_threshold,

        linestyle="--",

        color="black",

        linewidth=2,

        label=(

            f"Classification Threshold "
            f"({classification_threshold:.2f})"

        )

    )

    plt.xlabel("Predicted Injury Score")

    plt.ylabel("Probability Density")

    plt.title(

        "Testing Prediction Score Distributions"

    )

    plt.xlim(0, 1)

    plt.legend()

    plt.tight_layout()

    plt.savefig(

        RESULTS_DIR / "score_distribution.png",

        dpi=300,

        bbox_inches="tight"

    )

    plt.close()


    # ======================================================
    # 22. TRAINING AND TESTING PERFORMANCE COMPARISON
    # ======================================================

    ax = metrics_df.loc[score_metrics].plot(

        kind="bar",

        figsize=(13, 7),

        width=0.75

    )

    ax.set_title(

        "Final Random Forest Training and Testing Performance"

    )

    ax.set_xlabel("Evaluation Metric")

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

        RESULTS_DIR / "training_testing_comparison.png",

        dpi=300,

        bbox_inches="tight"

    )

    plt.close()


    # ======================================================
    # 23. BASELINE CLASSIFIER COMPARISON FIGURE
    # ======================================================

    comparison_metrics = [

        "accuracy",

        "balanced_accuracy",

        "precision",

        "sensitivity",

        "specificity",

        "f1_score",

        "roc_auc"

    ]

    comparison_plot = comparison_df.loc[

        comparison_metrics,

        [

            "Majority Class",

            "Original Random Forest",

            "Final Random Forest"

        ]

    ]

    ax = comparison_plot.plot(

        kind="bar",

        figsize=(13, 7),

        width=0.85

    )

    ax.set_title(

        "Final Random Forest Testing Performance Comparison"

    )

    ax.set_xlabel("Evaluation Metric")

    ax.set_ylabel("Score")

    ax.set_ylim(0, 1.08)

    for bars in ax.containers:

        ax.bar_label(

            bars,

            fmt="%.3f",

            fontsize=7

        )

    plt.xticks(

        rotation=30,

        ha="right"

    )

    plt.tight_layout()

    plt.savefig(

        RESULTS_DIR / "baseline_comparison.png",

        dpi=300,

        bbox_inches="tight"

    )

    plt.close()


    # ======================================================
    # 24. CROSS-VALIDATION AND TESTING COMPARISON FIGURE
    # ======================================================

    ax = validation_comparison[[

        "Cross-Validation",

        "Final Training",

        "Final Testing"

    ]].plot(

        kind="bar",

        figsize=(13, 7),

        width=0.85

    )

    ax.set_title(

        "Random Forest Cross-Validation and Final Performance"

    )

    ax.set_xlabel("Evaluation Metric")

    ax.set_ylabel("Score")

    ax.set_ylim(0, 1.08)

    for bars in ax.containers:

        ax.bar_label(

            bars,

            fmt="%.3f",

            fontsize=7

        )

    plt.xticks(

        rotation=30,

        ha="right"

    )

    plt.tight_layout()

    plt.savefig(

        RESULTS_DIR / "validation_testing_comparison.png",

        dpi=300,

        bbox_inches="tight"

    )

    plt.close()


    # ======================================================
    # 25. IMPURITY-BASED FEATURE IMPORTANCE
    # ======================================================

    trained_classifier = final_model.named_steps[
        "classifier"
    ]

    impurity_importance_df = pd.DataFrame({

        "feature": retained_features,

        "importance":
            trained_classifier.feature_importances_

    })

    impurity_importance_df = (

        impurity_importance_df.sort_values(

            "importance",

            ascending=False

        ).reset_index(drop=True)

    )

    impurity_importance_df.insert(

        0,

        "rank",

        np.arange(
            1,
            len(impurity_importance_df) + 1
        )

    )

    impurity_importance_df.to_csv(

        RESULTS_DIR / "impurity_feature_importance.csv",

        index=False

    )

    print("\n" + "=" * 60)
    print("IMPURITY-BASED FEATURE IMPORTANCE")
    print("=" * 60)

    print(

        impurity_importance_df.head(20)

        .round(6)

        .to_string(index=False)

    )

    plot_df = (

        impurity_importance_df

        .head(TOP_FEATURES_TO_PLOT)

        .sort_values("importance")

    )

    plt.figure(figsize=(11, 9))

    plt.barh(

        plot_df["feature"],

        plot_df["importance"]

    )

    plt.xlabel("Mean Decrease in Impurity")

    plt.ylabel("Biomechanical Feature")

    plt.title(

        "Final Random Forest Feature Importance\n"

        "Top 20 Features"

    )

    plt.tight_layout()

    plt.savefig(

        RESULTS_DIR / "impurity_feature_importance.png",

        dpi=300,

        bbox_inches="tight"

    )

    plt.close()


    # ======================================================
    # 26. PERMUTATION FEATURE IMPORTANCE
    # ======================================================

    print("\n" + "=" * 60)
    print("PERMUTATION FEATURE IMPORTANCE")
    print("=" * 60)

    print(
        "Permutation repeats:",
        PERMUTATION_REPEATS
    )

    print(
        "Primary metric: Balanced Accuracy"
    )

    print(
        "Classification threshold:",
        classification_threshold
    )

    print(
        "Evaluation dataset: Testing"
    )

    print("\nCalculating permutation importance...")

    # Apply the already-fitted preprocessing pipeline.
    # Only retained features are passed to the classifier.

    preprocessing_pipeline = final_model[:-1]

    X_test_processed = preprocessing_pipeline.transform(
        X_test
    )

    assert X_test_processed.shape[1] == len(
        retained_features
    )

    threshold_scorer = ThresholdBalancedAccuracyScorer(

        classification_threshold

    )

    # Confirm that the scorer reproduces the final
    # testing balanced accuracy before permutation.

    reference_score = threshold_scorer(

        trained_classifier,

        X_test_processed,

        y_test

    )

    assert np.isclose(

        reference_score,

        test_metrics["balanced_accuracy"]

    )

    permutation_start = time.perf_counter()

    permutation_results = permutation_importance(

        trained_classifier,

        X_test_processed,

        y_test,

        scoring={

            "balanced_accuracy": threshold_scorer,

            "roc_auc": "roc_auc"

        },

        n_repeats=PERMUTATION_REPEATS,

        random_state=RANDOM_STATE,

        n_jobs=-1

    )

    permutation_time = (

        time.perf_counter() - permutation_start

    )

    ba_results = permutation_results[
        "balanced_accuracy"
    ]

    auc_results = permutation_results[
        "roc_auc"
    ]

    permutation_df = pd.DataFrame({

        "feature":
            retained_features,

        "balanced_accuracy_importance_mean":
            ba_results.importances_mean,

        "balanced_accuracy_importance_std":
            ba_results.importances_std,

        "roc_auc_importance_mean":
            auc_results.importances_mean,

        "roc_auc_importance_std":
            auc_results.importances_std

    })

    permutation_df = permutation_df.sort_values(

        "balanced_accuracy_importance_mean",

        ascending=False

    ).reset_index(drop=True)

    permutation_df.insert(

        0,

        "rank",

        np.arange(
            1,
            len(permutation_df) + 1
        )

    )

    permutation_df.to_csv(

        RESULTS_DIR / "permutation_feature_importance.csv",

        index=False

    )

    # Save individual permutation repeats.

    permutation_repeat_records = []

    for metric, result in permutation_results.items():

        for feature_index, feature in enumerate(
            retained_features
        ):

            for repeat_index, importance in enumerate(
                result.importances[feature_index]
            ):

                permutation_repeat_records.append({

                    "metric": metric,

                    "feature": feature,

                    "repeat": repeat_index + 1,

                    "importance": importance

                })

    pd.DataFrame(

        permutation_repeat_records

    ).to_csv(

        RESULTS_DIR / "permutation_importance_repeats.csv",

        index=False

    )

    print("\nPermutation importance complete.")

    print(

        f"Execution time: "
        f"{permutation_time:.2f} seconds"

    )

    print("\nTop 20 features:")

    print(

        permutation_df.head(20)

        .round(6)

        .to_string(index=False)

    )

    print(

        "\nFeatures with positive mean "
        "balanced accuracy importance:",

        (

            permutation_df[
                "balanced_accuracy_importance_mean"
            ] > 0

        ).sum()

    )


    # ======================================================
    # 27. PERMUTATION IMPORTANCE FIGURES
    # ======================================================

    for metric, metric_label in [

        ("balanced_accuracy", "Balanced Accuracy"),

        ("roc_auc", "ROC-AUC")

    ]:

        mean_column = f"{metric}_importance_mean"

        std_column = f"{metric}_importance_std"

        plot_df = (

            permutation_df

            .nlargest(
                TOP_FEATURES_TO_PLOT,
                mean_column
            )

            .sort_values(mean_column)

        )

        plt.figure(figsize=(11, 9))

        plt.barh(

            plot_df["feature"],

            plot_df[mean_column],

            xerr=plot_df[std_column],

            capsize=3,

            alpha=0.8

        )

        plt.axvline(

            0,

            linestyle="--",

            color="black"

        )

        plt.xlabel(

            f"Decrease in Testing {metric_label}"

        )

        plt.ylabel("Biomechanical Feature")

        plt.title(

            f"Permutation Feature Importance\n"

            f"{metric_label} ({PERMUTATION_REPEATS} Repeats)"

        )

        plt.tight_layout()

        plt.savefig(

            RESULTS_DIR

            / f"permutation_importance_{metric}.png",

            dpi=300,

            bbox_inches="tight"

        )

        plt.close()


    # ======================================================
    # 28. COMPARE IMPURITY AND PERMUTATION IMPORTANCE
    # ======================================================

    importance_comparison = (

        impurity_importance_df.rename(

            columns={

                "rank": "impurity_rank",

                "importance": "impurity_importance"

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

    importance_comparison["rank_difference"] = (

        importance_comparison["impurity_rank"]

        - importance_comparison["permutation_rank"]

    )

    importance_comparison = (

        importance_comparison.sort_values(

            "permutation_rank"

        )

    )

    importance_comparison.to_csv(

        RESULTS_DIR / "feature_importance_comparison.csv",

        index=False

    )

    rank_correlation = (

        importance_comparison[

            [

                "impurity_importance",

                "balanced_accuracy_importance_mean"

            ]

        ].corr(method="spearman").iloc[0, 1]

    )

    print("\n" + "=" * 60)
    print("FEATURE IMPORTANCE COMPARISON")
    print("=" * 60)

    print(

        f"Spearman rank correlation: "
        f"{rank_correlation:.4f}"

    )

    print(

        importance_comparison[[

            "feature",

            "impurity_rank",

            "permutation_rank",

            "impurity_importance",

            "balanced_accuracy_importance_mean"

        ]].head(20).round(6).to_string(index=False)

    )

    plt.figure(figsize=(9, 7))

    plt.scatter(

        importance_comparison["impurity_importance"],

        importance_comparison[
            "balanced_accuracy_importance_mean"
        ],

        alpha=0.7

    )

    for _, row in importance_comparison.head(5).iterrows():

        plt.annotate(

            row["feature"],

            (

                row["impurity_importance"],

                row["balanced_accuracy_importance_mean"]

            ),

            xytext=(5, 5),

            textcoords="offset points",

            fontsize=8

        )

    plt.axhline(

        0,

        linestyle="--",

        color="gray"

    )

    plt.xlabel("Impurity-Based Importance")

    plt.ylabel("Permutation Importance (Balanced Accuracy)")

    plt.title(

        "Comparison of Feature Importance Methods\n"

        f"Spearman Correlation = {rank_correlation:.3f}"

    )

    plt.tight_layout()

    plt.savefig(

        RESULTS_DIR / "feature_importance_comparison.png",

        dpi=300,

        bbox_inches="tight"

    )

    plt.close()


    # ======================================================
    # 29. COMBINE LEFT AND RIGHT FEATURE IMPORTANCE
    # ======================================================

    # Combine bilateral measurements to identify
    # important biomechanical feature categories.
    #
    # Summed impurity importance is descriptive.
    # Summed permutation importance is not equivalent
    # to jointly permuting correlated bilateral features.

    bilateral_df = importance_comparison.copy()

    bilateral_df["biomechanical_measurement"] = (

        bilateral_df["feature"].str.replace(

            r"^(left_|right_)",

            "",

            regex=True

        )

    )

    grouped_importance = (

        bilateral_df.groupby(

            "biomechanical_measurement",

            as_index=False

        ).agg(

            number_of_features=(

                "feature",

                "count"

            ),

            combined_impurity_importance=(

                "impurity_importance",

                "sum"

            ),

            summed_permutation_importance=(

                "balanced_accuracy_importance_mean",

                "sum"

            )

        )

    )

    grouped_importance = grouped_importance.sort_values(

        "combined_impurity_importance",

        ascending=False

    ).reset_index(drop=True)

    grouped_importance.to_csv(

        RESULTS_DIR / "bilateral_feature_importance.csv",

        index=False

    )

    print("\n" + "=" * 60)
    print("COMBINED BILATERAL FEATURE IMPORTANCE")
    print("=" * 60)

    print(

        grouped_importance.head(15)

        .round(6)

        .to_string(index=False)

    )

    plot_df = (

        grouped_importance.head(15)

        .sort_values("combined_impurity_importance")

    )

    plt.figure(figsize=(10, 8))

    plt.barh(

        plot_df["biomechanical_measurement"],

        plot_df["combined_impurity_importance"]

    )

    plt.xlabel("Combined Impurity-Based Importance")

    plt.ylabel("Biomechanical Measurement")

    plt.title(

        "Random Forest Bilateral Feature Importance\n"

        "Top 15 Biomechanical Measurements"

    )

    plt.tight_layout()

    plt.savefig(

        RESULTS_DIR / "bilateral_feature_importance.png",

        dpi=300,

        bbox_inches="tight"

    )

    plt.close()


    # ======================================================
    # 30. SAVE TRAINED MODEL
    # ======================================================

    # The threshold is stored separately because
    # Pipeline.predict() uses the default decision rule.
    #
    # For future predictions, use predict_proba()
    # and apply the saved threshold manually.

    model_bundle = {

        "pipeline":
            final_model,

        "classification_threshold":
            classification_threshold,

        "original_feature_names":
            list(X_train.columns),

        "retained_feature_names":
            list(retained_features),

        "configuration":
            configuration,

        "class_labels": {

            0: "Healthy",

            1: "Injured"

        }

    }

    joblib.dump(

        model_bundle,

        RESULTS_DIR / "final_random_forest_model.joblib",

        compress=3

    )

    print("\nTrained model saved successfully.")


    # ======================================================
    # 31. SAVE COMPUTATIONAL PERFORMANCE
    # ======================================================

    total_experiment_time = (

        time.perf_counter() - experiment_start

    )

    computational_df = pd.DataFrame([{

        "training_participants":
            len(X_train),

        "testing_participants":
            len(X_test),

        "original_features":
            len(original_features),

        "retained_features":
            len(retained_features),

        "number_of_trees":
            classifier_params["n_estimators"],

        "training_time_seconds":
            training_time,

        "training_prediction_time_seconds":
            train_prediction_time,

        "testing_prediction_time_seconds":
            test_prediction_time,

        "testing_prediction_time_per_participant_ms":

            test_prediction_time / len(X_test) * 1000,

        "permutation_importance_time_seconds":
            permutation_time,

        "permutation_repeats":
            PERMUTATION_REPEATS,

        "total_experiment_time_seconds":
            total_experiment_time,

        "python_version":
            platform.python_version(),

        "scikit_learn_version":
            sklearn.__version__,

        "operating_system":
            platform.system(),

        "processor_architecture":
            platform.machine()

    }])

    computational_df.to_csv(

        RESULTS_DIR / "computational_performance.csv",

        index=False

    )


    # ======================================================
    # 32. SAVE FINAL EXPERIMENT SUMMARY
    # ======================================================

    final_summary = {

        "model":
            model_name,

        "classification_threshold":
            classification_threshold,

        "training_participants":
            len(X_train),

        "testing_participants":
            len(X_test),

        "original_features":
            len(original_features),

        "retained_features":
            len(retained_features),

        "classifier_hyperparameters":
            classifier_params,

        "cross_validation_metrics": {

            key: float(value)

            for key, value in validation_metrics.items()

        },

        "training_metrics": {

            key: float(value)

            for key, value in train_metrics.items()

        },

        "testing_metrics": {

            key: float(value)

            for key, value in test_metrics.items()

        },

        "majority_class_metrics": {

            key: float(value)

            for key, value in majority_metrics.items()

        },

        "testing_dataset_evaluated":
            True,

        "permutation_repeats":
            PERMUTATION_REPEATS,

        "feature_importance_rank_correlation":

            float(rank_correlation)

            if np.isfinite(rank_correlation)

            else None,

        "training_time_seconds":
            training_time,

        "testing_prediction_time_seconds":
            test_prediction_time,

        "total_experiment_time_seconds":
            total_experiment_time

    }

    with open(

        RESULTS_DIR / "final_model_summary.json",

        "w"

    ) as file:

        json.dump(

            final_summary,

            file,

            indent=4

        )


    # ======================================================
    # 33. PRINT FINAL SUMMARY
    # ======================================================

    print("\n" + "=" * 60)
    print("FINAL RANDOM FOREST EVALUATION COMPLETE")
    print("=" * 60)

    print("\nFinal model:", model_name)

    print(
        "Retained features:",
        len(retained_features)
    )

    print(
        "Classification threshold:",
        classification_threshold
    )

    print(
        "Training participants:",
        len(X_train)
    )

    print(
        "Testing participants:",
        len(X_test)
    )

    print("\nFINAL TESTING METRICS")

    for metric in score_metrics:

        print(

            f"{metric}: "
            f"{test_metrics[metric]:.4f}"

        )

    print("\nBALANCED ACCURACY COMPARISON")

    print(

        f"Majority-class baseline: "
        f"{majority_metrics['balanced_accuracy']:.4f}"

    )

    print(

        f"Original Random Forest: "
        f"{baseline_test_metrics['balanced_accuracy']:.4f}"

    )

    print(

        f"Final cross-validation: "
        f"{validation_metrics['balanced_accuracy']:.4f}"

    )

    print(

        f"Final testing: "
        f"{test_metrics['balanced_accuracy']:.4f}"

    )

    improvement = (

        test_metrics["balanced_accuracy"]

        - baseline_test_metrics["balanced_accuracy"]

    )

    print(

        f"Testing improvement over original RF: "
        f"{improvement * 100:+.2f} percentage points"

    )

    print(

        "\nFinal balanced accuracy generalization gap: "

        f"{train_metrics['balanced_accuracy'] - test_metrics['balanced_accuracy']:.4f}"

    )

    print("\nCOMPUTATIONAL PERFORMANCE")

    print(

        f"Training time: "
        f"{training_time:.4f} seconds"

    )

    print(

        f"Testing prediction time: "
        f"{test_prediction_time:.4f} seconds"

    )

    print(

        f"Permutation importance time: "
        f"{permutation_time:.2f} seconds"

    )

    print(

        f"Total experiment time: "
        f"{total_experiment_time:.2f} seconds"

    )

    print("\nResults saved to:")

    print(RESULTS_DIR)

    print(

        "\nFinal testing is complete. "
        "Do not modify the model configuration "
        "based on these testing results."

    )


if __name__ == "__main__":

    main()
