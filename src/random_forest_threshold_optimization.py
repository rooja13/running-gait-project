
"""
Running Gait Analysis
CompE 510 - Machine Learning for Engineers

Random Forest Classification Threshold Optimization

Purpose:
    Compare the optimized Random Forest using
    all available features and the top 20 features.

    Generate out-of-fold prediction scores using
    stratified five-fold cross-validation.

    Investigate classification thresholds from
    0.10 to 0.90.

    Select the model and threshold that maximize
    mean validation balanced accuracy.

    The testing dataset is not loaded or evaluated.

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

from sklearn.feature_selection import (
    VarianceThreshold,
    SelectFromModel
)

from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve,
    confusion_matrix
)


# ==========================================================
# 1. FILE PATHS AND CONFIGURATION
# ==========================================================

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data" / "processed"

BASELINE_DIR = (
    ROOT / "results" / "random_forest"
)

OPTIMIZED_DIR = (
    ROOT / "results" / "random_forest_optimized"
)

FEATURE_SELECTION_DIR = (
    ROOT / "results" / "random_forest_feature_selection"
)

RESULTS_DIR = (
    ROOT / "results" / "random_forest_threshold_optimization"
)

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42

N_FOLDS = 5

DEFAULT_THRESHOLD = 0.50

THRESHOLDS = np.round(
    np.linspace(0.10, 0.90, 81),
    decimals=2
)

PRIMARY_METRIC = "balanced_accuracy"

MODEL_CONFIGURATIONS = {

    "All Features": None,

    "Top 20": 20

}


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
print("RANDOM FOREST THRESHOLD OPTIMIZATION")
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

    loaded_params = json.load(file)

# Accept either plain parameter names or
# pipeline-prefixed parameter names.

optimized_params = {

    key.replace("classifier__", ""): value

    for key, value in loaded_params.items()

}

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

    Duplicate detection is fitted using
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
# 5. CREATE RANDOM FOREST PIPELINE
# ==========================================================

def create_pipeline(n_features):
    """
    Create the optimized Random Forest pipeline.

    n_features = None:
        Retain all nonconstant and nonduplicate
        biomechanical features.

    n_features = 20:
        Select the top 20 features using
        Random Forest feature importance.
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

        selector_rf = RandomForestClassifier(
            **optimized_params
        )

        selector = SelectFromModel(

            estimator=selector_rf,

            threshold=-np.inf,

            max_features=n_features

        )

        steps.append(

            (
                "feature_selection",
                selector
            )

        )

    else:

        steps.append(

            (
                "feature_selection",
                "passthrough"
            )

        )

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
# 6. RECOVER RETAINED FEATURE NAMES
# ==========================================================

def get_selected_features(
    fitted_pipeline,
    original_columns
):

    features = np.array(
        original_columns
    )

    variance_mask = fitted_pipeline.named_steps[
        "variance"
    ].get_support()

    features = features[
        variance_mask
    ]

    duplicate_mask = fitted_pipeline.named_steps[
        "duplicates"
    ].get_support()

    features = features[
        duplicate_mask
    ]

    selector = fitted_pipeline.named_steps[
        "feature_selection"
    ]

    if not isinstance(selector, str):

        features = features[
            selector.get_support()
        ]

    return features


# ==========================================================
# 7. DEFINE CLASSIFICATION METRICS
# ==========================================================

def calculate_metrics(
    y_true,
    probabilities,
    threshold
):
    """
    Convert predicted injury scores into
    binary classifications and calculate
    performance metrics.

    Exact threshold ties are assigned to
    class 0, matching Random Forest's default
    binary prediction behavior at 0.50.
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
                y_true,
                predictions
            ),

        "balanced_accuracy":
            balanced_accuracy_score(
                y_true,
                predictions
            ),

        "precision":
            precision_score(
                y_true,
                predictions,
                zero_division=0
            ),

        "sensitivity":
            recall_score(
                y_true,
                predictions,
                pos_label=1,
                zero_division=0
            ),

        "specificity":
            specificity,

        "f1":
            f1_score(
                y_true,
                predictions,
                zero_division=0
            ),

        "roc_auc":
            roc_auc_score(
                y_true,
                probabilities
            ),

        "true_negatives":
            tn,

        "false_positives":
            fp,

        "false_negatives":
            fn,

        "true_positives":
            tp

    }

    return metrics


METRIC_NAMES = [

    "accuracy",

    "balanced_accuracy",

    "precision",

    "sensitivity",

    "specificity",

    "f1",

    "roc_auc"

]


# ==========================================================
# 8. DEFINE CROSS-VALIDATION PARTITIONS
# ==========================================================

cv = StratifiedKFold(

    n_splits=N_FOLDS,

    shuffle=True,

    random_state=RANDOM_STATE

)

# Generate the partitions once so that both
# model configurations use identical folds.

cv_splits = list(

    cv.split(
        X_train,
        y_train
    )

)

print("\n" + "=" * 60)
print("THRESHOLD OPTIMIZATION CONFIGURATION")
print("=" * 60)

print("Model configurations:", MODEL_CONFIGURATIONS)

print("Cross-validation folds:", N_FOLDS)

print("Minimum threshold:", THRESHOLDS.min())

print("Maximum threshold:", THRESHOLDS.max())

print("Number of thresholds:", len(THRESHOLDS))

print(
    "Total model-threshold combinations:",
    len(MODEL_CONFIGURATIONS) * len(THRESHOLDS)
)

print("Primary metric:", PRIMARY_METRIC)


# ==========================================================
# 9. GENERATE OUT-OF-FOLD PREDICTION SCORES
# ==========================================================

all_oof_predictions = []

all_fold_threshold_results = []

all_threshold_results = []

all_selected_features = []

model_times = []

experiment_start = time.perf_counter()

for model_name, n_features in MODEL_CONFIGURATIONS.items():

    print("\n" + "=" * 60)

    print(f"MODEL CONFIGURATION: {model_name}")

    print("=" * 60)

    model_start = time.perf_counter()

    oof_probabilities = np.full(

        len(X_train),

        np.nan

    )

    oof_fold_numbers = np.zeros(

        len(X_train),

        dtype=int

    )

    validation_counts = np.zeros(

        len(X_train),

        dtype=int

    )

    model_fold_records = []

    # ------------------------------------------------------
    # 9.1 Train and evaluate each cross-validation fold
    # ------------------------------------------------------

    for fold_number, (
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

        pipeline = create_pipeline(
            n_features
        )

        fold_start = time.perf_counter()

        pipeline.fit(

            X_fold_train,

            y_fold_train

        )

        fit_time = (

            time.perf_counter() - fold_start

        )

        # Prediction scores for validation
        # participants not used during fitting.

        validation_probabilities = (

            pipeline.predict_proba(
                X_fold_validation
            )[:, 1]

        )

        # Training predictions are retained
        # for descriptive generalization gaps.

        training_probabilities = (

            pipeline.predict_proba(
                X_fold_train
            )[:, 1]

        )

        oof_probabilities[
            validation_indices
        ] = validation_probabilities

        oof_fold_numbers[
            validation_indices
        ] = fold_number

        validation_counts[
            validation_indices
        ] += 1

        selected_features = get_selected_features(

            pipeline,

            X_train.columns

        )

        for feature in selected_features:

            all_selected_features.append({

                "model": model_name,

                "fold": fold_number,

                "feature": feature

            })

        default_metrics = calculate_metrics(

            y_fold_validation,

            validation_probabilities,

            DEFAULT_THRESHOLD

        )

        print(f"\nFold {fold_number}")

        print(
            "Training participants:",
            len(train_indices)
        )

        print(
            "Validation participants:",
            len(validation_indices)
        )

        print(
            "Retained features:",
            len(selected_features)
        )

        print(
            f"Default balanced accuracy: "
            f"{default_metrics['balanced_accuracy']:.4f}"
        )

        print(
            f"Validation ROC-AUC: "
            f"{default_metrics['roc_auc']:.4f}"
        )

        print(
            f"Fit time: {fit_time:.4f} s"
        )

        # --------------------------------------------------
        # 9.2 Evaluate every classification threshold
        # --------------------------------------------------

        for threshold in THRESHOLDS:

            train_metrics = calculate_metrics(

                y_fold_train,

                training_probabilities,

                threshold

            )

            validation_metrics = calculate_metrics(

                y_fold_validation,

                validation_probabilities,

                threshold

            )

            record = {

                "model": model_name,

                "fold": fold_number,

                "threshold": float(threshold),

                "retained_features":
                    len(selected_features)

            }

            for metric in train_metrics:

                record[
                    f"train_{metric}"
                ] = train_metrics[metric]

                record[
                    f"validation_{metric}"
                ] = validation_metrics[metric]

            model_fold_records.append(
                record
            )

            all_fold_threshold_results.append(
                record
            )

    # Verify that every training participant
    # received exactly one validation prediction.

    assert not np.isnan(
        oof_probabilities
    ).any()

    assert np.all(
        validation_counts == 1
    )

    assert np.all(
        oof_fold_numbers > 0
    )

    print("\nOut-of-fold prediction validation passed.")

    print(
        "Participants with predictions:",
        len(oof_probabilities)
    )

    # ------------------------------------------------------
    # 9.3 Save out-of-fold prediction scores
    # ------------------------------------------------------

    model_oof_df = pd.DataFrame({

        "model":
            model_name,

        "training_row":
            np.arange(len(X_train)),

        "fold":
            oof_fold_numbers,

        "actual_label":
            y_train.to_numpy(),

        "injured_probability":
            oof_probabilities,

        "default_prediction":
            (
                oof_probabilities
                > DEFAULT_THRESHOLD
            ).astype(int)

    })

    all_oof_predictions.append(
        model_oof_df
    )

    model_fold_df = pd.DataFrame(
        model_fold_records
    )

    # ------------------------------------------------------
    # 9.4 Aggregate metrics across folds
    # ------------------------------------------------------

    for threshold in THRESHOLDS:

        threshold_df = model_fold_df.loc[

            np.isclose(

                model_fold_df["threshold"],

                threshold

            )

        ]

        summary = {

            "model": model_name,

            "threshold": float(threshold),

            "retained_features_mean":
                threshold_df[
                    "retained_features"
                ].mean()

        }

        for metric in METRIC_NAMES:

            train_mean = threshold_df[
                f"train_{metric}"
            ].mean()

            validation_mean = threshold_df[
                f"validation_{metric}"
            ].mean()

            validation_std = threshold_df[
                f"validation_{metric}"
            ].std(ddof=0)

            summary[
                f"train_{metric}"
            ] = train_mean

            summary[
                f"validation_{metric}"
            ] = validation_mean

            summary[
                f"std_{metric}"
            ] = validation_std

            summary[
                f"gap_{metric}"
            ] = train_mean - validation_mean

        # Also calculate pooled out-of-fold metrics
        # using all 928 validation predictions.

        pooled_metrics = calculate_metrics(

            y_train,

            oof_probabilities,

            threshold

        )

        for metric, value in pooled_metrics.items():

            summary[
                f"pooled_{metric}"
            ] = value

        all_threshold_results.append(
            summary
        )

    model_elapsed = (

        time.perf_counter() - model_start

    )

    model_times.append({

        "model": model_name,

        "time_seconds": model_elapsed

    })

    print(
        f"\nModel experiment time: "
        f"{model_elapsed:.2f} seconds"
    )


total_experiment_time = (

    time.perf_counter() - experiment_start

)


# ==========================================================
# 10. SAVE COMPLETE EXPERIMENT RESULTS
# ==========================================================

threshold_results_df = pd.DataFrame(
    all_threshold_results
)

threshold_results_df.to_csv(

    RESULTS_DIR / "threshold_results.csv",

    index=False

)

fold_results_df = pd.DataFrame(
    all_fold_threshold_results
)

fold_results_df.to_csv(

    RESULTS_DIR / "threshold_results_by_fold.csv",

    index=False

)

oof_predictions_df = pd.concat(

    all_oof_predictions,

    ignore_index=True

)

oof_predictions_df.to_csv(

    RESULTS_DIR / "out_of_fold_predictions.csv",

    index=False

)

selected_features_df = pd.DataFrame(
    all_selected_features
)

selected_features_df.to_csv(

    RESULTS_DIR / "selected_features_by_fold.csv",

    index=False

)


# ==========================================================
# 11. FIND THE OPTIMAL THRESHOLD FOR EACH MODEL
# ==========================================================

best_model_records = []

comparison_records = []

for model_name in MODEL_CONFIGURATIONS:

    model_results = threshold_results_df.loc[

        threshold_results_df["model"]
        == model_name

    ].copy()

    default_result = model_results.loc[

        np.isclose(

            model_results["threshold"],

            DEFAULT_THRESHOLD

        )

    ].iloc[0]

    # Select the threshold maximizing mean
    # validation balanced accuracy.
    #
    # If thresholds are tied, prefer the
    # threshold closest to 0.50.

    model_results["distance_from_default"] = (

        model_results["threshold"]
        - DEFAULT_THRESHOLD

    ).abs()

    best_result = model_results.sort_values(

        by=[

            "validation_balanced_accuracy",

            "distance_from_default",

            "threshold"

        ],

        ascending=[

            False,

            True,

            True

        ]

    ).iloc[0]

    best_model_records.append(
        best_result.to_dict()
    )

    print("\n" + "=" * 60)

    print(f"OPTIMAL THRESHOLD: {model_name}")

    print("=" * 60)

    print(
        f"\nDefault threshold: "
        f"{DEFAULT_THRESHOLD:.2f}"
    )

    print(
        f"Optimal threshold: "
        f"{best_result['threshold']:.2f}"
    )

    print(
        f"Default balanced accuracy: "
        f"{default_result['validation_balanced_accuracy']:.4f}"
    )

    print(
        f"Optimized balanced accuracy: "
        f"{best_result['validation_balanced_accuracy']:.4f}"
    )

    improvement = (

        best_result[
            "validation_balanced_accuracy"
        ]

        - default_result[
            "validation_balanced_accuracy"
        ]

    )

    print(
        f"Balanced accuracy improvement: "
        f"{improvement * 100:+.2f} percentage points"
    )

    for threshold_type, result in [

        ("Default", default_result),

        ("Optimized", best_result)

    ]:

        record = {

            "model":
                model_name,

            "threshold_type":
                threshold_type,

            "configuration":
                f"{model_name} - {threshold_type}",

            "threshold":
                result["threshold"],

            "retained_features":
                result["retained_features_mean"]

        }

        for metric in METRIC_NAMES:

            record[
                f"validation_{metric}"
            ] = result[
                f"validation_{metric}"
            ]

            record[
                f"train_{metric}"
            ] = result[
                f"train_{metric}"
            ]

            record[
                f"std_{metric}"
            ] = result[
                f"std_{metric}"
            ]

            record[
                f"gap_{metric}"
            ] = result[
                f"gap_{metric}"
            ]

        comparison_records.append(
            record
        )


# ==========================================================
# 12. COMPARE ALL FOUR CONFIGURATIONS
# ==========================================================

comparison_df = pd.DataFrame(
    comparison_records
)

comparison_df.to_csv(

    RESULTS_DIR / "model_threshold_comparison.csv",

    index=False

)

ranked_comparison = comparison_df.sort_values(

    by=[

        "validation_balanced_accuracy",

        "retained_features"

    ],

    ascending=[

        False,

        True

    ]

).reset_index(drop=True)

ranked_comparison.insert(

    0,

    "rank",

    np.arange(
        1,
        len(ranked_comparison) + 1
    )

)

ranked_comparison.to_csv(

    RESULTS_DIR / "ranked_configurations.csv",

    index=False

)

print("\n" + "=" * 60)
print("MODEL AND THRESHOLD COMPARISON")
print("=" * 60)

display_columns = [

    "rank",

    "configuration",

    "threshold",

    "retained_features",

    "validation_accuracy",

    "validation_balanced_accuracy",

    "validation_sensitivity",

    "validation_specificity",

    "validation_f1",

    "validation_roc_auc"

]

print(

    ranked_comparison[
        display_columns
    ].round(4).to_string(index=False)

)


# ==========================================================
# 13. SELECT BEST MODEL CONFIGURATION
# ==========================================================

best_models_df = pd.DataFrame(
    best_model_records
)

best_models_df = best_models_df.sort_values(

    by=[

        "validation_balanced_accuracy",

        "retained_features_mean"

    ],

    ascending=[

        False,

        True

    ]

).reset_index(drop=True)

best_models_df.to_csv(

    RESULTS_DIR / "best_threshold_by_model.csv",

    index=False

)

best_model = best_models_df.iloc[0]

best_model_name = best_model["model"]

best_threshold = float(
    best_model["threshold"]
)

best_n_features = MODEL_CONFIGURATIONS[
    best_model_name
]

print("\n" + "=" * 60)
print("BEST MODEL AND THRESHOLD")
print("=" * 60)

print("Model:", best_model_name)

print(
    "Mean retained features:",
    best_model["retained_features_mean"]
)

print(
    f"Classification threshold: "
    f"{best_threshold:.2f}"
)

for metric in METRIC_NAMES:

    print(f"\n{metric.upper()}")

    print(
        f"Training mean: "
        f"{best_model[f'train_{metric}']:.4f}"
    )

    print(
        f"Validation mean: "
        f"{best_model[f'validation_{metric}']:.4f}"
    )

    print(
        f"Validation std: "
        f"{best_model[f'std_{metric}']:.4f}"
    )

    print(
        f"Generalization gap: "
        f"{best_model[f'gap_{metric}']:.4f}"
    )


# ==========================================================
# 14. COMPARE WITH PREVIOUS RANDOM FOREST EXPERIMENTS
# ==========================================================

baseline_summary = pd.read_csv(

    BASELINE_DIR / "cross_validation_results.csv"

).set_index("metric")

optimized_summary = pd.read_csv(

    OPTIMIZED_DIR / "optimized_cv_results.csv"

).set_index("metric")

feature_selection_summary = pd.read_csv(

    FEATURE_SELECTION_DIR
    / "feature_selection_results.csv"

)

top20_previous = feature_selection_summary.loc[

    feature_selection_summary["experiment"]
    == "Top 20"

].iloc[0]

progression_records = []

for metric in METRIC_NAMES:

    previous_metric = (

        "recall"

        if metric == "sensitivity"

        else metric

    )

    if metric == "specificity":

        baseline_value = (

            2 * baseline_summary.loc[

                "balanced_accuracy",

                "validation_mean"

            ]

            - baseline_summary.loc[

                "recall",

                "validation_mean"

            ]

        )

    else:

        baseline_value = baseline_summary.loc[

            previous_metric,

            "validation_mean"

        ]

    optimized_value = optimized_summary.loc[

        previous_metric,

        "validation_mean"

    ]

    top20_value = top20_previous[

        f"validation_{previous_metric}"

    ]

    final_value = best_model[

        f"validation_{metric}"

    ]

    progression_records.append({

        "metric": metric,

        "baseline":
            baseline_value,

        "optimized_all_features":
            optimized_value,

        "optimized_top20":
            top20_value,

        "threshold_optimized":
            final_value,

        "improvement_vs_baseline":
            final_value - baseline_value,

        "improvement_vs_optimized":
            final_value - optimized_value

    })

progression_df = pd.DataFrame(
    progression_records
)

progression_df.to_csv(

    RESULTS_DIR / "experimental_progression.csv",

    index=False

)

print("\n" + "=" * 60)
print("RANDOM FOREST EXPERIMENTAL PROGRESSION")
print("=" * 60)

print(

    progression_df.round(4).to_string(
        index=False
    )

)


# ==========================================================
# 15. PLOT BALANCED ACCURACY VS THRESHOLD
# ==========================================================

plt.figure(figsize=(10, 6))

for model_name in MODEL_CONFIGURATIONS:

    model_df = threshold_results_df.loc[

        threshold_results_df["model"]
        == model_name

    ]

    plt.plot(

        model_df["threshold"],

        model_df["validation_balanced_accuracy"],

        linewidth=2,

        label=model_name

    )

    best_row = best_models_df.loc[

        best_models_df["model"]
        == model_name

    ].iloc[0]

    plt.scatter(

        best_row["threshold"],

        best_row["validation_balanced_accuracy"],

        s=80,

        zorder=5

    )

    plt.annotate(

        (
            f"t = {best_row['threshold']:.2f}\n"
            f"BA = "
            f"{best_row['validation_balanced_accuracy']:.3f}"
        ),

        (

            best_row["threshold"],

            best_row["validation_balanced_accuracy"]

        ),

        xytext=(8, 12),

        textcoords="offset points",

        fontsize=9

    )

plt.axvline(

    DEFAULT_THRESHOLD,

    linestyle="--",

    color="gray",

    label="Default threshold"

)

plt.axhline(

    0.50,

    linestyle=":",

    color="black",

    label="Chance-level reference"

)

plt.xlabel("Classification Threshold")

plt.ylabel("Mean Validation Balanced Accuracy")

plt.title(

    "Random Forest Classification "
    "Threshold Optimization"

)

plt.legend()

plt.grid(alpha=0.3)

plt.tight_layout()

plt.savefig(

    RESULTS_DIR / "balanced_accuracy_vs_threshold.png",

    dpi=300,

    bbox_inches="tight"

)

plt.close()


# ==========================================================
# 16. PLOT SENSITIVITY AND SPECIFICITY VS THRESHOLD
# ==========================================================

for model_name in MODEL_CONFIGURATIONS:

    model_df = threshold_results_df.loc[

        threshold_results_df["model"]
        == model_name

    ]

    best_row = best_models_df.loc[

        best_models_df["model"]
        == model_name

    ].iloc[0]

    plt.figure(figsize=(10, 6))

    plt.plot(

        model_df["threshold"],

        model_df["validation_sensitivity"],

        linewidth=2,

        label="Sensitivity (Injured)"

    )

    plt.plot(

        model_df["threshold"],

        model_df["validation_specificity"],

        linewidth=2,

        label="Specificity (Healthy)"

    )

    plt.plot(

        model_df["threshold"],

        model_df["validation_balanced_accuracy"],

        linewidth=2,

        linestyle="--",

        label="Balanced Accuracy"

    )

    plt.axvline(

        DEFAULT_THRESHOLD,

        linestyle=":",

        color="gray",

        label="Default Threshold"

    )

    plt.axvline(

        best_row["threshold"],

        linestyle="--",

        color="black",

        label=(

            f"Optimal Threshold "
            f"({best_row['threshold']:.2f})"

        )

    )

    plt.xlabel("Classification Threshold")

    plt.ylabel("Mean Validation Score")

    plt.title(

        f"Sensitivity and Specificity "
        f"Trade-off: {model_name}"

    )

    plt.ylim(0, 1.02)

    plt.legend()

    plt.grid(alpha=0.3)

    plt.tight_layout()

    filename = (

        model_name.lower().replace(" ", "_")

    )

    plt.savefig(

        RESULTS_DIR
        / f"sensitivity_specificity_{filename}.png",

        dpi=300,

        bbox_inches="tight"

    )

    plt.close()


# ==========================================================
# 17. PLOT GENERALIZATION GAP VS THRESHOLD
# ==========================================================

plt.figure(figsize=(10, 6))

for model_name in MODEL_CONFIGURATIONS:

    model_df = threshold_results_df.loc[

        threshold_results_df["model"]
        == model_name

    ]

    plt.plot(

        model_df["threshold"],

        model_df["gap_balanced_accuracy"],

        linewidth=2,

        label=model_name

    )

plt.axvline(

    DEFAULT_THRESHOLD,

    linestyle="--",

    color="gray",

    label="Default Threshold"

)

plt.axhline(

    0,

    linestyle=":",

    color="black"

)

plt.xlabel("Classification Threshold")

plt.ylabel("Balanced Accuracy Generalization Gap")

plt.title(

    "Effect of Classification Threshold "
    "on Generalization Gap"

)

plt.legend()

plt.grid(alpha=0.3)

plt.tight_layout()

plt.savefig(

    RESULTS_DIR / "generalization_gap_vs_threshold.png",

    dpi=300,

    bbox_inches="tight"

)

plt.close()


# ==========================================================
# 18. PLOT OUT-OF-FOLD ROC CURVES
# ==========================================================

plt.figure(figsize=(8, 7))

for model_name in MODEL_CONFIGURATIONS:

    model_oof = oof_predictions_df.loc[

        oof_predictions_df["model"]
        == model_name

    ]

    actual = model_oof[
        "actual_label"
    ].to_numpy()

    probabilities = model_oof[
        "injured_probability"
    ].to_numpy()

    fpr, tpr, _ = roc_curve(

        actual,

        probabilities

    )

    pooled_auc = roc_auc_score(

        actual,

        probabilities

    )

    plt.plot(

        fpr,

        tpr,

        linewidth=2,

        label=(

            f"{model_name} "
            f"(AUC = {pooled_auc:.3f})"

        )

    )

    best_row = best_models_df.loc[

        best_models_df["model"]
        == model_name

    ].iloc[0]

    for threshold_type, threshold in [

        ("Default", DEFAULT_THRESHOLD),

        ("Optimized", best_row["threshold"])

    ]:

        metrics = calculate_metrics(

            actual,

            probabilities,

            threshold

        )

        plt.scatter(

            1 - metrics["specificity"],

            metrics["sensitivity"],

            marker=(

                "o"

                if threshold_type == "Default"

                else "X"

            ),

            s=70,

            zorder=5,

            label=(

                f"{model_name} "
                f"{threshold_type} "
                f"(t={threshold:.2f})"

            )

        )

plt.plot(

    [0, 1],

    [0, 1],

    linestyle="--",

    color="gray",

    label="Random Classifier"

)

plt.xlabel("False Positive Rate")

plt.ylabel("True Positive Rate")

plt.title(

    "Random Forest Out-of-Fold ROC Curves"

)

plt.xlim(0, 1)

plt.ylim(0, 1.02)

plt.legend(fontsize=8)

plt.grid(alpha=0.3)

plt.tight_layout()

plt.savefig(

    RESULTS_DIR / "roc_curve_comparison.png",

    dpi=300,

    bbox_inches="tight"

)

plt.close()


# ==========================================================
# 19. PLOT OUT-OF-FOLD SCORE DISTRIBUTIONS
# ==========================================================

for model_name in MODEL_CONFIGURATIONS:

    model_oof = oof_predictions_df.loc[

        oof_predictions_df["model"]
        == model_name

    ]

    best_row = best_models_df.loc[

        best_models_df["model"]
        == model_name

    ].iloc[0]

    plt.figure(figsize=(10, 6))

    for label, name in [

        (0, "Healthy"),

        (1, "Injured")

    ]:

        scores = model_oof.loc[

            model_oof["actual_label"] == label,

            "injured_probability"

        ]

        plt.hist(

            scores,

            bins=np.linspace(0, 1, 26),

            density=True,

            alpha=0.5,

            label=name

        )

    plt.axvline(

        DEFAULT_THRESHOLD,

        linestyle=":",

        color="gray",

        linewidth=2,

        label="Default Threshold"

    )

    plt.axvline(

        best_row["threshold"],

        linestyle="--",

        color="black",

        linewidth=2,

        label=(

            f"Optimal Threshold "
            f"({best_row['threshold']:.2f})"

        )

    )

    plt.xlabel("Predicted Injury Score")

    plt.ylabel("Probability Density")

    plt.title(

        f"Out-of-Fold Prediction Score "
        f"Distributions: {model_name}"

    )

    plt.xlim(0, 1)

    plt.legend()

    plt.tight_layout()

    filename = (

        model_name.lower().replace(" ", "_")

    )

    plt.savefig(

        RESULTS_DIR
        / f"score_distribution_{filename}.png",

        dpi=300,

        bbox_inches="tight"

    )

    plt.close()


# ==========================================================
# 20. GENERATE OUT-OF-FOLD CONFUSION MATRICES
# ==========================================================

confusion_records = []

for _, row in comparison_df.iterrows():

    model_name = row["model"]

    threshold_type = row["threshold_type"]

    threshold = row["threshold"]

    model_oof = oof_predictions_df.loc[

        oof_predictions_df["model"]
        == model_name

    ]

    actual = model_oof[
        "actual_label"
    ].to_numpy()

    probabilities = model_oof[
        "injured_probability"
    ].to_numpy()

    predictions = (

        probabilities > threshold

    ).astype(int)

    cm = confusion_matrix(

        actual,

        predictions,

        labels=[0, 1]

    )

    tn, fp, fn, tp = cm.ravel()

    confusion_records.append({

        "model": model_name,

        "threshold_type": threshold_type,

        "threshold": threshold,

        "true_negatives": tn,

        "false_positives": fp,

        "false_negatives": fn,

        "true_positives": tp

    })

    plt.figure(figsize=(6, 5))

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

        ]

    )

    plt.xlabel("Predicted Class")

    plt.ylabel("Actual Class")

    plt.title(

        f"{model_name} - {threshold_type}\n"

        f"Out-of-Fold Confusion Matrix "

        f"(Threshold = {threshold:.2f})"

    )

    plt.tight_layout()

    filename = (

        model_name.lower().replace(" ", "_")

        + "_"

        + threshold_type.lower()

    )

    plt.savefig(

        RESULTS_DIR
        / f"confusion_matrix_{filename}.png",

        dpi=300,

        bbox_inches="tight"

    )

    plt.close()

pd.DataFrame(
    confusion_records
).to_csv(

    RESULTS_DIR / "confusion_matrix_comparison.csv",

    index=False

)


# ==========================================================
# 21. PLOT ALL FOUR CONFIGURATION METRICS
# ==========================================================

metric_columns = [

    f"validation_{metric}"

    for metric in METRIC_NAMES

]

plot_df = comparison_df.set_index(

    "configuration"

)[metric_columns]

plot_df.columns = [

    "Accuracy",

    "Balanced Accuracy",

    "Precision",

    "Sensitivity",

    "Specificity",

    "F1-score",

    "ROC-AUC"

]

ax = plot_df.transpose().plot(

    kind="bar",

    figsize=(13, 7),

    width=0.85

)

ax.set_title(

    "Random Forest Model and "
    "Threshold Comparison"

)

ax.set_xlabel("Evaluation Metric")

ax.set_ylabel("Mean Validation Score")

ax.set_ylim(0, 1.08)

plt.xticks(

    rotation=30,

    ha="right"

)

for bars in ax.containers:

    ax.bar_label(

        bars,

        fmt="%.3f",

        fontsize=7

    )

plt.legend()

plt.tight_layout()

plt.savefig(

    RESULTS_DIR / "model_threshold_comparison.png",

    dpi=300,

    bbox_inches="tight"

)

plt.close()


# ==========================================================
# 22. PLOT COMPLETE EXPERIMENTAL PROGRESSION
# ==========================================================

progression_plot = progression_df.set_index(

    "metric"

)[[

    "baseline",

    "optimized_all_features",

    "optimized_top20",

    "threshold_optimized"

]]

progression_plot.columns = [

    "Baseline RF",

    "Optimized RF (All Features)",

    "Optimized RF (Top 20)",

    "Threshold-Optimized RF"

]

ax = progression_plot.plot(

    kind="bar",

    figsize=(13, 7),

    width=0.85

)

ax.set_title(

    "Random Forest Experimental Progression\n"

    "Five-Fold Cross-Validation"

)

ax.set_xlabel("Evaluation Metric")

ax.set_ylabel("Mean Validation Score")

ax.set_ylim(0, 1.08)

plt.xticks(

    rotation=30,

    ha="right"

)

for bars in ax.containers:

    ax.bar_label(

        bars,

        fmt="%.3f",

        fontsize=7

    )

plt.legend()

plt.tight_layout()

plt.savefig(

    RESULTS_DIR / "experimental_progression.png",

    dpi=300,

    bbox_inches="tight"

)

plt.close()


# ==========================================================
# 23. SAVE BEST MODEL CONFIGURATION
# ==========================================================

# Save the automatically selected configuration
# as a candidate for final model evaluation.
#
# The configuration should be reviewed before
# evaluating the held-out testing dataset.

best_configuration = {

    "model":
        best_model_name,

    "requested_features":
        best_n_features,

    "mean_retained_features":
        float(
            best_model["retained_features_mean"]
        ),

    "feature_selection_method":

        (

            "none"

            if best_n_features is None

            else "SelectFromModel_RandomForest"

        ),

    "classification_threshold":
        best_threshold,

    "default_threshold":
        DEFAULT_THRESHOLD,

    "decision_rule":
        "injured_probability > classification_threshold",

    "primary_metric":
        PRIMARY_METRIC,

    "validation_accuracy":
        float(
            best_model["validation_accuracy"]
        ),

    "validation_balanced_accuracy":
        float(
            best_model["validation_balanced_accuracy"]
        ),

    "validation_sensitivity":
        float(
            best_model["validation_sensitivity"]
        ),

    "validation_specificity":
        float(
            best_model["validation_specificity"]
        ),

    "validation_precision":
        float(
            best_model["validation_precision"]
        ),

    "validation_f1":
        float(
            best_model["validation_f1"]
        ),

    "validation_roc_auc":
        float(
            best_model["validation_roc_auc"]
        ),

    "balanced_accuracy_generalization_gap":
        float(
            best_model["gap_balanced_accuracy"]
        ),

    "classifier_hyperparameters":
        optimized_params,

    "random_state":
        RANDOM_STATE,

    "cross_validation_folds":
        N_FOLDS,

    "thresholds_evaluated":
        len(THRESHOLDS),

    "testing_dataset_evaluated":
        False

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


# ==========================================================
# 24. SAVE COMPUTATIONAL PERFORMANCE
# ==========================================================

pd.DataFrame(
    model_times
).to_csv(

    RESULTS_DIR / "model_execution_times.csv",

    index=False

)

pd.DataFrame([{

    "model_configurations":
        len(MODEL_CONFIGURATIONS),

    "cross_validation_folds":
        N_FOLDS,

    "thresholds_per_model":
        len(THRESHOLDS),

    "total_model_threshold_combinations":
        len(MODEL_CONFIGURATIONS)
        * len(THRESHOLDS),

    "total_pipeline_fits":
        len(MODEL_CONFIGURATIONS)
        * N_FOLDS,

    "total_random_forest_fits":
        N_FOLDS * sum(

            1 if n is None else 2

            for n in MODEL_CONFIGURATIONS.values()

        ),

    "total_experiment_time_seconds":
        total_experiment_time

}]).to_csv(

    RESULTS_DIR / "computational_performance.csv",

    index=False

)


# ==========================================================
# 25. FINAL SUMMARY
# ==========================================================

baseline_balanced_accuracy = baseline_summary.loc[

    "balanced_accuracy",

    "validation_mean"

]

optimized_balanced_accuracy = optimized_summary.loc[

    "balanced_accuracy",

    "validation_mean"

]

final_balanced_accuracy = best_model[

    "validation_balanced_accuracy"

]

print("\n" + "=" * 60)
print("RANDOM FOREST THRESHOLD OPTIMIZATION COMPLETE")
print("=" * 60)

print(
    f"\nBaseline validation balanced accuracy: "
    f"{baseline_balanced_accuracy:.4f}"
)

print(
    f"Hyperparameter-optimized balanced accuracy: "
    f"{optimized_balanced_accuracy:.4f}"
)

print(
    f"Top-20 validation balanced accuracy: "
    f"{top20_previous['validation_balanced_accuracy']:.4f}"
)

print(
    f"Threshold-optimized balanced accuracy: "
    f"{final_balanced_accuracy:.4f}"
)

print(
    f"\nImprovement over baseline: "
    f"{(final_balanced_accuracy - baseline_balanced_accuracy) * 100:+.2f} "
    f"percentage points"
)

print(
    f"Improvement over optimized model: "
    f"{(final_balanced_accuracy - optimized_balanced_accuracy) * 100:+.2f} "
    f"percentage points"
)

print("\nBest model:", best_model_name)

print(
    "Mean retained features:",
    best_model["retained_features_mean"]
)

print(
    f"Optimal classification threshold: "
    f"{best_threshold:.2f}"
)

print(
    f"Validation accuracy: "
    f"{best_model['validation_accuracy']:.4f}"
)

print(
    f"Validation sensitivity: "
    f"{best_model['validation_sensitivity']:.4f}"
)

print(
    f"Validation specificity: "
    f"{best_model['validation_specificity']:.4f}"
)

print(
    f"Validation F1-score: "
    f"{best_model['validation_f1']:.4f}"
)

print(
    f"Validation ROC-AUC: "
    f"{best_model['validation_roc_auc']:.4f}"
)

print(
    f"Balanced accuracy generalization gap: "
    f"{best_model['gap_balanced_accuracy']:.4f}"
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

    "Review the selected model and threshold "
    "before proceeding to final testing."

)
