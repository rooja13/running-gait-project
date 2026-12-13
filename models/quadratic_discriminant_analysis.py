"""
Train and evaluate a Quadratic Discriminant Analysis (QDA) model.

QDA models each class with its own multivariate Gaussian distribution.
Unlike Linear Discriminant Analysis, it estimates a separate covariance
matrix for each class, allowing curved decision boundaries.

Run from any working directory with:
    python models/quadratic_discriminant_analysis.py
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis
from sklearn.feature_selection import VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline


# Resolve data paths from this script so it works regardless of the shell's
# current directory. These CSVs were created by the project's train/test split.
ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = ROOT / "data" / "processed"
TRAIN_PATH = PROCESSED_DIR / "train_dataset.csv"
TEST_PATH = PROCESSED_DIR / "test_dataset.csv"
FEATURES_PATH = PROCESSED_DIR / "feature_columns.csv"
MODEL_PATH = ROOT / "results" / "qda_pipeline.joblib"

TARGET_COLUMN = "injury_label"
INJURY_LABEL = 1
REGULARIZATION = 0.1


def make_model() -> Pipeline:
    """Create the preprocessing and QDA steps as one reusable pipeline."""
    return Pipeline(
        steps=[
            # Some gait measurements are missing. Learn each median from the
            # training data only, then use it to fill missing values in both sets.
            ("imputer", SimpleImputer(strategy="median")),
            # Constant predictors contain no information for classification.
            # Removing them also avoids zero-variance covariance dimensions.
            ("remove_constant_features", VarianceThreshold(threshold=0.0)),
            (
                "qda",
                QuadraticDiscriminantAnalysis(
                    # Shrink covariance eigenvalues slightly toward a common
                    # scale. This helps when highly correlated gait features
                    # make class-specific covariance estimates unstable.
                    reg_param=REGULARIZATION
                ),
            ),
        ]
    )


def load_dataset(path: Path, feature_columns: list[str]) -> tuple[pd.DataFrame, pd.Series]:
    """Load only the approved gait predictors and the binary injury target."""
    if not path.is_file():
        raise FileNotFoundError(f"Dataset not found: {path}")

    dataset = pd.read_csv(path)
    required_columns = [*feature_columns, TARGET_COLUMN]
    missing_columns = sorted(set(required_columns) - set(dataset.columns))
    if missing_columns:
        raise ValueError(
            f"{path.name} is missing required columns: {missing_columns}"
        )

    # Coerce nothing silently: a malformed nonnumeric feature should be fixed
    # in the data source rather than accidentally treated as a missing value.
    features = dataset.loc[:, feature_columns].apply(
        pd.to_numeric, errors="raise"
    )
    targets = pd.to_numeric(dataset[TARGET_COLUMN], errors="raise")

    if targets.isna().any() or not targets.isin([0, 1]).all():
        raise ValueError(
            f"{TARGET_COLUMN} must contain only nonmissing binary labels 0 and 1."
        )
    if np.isinf(features.to_numpy(dtype=float)).any():
        raise ValueError(f"{path.name} contains infinite feature values.")

    return features, targets.astype(int)


def main() -> None:
    """Fit on the training set, report held-out test performance, and save."""
    if not FEATURES_PATH.is_file():
        raise FileNotFoundError(f"Feature list not found: {FEATURES_PATH}")

    # This project-generated list contains biomechanical left/right features.
    # Using it avoids accidental target leakage from injury notes or IDs.
    feature_columns = pd.read_csv(FEATURES_PATH)["feature"].dropna().tolist()
    if not feature_columns:
        raise ValueError(f"No feature names found in {FEATURES_PATH}.")

    X_train, y_train = load_dataset(TRAIN_PATH, feature_columns)
    X_test, y_test = load_dataset(TEST_PATH, feature_columns)

    if y_train.nunique() != 2:
        raise ValueError("The training dataset must contain both injury classes.")
    if y_test.nunique() != 2:
        raise ValueError("The test dataset must contain both injury classes.")

    # Keep preprocessing inside the pipeline so it is fitted using training
    # data only. The test set is reserved for a final, held-out evaluation.
    model = make_model()
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    classes = model.named_steps["qda"].classes_
    injury_column = int(np.flatnonzero(classes == INJURY_LABEL)[0])
    injury_probabilities = model.predict_proba(X_test)[:, injury_column]

    print("=" * 68)
    print("QUADRATIC DISCRIMINANT ANALYSIS (QDA)")
    print("=" * 68)
    print(f"Training rows: {len(X_train)}")
    print(f"Testing rows:  {len(X_test)}")
    print(f"Input gait features: {len(feature_columns)}")
    print(
        "Features retained after removing constants:",
        int(model.named_steps["remove_constant_features"].get_support().sum()),
    )
    print(f"Covariance regularization: {REGULARIZATION}")
    print("\nHeld-out test metrics (injury class = 1):")
    print(f"Accuracy:          {accuracy_score(y_test, predictions):.3f}")
    print(f"Balanced accuracy: {balanced_accuracy_score(y_test, predictions):.3f}")
    print(f"Precision:         {precision_score(y_test, predictions, pos_label=1, zero_division=0):.3f}")
    print(f"Recall:            {recall_score(y_test, predictions, pos_label=1, zero_division=0):.3f}")
    print(f"F1 score:          {f1_score(y_test, predictions, pos_label=1, zero_division=0):.3f}")
    print(f"ROC AUC:           {roc_auc_score(y_test, injury_probabilities):.3f}")

    print("\nClassification report:")
    print(
        classification_report(
            y_test,
            predictions,
            labels=[0, 1],
            target_names=["No injury (0)", "Injury (1)"],
            zero_division=0,
        )
    )

    # Rows are actual labels and columns are predicted labels, ordered 0 then 1.
    print("Confusion matrix (rows = actual; columns = predicted; labels = 0, 1):")
    print(confusion_matrix(y_test, predictions, labels=[0, 1]))

    # Saving the entire pipeline preserves the learned medians, selected
    # features, and fitted QDA model for later predictions in the app.
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    print(f"\nFitted pipeline saved to: {MODEL_PATH}")
    print(
        "\nNote: these metrics describe this held-out dataset and are not "
        "evidence of clinical injury-diagnosis performance."
    )


if __name__ == "__main__":
    main()
