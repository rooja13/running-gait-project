from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = ROOT / "data" / "processed"
TRAIN_PATH = PROCESSED_DIR / "train_dataset.csv"
TEST_PATH = PROCESSED_DIR / "test_dataset.csv"
FEATURES_PATH = PROCESSED_DIR / "feature_columns.csv"
QDA_MODEL_PATH = ROOT / "results" / "qda_pipeline.joblib"

TARGET_COLUMN = "injury_label"
INJURY_LABEL = 1

# Add future fitted sklearn pipelines here. Each pipeline should accept the same
# ordered gait-feature columns and implement predict() and predict_proba().
MODEL_CONFIGS = [
    {
        "key": "qda",
        "name": "Quadratic Discriminant Analysis (QDA)",
        "path": QDA_MODEL_PATH,
    },
]
FUTURE_MODEL_SLOTS = ["Additional model 1", "Additional model 2"]

# These simple controls change paired left/right features. The remaining
# measurements stay at the selected preloaded example's values.
INPUT_GROUPS = [
    {
        "key": "stride_rate",
        "label": "Stride rate (left and right)",
        "columns": ("left_STRIDE_RATE", "right_STRIDE_RATE"),
        "step": 0.1,
        "precision": 1,
    },
    {
        "key": "stride_length",
        "label": "Stride length (left and right)",
        "columns": ("left_STRIDE_LENGTH", "right_STRIDE_LENGTH"),
        "step": 0.01,
        "precision": 2,
    },
    {
        "key": "step_width",
        "label": "Step width (left and right)",
        "columns": ("left_STEP_WIDTH", "right_STEP_WIDTH"),
        "step": 0.001,
        "precision": 3,
    },
]

st.set_page_config(
    page_title="Running Gait Injury Prediction",
    page_icon="🏃",
    layout="wide",
)


@st.cache_data(show_spinner=False)
def load_project_data():
    """Load the project split and only the approved gait predictors."""
    for path in (TRAIN_PATH, TEST_PATH, FEATURES_PATH):
        if not path.is_file():
            raise FileNotFoundError(f"Required project file not found: {path}")

    feature_columns = (
        pd.read_csv(FEATURES_PATH)["feature"].dropna().astype(str).tolist()
    )
    if not feature_columns or len(feature_columns) != len(set(feature_columns)):
        raise ValueError("The feature list must contain unique feature names.")
    if TARGET_COLUMN in feature_columns:
        raise ValueError("The injury label cannot be used as an input feature.")

    train = pd.read_csv(TRAIN_PATH)
    test = pd.read_csv(TEST_PATH)
    for name, dataset in (("training", train), ("testing", test)):
        missing = sorted(
            set(feature_columns + [TARGET_COLUMN]) - set(dataset.columns)
        )
        if missing:
            raise ValueError(f"{name.title()} data is missing columns: {missing}")

    X_train = train.loc[:, feature_columns].apply(pd.to_numeric, errors="raise")
    X_test = test.loc[:, feature_columns].apply(pd.to_numeric, errors="raise")
    y_train = pd.to_numeric(train[TARGET_COLUMN], errors="raise")
    y_test = pd.to_numeric(test[TARGET_COLUMN], errors="raise")

    if (
        y_train.isna().any()
        or y_test.isna().any()
        or not y_train.isin([0, 1]).all()
        or not y_test.isin([0, 1]).all()
    ):
        raise ValueError("Injury labels must be nonmissing values 0 or 1.")
    if np.isinf(X_train.to_numpy(dtype=float)).any() or np.isinf(
        X_test.to_numpy(dtype=float)
    ).any():
        raise ValueError("The gait data contains infinite feature values.")

    return X_train, y_train.astype(int), X_test, y_test.astype(int), feature_columns


@st.cache_resource(show_spinner="Loading the fitted QDA pipeline...")
def load_pipeline(path: str):
    """Load a fitted sklearn pipeline once and reuse it across reruns."""
    return joblib.load(path)


def get_injury_probability(model, features: pd.DataFrame) -> float:
    """Read the probability for class 1 without assuming class-column order."""
    classes = np.asarray(model.classes_)
    injury_columns = np.flatnonzero(classes == INJURY_LABEL)
    if len(injury_columns) != 1:
        raise ValueError("The fitted model must include injury class 1.")
    return float(model.predict_proba(features)[0, injury_columns[0]])


def evaluate_model(model, X_test: pd.DataFrame, y_test: pd.Series) -> dict:
    """Compute comparable held-out metrics for a fitted binary classifier."""
    predictions = model.predict(X_test)
    injury_columns = np.flatnonzero(
        np.asarray(model.classes_) == INJURY_LABEL
    )
    if len(injury_columns) != 1:
        raise ValueError("The fitted model must include injury class 1.")
    injury_probabilities = model.predict_proba(X_test)[:, injury_columns[0]]
    return {
        "Accuracy": accuracy_score(y_test, predictions),
        "Balanced accuracy": balanced_accuracy_score(y_test, predictions),
        "Precision (injury)": precision_score(
            y_test, predictions, pos_label=INJURY_LABEL, zero_division=0
        ),
        "Recall (injury)": recall_score(
            y_test, predictions, pos_label=INJURY_LABEL, zero_division=0
        ),
        "F1 (injury)": f1_score(
            y_test, predictions, pos_label=INJURY_LABEL, zero_division=0
        ),
        "ROC AUC": roc_auc_score(y_test, injury_probabilities),
        "predictions": predictions,
        "confusion_matrix": confusion_matrix(
            y_test, predictions, labels=[0, 1]
        ),
    }


def clear_prediction() -> None:
    """Avoid displaying a result for a different selected example."""
    st.session_state.pop("last_prediction", None)


def render_prediction_tab(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    feature_columns: list[str],
    models: dict,
) -> None:
    st.header("Try a prediction")
    st.write(
        "Start with a preloaded gait example, adjust three paired measurements, "
        "and see what the available model predicts."
    )

    sample_index = st.selectbox(
        "Starting example",
        options=list(range(len(X_test))),
        format_func=lambda index: f"Example {index + 1}",
        key="selected_example",
        on_change=clear_prediction,
        help="Examples use test-set gait measurements; their injury labels are not shown.",
    )
    st.caption(
        "The three sliders update both left and right measurements. "
        "All other gait features remain from the selected example. "
        "Slider limits are based on the training data's 1st–99th percentiles."
    )

    example = X_test.iloc[[sample_index]].copy()
    edited_features = example.copy()
    submitted = False

    with st.form("prediction_form"):
        slider_columns = st.columns(len(INPUT_GROUPS))
        slider_values = {}

        for column, group in zip(slider_columns, INPUT_GROUPS):
            names = list(group["columns"])
            training_values = X_train[names].to_numpy(dtype=float).ravel()
            low = float(np.nanquantile(training_values, 0.01))
            high = float(np.nanquantile(training_values, 0.99))
            step = group["step"]

            # Round the limits outwards so the widget's step lands neatly on
            # values that are also easy to read in the demo.
            low = np.floor(low / step) * step
            high = np.ceil(high / step) * step
            default = float(example.loc[:, names].mean(axis=1).iloc[0])
            default = float(np.clip(np.round(default / step) * step, low, high))
            precision = group["precision"]

            with column:
                slider_values[group["key"]] = st.slider(
                    group["label"],
                    min_value=round(low, precision),
                    max_value=round(high, precision),
                    value=round(default, precision),
                    step=step,
                    key=f"{group['key']}_{sample_index}",
                    help=(
                        "Sets the left and right feature values equally. "
                        "Values use the scale recorded in the source dataset."
                    ),
                )
                st.caption(
                    f"Default from example: {default:.{precision}f}"
                )

        submitted = st.form_submit_button(
            "Run prediction",
            type="primary",
            width="stretch",
        )

    if submitted:
        for group in INPUT_GROUPS:
            for name in group["columns"]:
                edited_features.loc[:, name] = slider_values[group["key"]]

        predictions = {}
        for config in MODEL_CONFIGS:
            model = models[config["key"]]
            predictions[config["key"]] = {
                "class": int(model.predict(edited_features)[0]),
                "probability": get_injury_probability(model, edited_features),
            }
        st.session_state["last_prediction"] = {
            "sample_index": sample_index,
            "models": predictions,
        }

    result = st.session_state.get("last_prediction")
    if result and result["sample_index"] == sample_index:
        st.subheader("Prediction")
        cards = st.columns(max(3, len(MODEL_CONFIGS)))
        for index, config in enumerate(MODEL_CONFIGS):
            prediction = result["models"][config["key"]]
            predicted_name = (
                "Injury class (1)"
                if prediction["class"] == 1
                else "No-injury class (0)"
            )
            with cards[index]:
                st.metric(config["name"], predicted_name)
                st.metric(
                    "Model-assigned injury probability",
                    f"{prediction['probability']:.1%}",
                )
                st.progress(prediction["probability"])

        reserved_slots = FUTURE_MODEL_SLOTS[
            : max(0, 3 - len(MODEL_CONFIGS))
        ]
        for index, slot in enumerate(reserved_slots, start=len(MODEL_CONFIGS)):
            with cards[index]:
                st.info(
                    f"{slot} is reserved for a future model pipeline."
                )

        st.caption(
            "This probability is the model's output, not a medical diagnosis or "
            "a clinically validated estimate of injury risk."
        )

    st.divider()
    st.subheader("How the inputs work")
    st.write(
        f"The QDA pipeline expects {len(feature_columns)} gait features. "
        "To keep the demo manageable, the sliders edit six paired features "
        "while the rest are retained from the selected example."
    )


def render_comparison_tab(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    feature_columns: list[str],
    model_results: dict,
) -> None:
    st.header("Compare models")
    st.write(
        "Metrics below use the same held-out test set. Only QDA is currently "
        "connected; the other two slots are intentionally left unfilled."
    )

    qda_metrics = model_results["qda"]
    metric_names = [
        "Accuracy",
        "Balanced accuracy",
        "Precision (injury)",
        "Recall (injury)",
        "F1 (injury)",
        "ROC AUC",
    ]
    metric_columns = st.columns(3)
    for column, metric_name in zip(metric_columns * 2, metric_names):
        with column:
            st.metric(metric_name, f"{qda_metrics[metric_name]:.3f}")

    rows = []
    for config in MODEL_CONFIGS:
        metrics = model_results[config["key"]]
        rows.append(
            {
                "Model": config["name"],
                "Status": "Ready",
                **{name: f"{metrics[name]:.3f}" for name in metric_names},
            }
        )
    reserved_slots = FUTURE_MODEL_SLOTS[: max(0, 3 - len(MODEL_CONFIGS))]
    for slot in reserved_slots:
        rows.append(
            {
                "Model": slot,
                "Status": "Not connected",
                **{name: "—" for name in metric_names},
            }
        )

    st.subheader("Held-out model metrics")
    st.dataframe(
        pd.DataFrame(rows),
        hide_index=True,
        width="stretch",
    )
    st.caption(
        "Injury is the positive class (label 1). Balanced accuracy and recall "
        "help reveal performance that plain accuracy can hide when classes are imbalanced."
    )

    chart_columns = st.columns(2)
    with chart_columns[0]:
        st.subheader("QDA metric overview")
        metric_chart = pd.DataFrame(
            {"QDA": [qda_metrics[name] for name in metric_names]},
            index=metric_names,
        )
        st.bar_chart(metric_chart, y="QDA")

    with chart_columns[1]:
        st.subheader("QDA confusion matrix")
        matrix = pd.DataFrame(
            qda_metrics["confusion_matrix"],
            index=["Actual: no injury", "Actual: injury"],
            columns=["Predicted: no injury", "Predicted: injury"],
        )
        st.dataframe(matrix, width="stretch")
        st.caption("Rows are actual classes; columns are model predictions.")

    st.divider()
    st.subheader("What the data looks like")
    overview = st.columns(3)
    overview[0].metric("Training examples", f"{len(X_train):,}")
    overview[1].metric("Test examples", f"{len(X_test):,}")
    overview[2].metric("Gait features", f"{len(feature_columns):,}")

    class_distribution = pd.DataFrame(
        {
            "Training set": y_train.value_counts().reindex([0, 1], fill_value=0),
            "Test set": y_test.value_counts().reindex([0, 1], fill_value=0),
        },
        index=[0, 1],
    )
    class_distribution.index = ["No injury (0)", "Injury (1)"]

    data_columns = st.columns(2)
    with data_columns[0]:
        st.write("Injury-label counts")
        st.bar_chart(class_distribution)

    with data_columns[1]:
        feature_options = {
            "Stride rate": ("left_STRIDE_RATE", "right_STRIDE_RATE"),
            "Stride length": ("left_STRIDE_LENGTH", "right_STRIDE_LENGTH"),
            "Step width": ("left_STEP_WIDTH", "right_STEP_WIDTH"),
        }
        selected_feature = st.selectbox(
            "Explore a gait measurement",
            options=list(feature_options),
            key="overview_feature",
        )
        left, right = feature_options[selected_feature]
        average_measurement = X_train[[left, right]].mean(axis=1)
        bins = pd.cut(average_measurement, bins=10, duplicates="drop")
        histogram = pd.crosstab(
            bins,
            y_train.map({0: "No injury", 1: "Injury"}),
            dropna=False,
        ).reindex(columns=["No injury", "Injury"], fill_value=0)
        histogram.index = histogram.index.astype(str)
        st.write(f"{selected_feature} distribution in training data")
        st.bar_chart(histogram)

    st.caption(
        "QDA models each class with its own feature distribution and covariance. "
        "These results are for a school project and should not guide medical decisions."
    )


st.title("Running Gait Injury Prediction")
st.caption("Explore a preloaded gait example and compare model performance.")
st.warning(
    "Educational class-project demo only. This model is not clinically validated "
    "and must not be used to diagnose or assess an individual's injury risk."
)

missing_models = [
    str(config["path"])
    for config in MODEL_CONFIGS
    if not config["path"].is_file()
]
if missing_models:
    st.error("The fitted QDA model is missing. Train it with:")
    st.code("python .\\models\\quadratic_discriminant_analysis.py", language="powershell")
    st.caption("Expected model artifact: " + ", ".join(missing_models))
    st.stop()

try:
    X_train, y_train, X_test, y_test, feature_columns = load_project_data()
except (FileNotFoundError, ValueError) as error:
    st.error(f"Could not load the project data: {error}")
    st.stop()

models = {
    config["key"]: load_pipeline(str(config["path"]))
    for config in MODEL_CONFIGS
}
model_results = {
    key: evaluate_model(model, X_test, y_test)
    for key, model in models.items()
}

prediction_tab, comparison_tab = st.tabs(["Try a prediction", "Compare models"])
with prediction_tab:
    render_prediction_tab(X_train, X_test, feature_columns, models)
with comparison_tab:
    render_comparison_tab(
        X_train,
        y_train,
        X_test,
        y_test,
        feature_columns,
        model_results,
    )
