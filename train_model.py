"""
Trains the models from the APA project notebook and saves:
  - model.pkl     : final Random Forest pipeline (trained on the full training split)
  - metrics.json  : everything the website's Performance page shows

Run manually:   python train_model.py
(app.py also runs it automatically if model.pkl is missing.)
"""
import json
import os

import joblib
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model.pkl")
METRICS_PATH = os.path.join(BASE_DIR, "metrics.json")
LOCAL_CSV = os.path.join(BASE_DIR, "ai4i2020.csv")  # optional offline copy

THRESHOLD = 0.40
CATEGORICAL = ["Type"]
NUMERICAL = [
    "Air temperature",
    "Process temperature",
    "Rotational speed",
    "Torque",
    "Tool wear",
]
FEATURES = CATEGORICAL + NUMERICAL


def load_dataset() -> pd.DataFrame:
    """Fetch the AI4I dataset from UCI (id=601); fall back to a local CSV."""
    try:
        from ucimlrepo import fetch_ucirepo

        dataset = fetch_ucirepo(id=601)
        df = pd.concat([dataset.data.features, dataset.data.targets], axis=1)
        print("Dataset loaded from UCI repository.")
        return df
    except Exception as exc:  # no internet, package missing, etc.
        if not os.path.exists(LOCAL_CSV):
            raise RuntimeError(
                "Could not download the dataset from UCI and no local "
                "'ai4i2020.csv' was found next to train_model.py.\n"
                f"Original error: {exc}"
            )
        print("UCI download failed, using local ai4i2020.csv instead.")
        df = pd.read_csv(LOCAL_CSV)
        # Kaggle/UCI CSV uses names like "Air temperature [K]" -> strip units
        df.columns = [c.split(" [")[0].strip() for c in df.columns]
        return df


def build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        [
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
            ("num", StandardScaler(), NUMERICAL),
        ]
    )


def build_models() -> dict:
    return {
        "Logistic Regression": LogisticRegression(class_weight="balanced", max_iter=1000),
        "Decision Tree": DecisionTreeClassifier(class_weight="balanced", random_state=42),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, class_weight="balanced", random_state=42, n_jobs=-1
        ),
    }


def train() -> dict:
    df = load_dataset()
    df = df.drop_duplicates()

    X = df[FEATURES]
    y = df["Machine failure"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    pipelines = {
        name: Pipeline([("preprocessing", build_preprocessor()), ("model", model)])
        for name, model in build_models().items()
    }

    # ---- compare all three models (default 0.5 threshold) ----
    comparison = []
    for name, pipe in pipelines.items():
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        comparison.append(
            {
                "model": name,
                "accuracy": accuracy_score(y_test, pred),
                "precision": precision_score(y_test, pred, zero_division=0),
                "recall": recall_score(y_test, pred, zero_division=0),
                "f1": f1_score(y_test, pred, zero_division=0),
            }
        )

    # ---- threshold tuning on a validation split ----
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train, y_train, test_size=0.20, random_state=42, stratify=y_train
    )
    rf_tuned = clone(pipelines["Random Forest"]).fit(X_tr, y_tr)
    val_prob = rf_tuned.predict_proba(X_val)[:, 1]
    threshold_rows = []
    for t in [0.50, 0.40, 0.30, 0.20, 0.10]:
        pred = (val_prob >= t).astype(int)
        threshold_rows.append(
            {
                "threshold": t,
                "precision": precision_score(y_val, pred, zero_division=0),
                "recall": recall_score(y_val, pred, zero_division=0),
                "f1": f1_score(y_val, pred, zero_division=0),
            }
        )

    # ---- final model on the full training split ----
    rf_final = clone(pipelines["Random Forest"]).fit(X_train, y_train)
    test_prob = rf_final.predict_proba(X_test)[:, 1]
    final_pred = (test_prob >= THRESHOLD).astype(int)

    report = classification_report(
        y_test,
        final_pred,
        target_names=["No Failure", "Failure"],
        zero_division=0,
        output_dict=True,
    )
    cm = confusion_matrix(y_test, final_pred).tolist()

    names = rf_final.named_steps["preprocessing"].get_feature_names_out()
    importances = rf_final.named_steps["model"].feature_importances_
    feature_importance = sorted(
        (
            {"feature": n.split("__", 1)[-1], "importance": float(i)}
            for n, i in zip(names, importances)
        ),
        key=lambda r: r["importance"],
        reverse=True,
    )

    metrics = {
        "threshold": THRESHOLD,
        "dataset": {
            "rows": int(len(df)),
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "failures": int(y.sum()),
            "no_failures": int((y == 0).sum()),
            "by_type": {
                str(t): {
                    "total": int((df["Type"] == t).sum()),
                    "failures": int(((df["Type"] == t) & (df["Machine failure"] == 1)).sum()),
                }
                for t in sorted(df["Type"].unique())
            },
        },
        "comparison": comparison,
        "thresholds": threshold_rows,
        "final_report": report,
        "confusion_matrix": cm,
        "feature_importance": feature_importance,
    }

    joblib.dump(rf_final, MODEL_PATH)
    with open(METRICS_PATH, "w") as f:
        json.dump(metrics, f, indent=2)
    print("Model saved to", MODEL_PATH)
    print("Metrics saved to", METRICS_PATH)
    return metrics


if __name__ == "__main__":
    train()
