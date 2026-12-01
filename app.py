"""
Predictive Maintenance website (Flask + Bootstrap 5).

Run:  python app.py      then open http://127.0.0.1:5000
"""
import json
import os

import joblib
import pandas as pd
from flask import Flask, jsonify, render_template, request

import train_model

app = Flask(__name__)

# ---- load (or train) the model once at start-up ----
if not (os.path.exists(train_model.MODEL_PATH) and os.path.exists(train_model.METRICS_PATH)):
    print("model.pkl / metrics.json not found - training now (takes ~30 seconds)...")
    train_model.train()

model = joblib.load(train_model.MODEL_PATH)
with open(train_model.METRICS_PATH) as f:
    METRICS = json.load(f)

THRESHOLD = METRICS["threshold"]

# slider limits taken from the notebook's dashboard
LIMITS = {
    "air_temp": (295, 305),
    "process_temp": (305, 315),
    "speed": (1000, 3000),
    "torque": (3, 80),
    "tool_wear": (0, 250),
}


@app.route("/")
def index():
    return render_template("index.html", metrics=METRICS, active="predict")


@app.route("/performance")
def performance():
    return render_template("performance.html", m=METRICS, active="performance")


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(silent=True) or {}
    try:
        machine_type = str(data["type"]).upper()
        if machine_type not in ("L", "M", "H"):
            raise ValueError("Machine type must be L, M or H.")

        values = {
            "air_temp": float(data["airTemp"]),
            "process_temp": float(data["processTemp"]),
            "speed": float(data["speed"]),
            "torque": float(data["torque"]),
            "tool_wear": float(data["toolWear"]),
        }
        for key, (lo, hi) in LIMITS.items():
            if not lo <= values[key] <= hi:
                raise ValueError(f"{key} must be between {lo} and {hi}.")
    except KeyError as exc:
        return jsonify(error=f"Missing field: {exc.args[0]}"), 400
    except (ValueError, TypeError) as exc:
        return jsonify(error=str(exc)), 400

    row = pd.DataFrame(
        {
            "Type": [machine_type],
            "Air temperature": [values["air_temp"]],
            "Process temperature": [values["process_temp"]],
            "Rotational speed": [values["speed"]],
            "Torque": [values["torque"]],
            "Tool wear": [values["tool_wear"]],
        }
    )
    probability = float(model.predict_proba(row)[0][1])
    return jsonify(
        probability=probability,
        failure=probability >= THRESHOLD,
        threshold=THRESHOLD,
    )


if __name__ == "__main__":
    app.run(debug=True, use_reloader=False)
