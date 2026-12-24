"""Flask app: a recovery prediction API, its web form, and the Lost & Found Matcher."""
import os
import pickle

import numpy as np
import pandas as pd
from flask import Flask, jsonify, render_template, request

import matcher

# Load the saved model once, when the server starts
BASE = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(BASE, "bike_model.pkl"), "rb") as f:
    bundle = pickle.load(f)

model = bundle["model"]
THRESHOLD = bundle["threshold"]
NUM_FEATURES = bundle["num_features"]
CAT_FEATURES = bundle["cat_features"]
FEATURES = NUM_FEATURES + CAT_FEATURES

# Dropdown choices for the web form, taken from the categories the model learned
encoder = model.named_steps["prep"].named_transformers_["cat"].named_steps["onehot"]
OPTIONS = {col: [v for v in cats if v != "MISSING"]
           for col, cats in zip(CAT_FEATURES, encoder.categories_)}
MONTHS = ["January", "February", "March", "April", "May", "June", "July",
          "August", "September", "October", "November", "December"]
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
OPTIONS["OCC_MONTH"] = [m for m in MONTHS if m in OPTIONS["OCC_MONTH"]]
OPTIONS["OCC_DOW"] = [d for d in DAYS if d in OPTIONS["OCC_DOW"]]

BIKE_TYPES = {"MT": "Mountain", "RG": "Regular", "RC": "Racer", "EL": "Electric",
              "TO": "Touring", "SC": "Scooter", "BM": "BMX", "FO": "Folding",
              "TR": "Tricycle", "OT": "Other", "RE": "Recumbent", "TA": "Tandem",
              "UN": "Unicycle"}

# Lost & Found Matcher data, created by build_matcher.py
found = matcher.load_found(os.path.join(BASE, "found_bikes.csv"))
MAKES = sorted(set(matcher.MAKE_CODES.values()))

app = Flask(__name__)


def score(df):
    """Clean a table of bikes and return the model's risk scores."""
    df = df[FEATURES].copy()
    for c in NUM_FEATURES:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.replace({None: np.nan, "": np.nan})
    return model.predict_proba(df)[:, 1]


def label(s):
    return "Higher chance of recovery" if s >= THRESHOLD else "Lower chance of recovery"


@app.route("/", methods=["GET"])
def home():
    """Confirm the server is running."""
    return "Bicycle theft API is running. Send a POST request to /predict, or open /form or /match"


@app.route("/predict", methods=["POST"])
def predict():
    """Score one or more bikes sent as JSON."""
    data = request.get_json()
    if data is None:
        return jsonify({"error": "Send the bike details as JSON"}), 400
    if isinstance(data, dict):  # a single bike
        data = [data]

    df = pd.DataFrame(data)
    missing = [c for c in FEATURES if c not in df.columns]
    if missing:
        return jsonify({"error": f"Missing fields: {missing}"}), 400

    return jsonify([{"risk_score": round(float(s), 3), "prediction": label(s)}
                    for s in score(df)])


@app.route("/form", methods=["GET", "POST"])
def form():
    """Show the prediction form and its result."""
    result = None
    if request.method == "POST":
        row = {c: request.form.get(c) for c in FEATURES}
        s = float(score(pd.DataFrame([row]))[0])
        result = {"risk_score": round(s, 3), "prediction": label(s),
                  "higher": s >= THRESHOLD}
    return render_template("index.html", options=OPTIONS, bike_types=BIKE_TYPES,
                           result=result, values=request.form)


@app.route("/match", methods=["GET", "POST"])
def match():
    """Search the found bikes for the closest matches to a stolen one."""
    results = None
    n_window = None
    if request.method == "POST":
        bike = {
            "date": request.form.get("date"),
            "make": request.form.get("make"),
            "colour": request.form.get("colour"),
            "type": request.form.get("type"),
            "division": request.form.get("division"),
            "speed": request.form.get("speed") or None,
        }
        m = matcher.find_matches(bike, found, min_score=1)  # must share at least one detail
        n_window = int(((found["DATE"] >= pd.to_datetime(bike["date"])) &
                        (found["DATE"] <= pd.to_datetime(bike["date"]) + pd.Timedelta(days=90))).sum())
        results = []
        for _, r in m.iterrows():
            results.append({
                "date_found": r["DATE"].strftime("%Y-%m-%d"),
                "days_after": int(r["DAYS_AFTER_THEFT"]),
                "make": r["MAKE"] if isinstance(r["MAKE"], str) else "Unknown",
                "model": r["BIKE_MODEL"] if isinstance(r["BIKE_MODEL"], str) else "-",
                "colour": matcher.COLOURS.get(r["COLOUR"], r["COLOUR"]),
                "type": BIKE_TYPES.get(r["TYPE"], r["TYPE"]),
                "speed": "-" if pd.isna(r["BIKE_SPEED"]) else int(r["BIKE_SPEED"]),
                "division": r["DIVISION"],
                "score": int(r["SCORE"]),
            })
    return render_template("match.html", makes=MAKES, colours=matcher.COLOURS,
                           bike_types=BIKE_TYPES, divisions=OPTIONS["DIVISION"],
                           n_found=len(found), n_window=n_window, results=results, values=request.form)


if __name__ == "__main__":
    app.run(port=5000)
