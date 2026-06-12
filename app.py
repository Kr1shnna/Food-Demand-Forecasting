import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from flask import Flask, Response, jsonify, request

BASE_DIR = Path(__file__).resolve().parent
CSV_PATH = BASE_DIR / "Food demand.csv"

app = Flask(__name__)

model = pickle.load(open(BASE_DIR / "food_demand_model.pkl", "rb"))
scaler = pickle.load(open(BASE_DIR / "scaler.pkl", "rb"))
model_columns = pickle.load(open(BASE_DIR / "model_columns.pkl", "rb"))


def load_encoding_meta():
    meta_path = BASE_DIR / "encoding_meta.pkl"
    if meta_path.exists():
        with open(meta_path, "rb") as f:
            return pickle.load(f)

    data = pd.read_csv(CSV_PATH)
    data["center_id"] = data["center_id"].astype("category")
    data["meal_id"] = data["meal_id"].astype("category")
    center_categories = list(data["center_id"].cat.categories)
    meal_categories = list(data["meal_id"].cat.categories)
    return {
        "center_categories": center_categories,
        "meal_categories": meal_categories,
        "reference_center_id": center_categories[0],
        "reference_meal_id": meal_categories[0],
    }


ENCODING = load_encoding_meta()
CENTER_IDS = [int(x) for x in ENCODING["center_categories"]]
MEAL_IDS = [int(x) for x in ENCODING["meal_categories"]]
VALID_CENTER_IDS = set(CENTER_IDS)
VALID_MEAL_IDS = set(MEAL_IDS)


def get_model_options():
    return {
        "center_ids": CENTER_IDS,
        "meal_ids": MEAL_IDS,
        "reference_center_id": int(ENCODING["reference_center_id"]),
        "reference_meal_id": int(ENCODING["reference_meal_id"]),
        "week_range": {"min": 1, "max": 150},
    }


def build_features(data):
    """Build feature row using the same encoding as model training."""
    center_id = int(data["center_id"])
    meal_id = int(data["meal_id"])

    row = pd.DataFrame(
        [
            {
                "week": float(data["week"]),
                "checkout_price": float(data["checkout_price"]),
                "base_price": float(data["base_price"]),
                "emailer_for_promotion": int(data["emailer_for_promotion"]),
                "homepage_featured": int(data["homepage_featured"]),
                "center_id": center_id,
                "meal_id": meal_id,
            }
        ]
    )

    row["discount"] = row["base_price"] - row["checkout_price"]
    row["price_ratio"] = row["checkout_price"] / (row["base_price"] + 1)
    row["discount_percent"] = row["discount"] / (row["base_price"] + 1)
    row["promo_effect"] = row["emailer_for_promotion"] + row["homepage_featured"]
    row["promo_combo"] = row["emailer_for_promotion"] * row["homepage_featured"]
    row["week_sin"] = np.sin(2 * np.pi * row["week"] / 52)
    row["week_cos"] = np.cos(2 * np.pi * row["week"] / 52)

    row["center_id"] = pd.Categorical(row["center_id"], categories=CENTER_IDS)
    row["meal_id"] = pd.Categorical(row["meal_id"], categories=MEAL_IDS)
    row = pd.get_dummies(row, columns=["center_id", "meal_id"], drop_first=True)

    return row.reindex(columns=model_columns, fill_value=0)


def validate_ids(center_id, meal_id):
    errors = []
    if center_id not in VALID_CENTER_IDS:
        errors.append(
            f"center_id {center_id} is not in the training data. "
            f"Valid examples: {CENTER_IDS[:8]}... (see /api/options)."
        )
    if meal_id not in VALID_MEAL_IDS:
        errors.append(
            f"meal_id {meal_id} is not in the training data. "
            f"Valid examples: {MEAL_IDS[:8]}... (see /api/options)."
        )
    return errors


@app.route("/")
def index():
    """Serve index.html with valid IDs embedded (no extra fetch required)."""
    html_path = BASE_DIR / "index.html"
    html = html_path.read_text(encoding="utf-8")
    options_script = (
        f"<script>window.MODEL_OPTIONS = {json.dumps(get_model_options())};</script>"
    )
    marker = "<!-- MODEL_OPTIONS -->"
    if marker in html:
        html = html.replace(marker, options_script)
    else:
        html = html.replace("</head>", options_script + "\n</head>", 1)
    return Response(html, mimetype="text/html")


@app.route("/api/options")
def api_options():
    return jsonify(get_model_options())


@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json()
        required = [
            "week",
            "center_id",
            "meal_id",
            "checkout_price",
            "base_price",
            "emailer_for_promotion",
            "homepage_featured",
        ]
        missing = [field for field in required if field not in data]
        if missing:
            return jsonify({"error": f"Missing fields: {', '.join(missing)}"}), 400

        center_id = int(data["center_id"])
        meal_id = int(data["meal_id"])
        id_errors = validate_ids(center_id, meal_id)
        if id_errors:
            return jsonify({"error": " ".join(id_errors)}), 400

        features = build_features(data)
        scaled = scaler.transform(features)
        prediction = float(model.predict(scaled)[0])
        rounded = max(0, round(prediction))

        return jsonify({"prediction": rounded, "raw_prediction": round(prediction, 2)})

    except (TypeError, ValueError) as exc:
        return jsonify({"error": "Invalid input values. Please check your form."}), 400
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


if __name__ == "__main__":
    app.run(debug=True, port=5000)
