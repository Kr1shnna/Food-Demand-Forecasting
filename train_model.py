"""Train model and save artifacts used by app.py."""
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

BASE_DIR = Path(__file__).resolve().parent
CSV_PATH = BASE_DIR / "Food demand.csv"


def prepare_data():
    data = pd.read_csv(CSV_PATH)
    data["center_id"] = data["center_id"].astype("category")
    data["meal_id"] = data["meal_id"].astype("category")

    center_categories = list(data["center_id"].cat.categories)
    meal_categories = list(data["meal_id"].cat.categories)

    data["discount"] = data["base_price"] - data["checkout_price"]
    data["price_ratio"] = data["checkout_price"] / (data["base_price"] + 1)
    data["discount_percent"] = data["discount"] / (data["base_price"] + 1)
    data["promo_effect"] = data["emailer_for_promotion"] + data["homepage_featured"]
    data["promo_combo"] = data["emailer_for_promotion"] * data["homepage_featured"]
    data["week_sin"] = np.sin(2 * np.pi * data["week"] / 52)
    data["week_cos"] = np.cos(2 * np.pi * data["week"] / 52)

    data = pd.get_dummies(data, columns=["center_id", "meal_id"], drop_first=True)

    X = data.drop(columns=["num_orders", "id"])
    y = data["num_orders"]
    return X, y, center_categories, meal_categories


def main():
    X, y, center_categories, meal_categories = prepare_data()

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    model = RandomForestRegressor(
        n_estimators=400,
        max_depth=15,
        min_samples_split=5,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train_scaled, y_train)

    y_pred = model.predict(X_test_scaled)
    print("MSE:", mean_squared_error(y_test, y_pred))
    print("R2:", r2_score(y_test, y_pred))

    with open(BASE_DIR / "food_demand_model.pkl", "wb") as f:
        pickle.dump(model, f)
    with open(BASE_DIR / "scaler.pkl", "wb") as f:
        pickle.dump(scaler, f)
    with open(BASE_DIR / "model_columns.pkl", "wb") as f:
        pickle.dump(list(X.columns), f)
    with open(BASE_DIR / "encoding_meta.pkl", "wb") as f:
        pickle.dump(
            {
                "center_categories": center_categories,
                "meal_categories": meal_categories,
                "reference_center_id": center_categories[0],
                "reference_meal_id": meal_categories[0],
            },
            f,
        )

    print("Saved model artifacts to", BASE_DIR)


if __name__ == "__main__":
    main()
