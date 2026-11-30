import os
import json
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from src.data_loader import load_data


def evaluate_model(model, X_test, y_test):
    predictions = model.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)
    rmse = mean_squared_error(y_test, predictions) ** 0.5
    r2 = r2_score(y_test, predictions)

    return {
        "MAE": round(float(mae), 4),
        "RMSE": round(float(rmse), 4),
        "R2": round(float(r2), 4)
    }


def train():

    print("Loading dataset...")

    df = load_data()

    X = df.drop(columns=["house_price"])
    y = df["house_price"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    models = {
        "Linear Regression": LinearRegression(),

        "Random Forest": RandomForestRegressor(
            n_estimators=200,
            max_depth=20,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1
        )
    }

    results = {}
    trained_models = {}

    os.makedirs("models", exist_ok=True)
    os.makedirs("reports", exist_ok=True)

    for name, estimator in models.items():

        print(f"\nTraining {name}...")

        pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", estimator)
        ])

        pipeline.fit(X_train, y_train)

        metrics = evaluate_model(
            pipeline,
            X_test,
            y_test
        )

        results[name] = metrics
        trained_models[name] = pipeline

        print(f"Results: {metrics}")

    best_model_name = max(
        results,
        key=lambda name: results[name]["R2"]
    )

    best_model = trained_models[best_model_name]

    joblib.dump(
        best_model,
        "models/house_price_model.pkl"
    )

    with open(
        "reports/model_metrics.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(results, file, indent=4)

    with open(
        "reports/best_model.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            {"best_model": best_model_name},
            file,
            indent=4
        )

    print("\n-----------------------------")
    print("TRAINING COMPLETED!")
    print("-----------------------------")
    print("Best model:", best_model_name)
    print("Metrics:", results[best_model_name])
    print("Model saved successfully!")


if __name__ == "__main__":
    train()