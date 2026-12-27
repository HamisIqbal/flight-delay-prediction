"""
Flight Delay Prediction System
Deliverable 3: Deployment and Frontend - Final Model Training

Course: Data Science (V9)
Submitted by:
    Hamis Iqbal (F20242661206)
    Hafiz Muhammad Uneeb Qaiser (F20242661210)

Trains the final model selected in Deliverable 2 (tuned Random Forest) and saves
everything the web app needs:
    model/flight_delay_model.joblib   trained pipeline (encoding + Random Forest)
    model/model_info.json             test-set metrics and model settings
    app_data/routes.csv               origin-destination pairs with distance and delay rate
    app_data/airlines.csv             airline codes and names
    app_data/stats_*.csv              delay percentages used for the charts in the app

Run from this folder:  python train_final_model.py
"""

import json
import os

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

RANDOM_STATE = 42
os.makedirs("model", exist_ok=True)
os.makedirs("app_data", exist_ok=True)

# ======================================================================
# 1. Load cleaned data (output of Deliverable 1)
# ======================================================================
df = pd.read_csv("data/flights_cleaned.csv")
day_map = {"Monday": 0, "Tuesday": 1, "Wednesday": 2, "Thursday": 3,
           "Friday": 4, "Saturday": 5, "Sunday": 6}
df["day_of_week_num"] = df["day_of_week"].map(day_map)
print("Rows:", len(df))

# ======================================================================
# 2. Features and 80/20 split (same as Deliverable 2)
# ======================================================================
text_cols = ["season", "carrier", "origin", "dest"]
num_cols = ["month", "day_of_week_num", "dep_hour", "is_weekend", "distance"]
features = text_cols + num_cols

X = df[features]
y = df["is_delayed"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE)

# ======================================================================
# 3. Final model: tuned Random Forest (best parameters from Deliverable 2)
# ======================================================================
best_params = {"n_estimators": 100, "max_depth": None, "min_samples_leaf": 20,
               "max_features": 0.5}

model = Pipeline([
    ("prep", ColumnTransformer([
        ("ordinal", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), text_cols),
        ("pass", "passthrough", num_cols)])),
    ("model", RandomForestClassifier(class_weight="balanced", n_jobs=-1,
                                     random_state=RANDOM_STATE, **best_params)),
])
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
metrics = {
    "accuracy": round(accuracy_score(y_test, y_pred), 4),
    "precision": round(precision_score(y_test, y_pred), 4),
    "recall": round(recall_score(y_test, y_pred), 4),
    "f1": round(f1_score(y_test, y_pred), 4),
}
print("Test set metrics:", metrics)

joblib.dump(model, "model/flight_delay_model.joblib", compress=3)

info = {
    "model": "Random Forest (tuned)",
    "parameters": {**best_params, "class_weight": "balanced"},
    "features": features,
    "train_rows": len(X_train),
    "test_rows": len(X_test),
    "test_metrics": metrics,
    "base_delay_rate": round(float(y.mean()), 4),
    "data": "BTS on-time data, flights from JFK, LGA and EWR, 2013",
}
with open("model/model_info.json", "w") as f:
    json.dump(info, f, indent=2)

# ======================================================================
# 4. Lookup tables and summary statistics for the web app
# ======================================================================
routes = (df.groupby(["origin", "dest"])
            .agg(distance=("distance", "median"), flights=("is_delayed", "size"),
                 delay_rate=("is_delayed", "mean"))
            .reset_index())
routes["distance"] = routes["distance"].round().astype(int)
routes["delay_rate"] = (routes["delay_rate"] * 100).round(2)
routes.to_csv("app_data/routes.csv", index=False)

airline_carriers = (df.groupby(["carrier", "airline_name"])
                      .agg(flights=("is_delayed", "size"), delay_rate=("is_delayed", "mean"))
                      .reset_index())
airline_carriers["delay_rate"] = (airline_carriers["delay_rate"] * 100).round(2)
airline_carriers.to_csv("app_data/airlines.csv", index=False)

# Which airline flies which route (used to filter the destination list)
df[["carrier", "origin", "dest"]].drop_duplicates().to_csv("app_data/carrier_routes.csv", index=False)

for col, name in [("dep_hour", "hour"), ("month", "month"), ("day_of_week_num", "weekday")]:
    s = (df.groupby(col)["is_delayed"].agg(["size", "mean"]).reset_index()
           .rename(columns={col: name, "size": "flights", "mean": "delay_rate"}))
    s["delay_rate"] = (s["delay_rate"] * 100).round(2)
    s.to_csv(f"app_data/stats_{name}.csv", index=False)

print("Saved model and app data.")
