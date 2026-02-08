
import os, json, math
import pandas as pd
from data_prep import load_and_prepare
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib

os.makedirs("artifacts", exist_ok=True)

df = load_and_prepare("dataset.csv")
feature_cols = [
    "ret_1d","rv_7d","rv_14d","rv_30d","atr_7d","ma_7","ma_21",
    "bb_width_20","liq_ratio","log_vol","log_mcap","dow"
]
df = df.dropna(subset=feature_cols)
X = df[feature_cols].astype(float)
y = df["target_rv7_ahead"].astype(float)

cut1 = df["ds"].quantile(0.70)
cut2 = df["ds"].quantile(0.85)
train = df["ds"] <= cut1
val   = (df["ds"] > cut1) & (df["ds"] <= cut2)
test  = df["ds"] > cut2

pipe = Pipeline([
    ("scaler", StandardScaler(with_mean=False)),
    ("rf", RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1))
])
pipe.fit(X[train], y[train])

def scores(y_true, y_pred):
    return dict(
        MAE = float(mean_absolute_error(y_true, y_pred)),
        RMSE = float(math.sqrt(mean_squared_error(y_true, y_pred))),
        R2 = float(r2_score(y_true, y_pred))
    )

metrics = {
    "val":  scores(y[val],  pipe.predict(X[val])),
    "test": scores(y[test], pipe.predict(X[test])),
    "counts": dict(train_n=int(train.sum()), val_n=int(val.sum()), test_n=int(test.sum())),
    "features": feature_cols
}

joblib.dump(dict(pipeline=pipe, features=feature_cols), "artifacts/volatility_model.pkl")
with open("artifacts/metrics.json","w") as f: json.dump(metrics, f, indent=2)

print("Model saved to artifacts/volatility_model.pkl")
print(json.dumps(metrics, indent=2))
