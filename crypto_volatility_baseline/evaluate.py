
import pandas as pd, joblib
from data_prep import load_and_prepare

art = joblib.load("artifacts/volatility_model.pkl")
feat_cols = art["features"]
pipe = art["pipeline"]

df = load_and_prepare("dataset.csv").dropna(subset=feat_cols)
pred = pipe.predict(df[feat_cols])
out = df[["ds","sym","close"]].copy()
out["pred_vol_7d_ahead"] = pred
out.sort_values(["sym","ds"]).to_csv("artifacts/predictions.csv", index=False)
print("Predictions saved to artifacts/predictions.csv")
