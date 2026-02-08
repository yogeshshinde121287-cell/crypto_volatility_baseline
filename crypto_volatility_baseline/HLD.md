
# High Level Design

Goal: Predict 7 day ahead realized volatility per crypto.

Flow
- CSV to per symbol sorting to rolling features to train (time based split) to evaluation to artifacts
- Model: StandardScaler and RandomForestRegressor
- Metrics: MAE, RMSE, R2 (validation and test)
- Deployment: joblib pipeline and Streamlit UI (local)

Artifacts
- artifacts/volatility_model.pkl
- artifacts/metrics.json
- artifacts/predictions.csv
