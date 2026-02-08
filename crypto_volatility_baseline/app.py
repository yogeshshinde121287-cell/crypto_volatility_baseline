
import streamlit as st, pandas as pd, joblib

st.title("Crypto Volatility Predictor")
art = joblib.load("artifacts/volatility_model.pkl")
pipe = art["pipeline"]
feat_cols = art["features"]

st.caption("Upload a CSV with the engineered feature columns to get predictions")
up = st.file_uploader("Upload features CSV (columns: " + ", ".join(feat_cols) + ")", type=["csv"])
if up:
    X = pd.read_csv(up)
    missing = [c for c in feat_cols if c not in X.columns]
    if missing:
        st.error(f"Missing columns: {missing}")
    else:
        yhat = pipe.predict(X[feat_cols])
        X["pred_vol_7d_ahead"] = yhat
        st.dataframe(X.tail(25))
        st.download_button("Download predictions", X.to_csv(index=False).encode("utf-8"), "predictions.csv")
