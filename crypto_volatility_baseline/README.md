
# Crypto Volatility Prediction (Baseline)

A ready to submit baseline for predicting 7 day ahead crypto volatility using daily OHLCV and market cap.

## Quick start
```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python train.py                # trains model and writes metrics to artifacts/metrics.json
python evaluate.py             # writes predictions to artifacts/predictions.csv

streamlit run app.py           # local inference UI
```

## Data
Place `dataset.csv` at the repo root. Expected columns (case insensitive):
`date` or `timestamp`, `crypto_name` or `symbol`, `open`, `high`, `low`, `close`, `volume`, `marketcap`.

## What this includes
- Feature engineering: returns, realized vol windows (7, 14, 30), ATR 7, MAs, Bollinger width, liquidity, calendar
- Target: future 7 day realized volatility
- Time based split: 70, 15, 15
- Metrics: MAE, RMSE, R2
- Docs: HLD.md, LLD.md, REPORT.md
- Simple Streamlit app (app.py)
