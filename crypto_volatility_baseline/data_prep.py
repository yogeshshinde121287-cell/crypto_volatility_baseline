
import pandas as pd
import numpy as np

def load_and_prepare(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df.rename(columns={c: c.strip().lower() for c in df.columns})

    if "date" in df:
        df["ds"] = pd.to_datetime(df["date"], errors="coerce")
    elif "timestamp" in df:
        df["ds"] = pd.to_datetime(df["timestamp"], errors="coerce")
    else:
        raise ValueError("date or timestamp column required")

    sym = "crypto_name" if "crypto_name" in df else ("symbol" if "symbol" in df else None)
    if sym is None:
        raise ValueError("crypto identifier column crypto_name or symbol required")

    for c in ["open","high","low","close","volume","marketcap"]:
        if c not in df:
            df[c] = np.nan

    df = df.sort_values([sym, "ds"]).reset_index(drop=True)

    def featurize(g: pd.DataFrame) -> pd.DataFrame:
        g = g.copy()
        g["log_close"] = np.log(g["close"].replace(0, np.nan))
        g["ret_1d"] = g["log_close"].diff()
        g["rv_7d"]  = g["ret_1d"].rolling(7).std(ddof=0)
        g["rv_14d"] = g["ret_1d"].rolling(14).std(ddof=0)
        g["rv_30d"] = g["ret_1d"].rolling(30).std(ddof=0)

        tr = np.maximum.reduce([
            (g["high"]-g["low"]).abs(),
            (g["high"]-g["close"].shift()).abs(),
            (g["low"] -g["close"].shift()).abs()
        ])
        g["atr_7d"] = pd.Series(tr, index=g.index).rolling(7).mean()

        g["ma_7"]  = g["close"].rolling(7).mean()
        g["ma_21"] = g["close"].rolling(21).mean()
        g["bb_width_20"] = g["close"].rolling(20).std(ddof=0) / (g["close"].rolling(20).mean()+1e-9)

        g["liq_ratio"] = g["volume"].replace(0, np.nan) / g["marketcap"].replace(0, np.nan)
        g["log_vol"]   = np.log1p(g["volume"].clip(lower=0))
        g["log_mcap"]  = np.log1p(g["marketcap"].clip(lower=0))
        g["dow"]       = g["ds"].dt.weekday

        g["target_rv7_ahead"] = g["rv_7d"].shift(-7)
        g["sym"] = g[sym]
        return g

    out = df.groupby(sym, group_keys=False).apply(featurize)
    out = out.dropna(subset=["target_rv7_ahead"])
    return out

if __name__ == "__main__":
    d = load_and_prepare("dataset.csv")
    d.to_parquet("artifacts/feat.parquet", index=False)
    print("Prepared features saved to artifacts/feat.parquet", d.shape)
