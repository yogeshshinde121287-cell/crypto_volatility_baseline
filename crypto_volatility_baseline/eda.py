
import pandas as pd, seaborn as sns, matplotlib.pyplot as plt
from data_prep import load_and_prepare

d = load_and_prepare("dataset.csv")

print("Date range", d["ds"].min().date(), "to", d["ds"].max().date())
print("Cryptos", d["sym"].nunique())
print(d[["open","high","low","close","volume","marketcap"]].isna().mean().round(3))

sns.set_context("talk")
sns.lineplot(data=d.sort_values("ds").head(500), x="ds", y="close", hue="sym", legend=False)
plt.title("Sample Close Series (first 500 rows)")
plt.tight_layout(); plt.savefig("artifacts/eda_sample_series.png"); plt.close()

sns.histplot(d["rv_7d"].dropna(), bins=60)
plt.title("Realized Volatility (7d) Distribution")
plt.tight_layout(); plt.savefig("artifacts/eda_rv7_hist.png"); plt.close()

sns.heatmap(d[["ret_1d","rv_7d","rv_14d","rv_30d","atr_7d","liq_ratio","log_vol","log_mcap"]].corr(), cmap="Blues")
plt.title("Feature Correlation")
plt.tight_layout(); plt.savefig("artifacts/eda_corr.png"); plt.close()

print("EDA plots saved to artifacts/: eda_sample_series.png, eda_rv7_hist.png, eda_corr.png")
