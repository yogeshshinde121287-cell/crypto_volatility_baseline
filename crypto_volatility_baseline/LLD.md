
# Low Level Design

featurize(group)
- ret_1d = diff(log(close))
- rv_7d, rv_14d, rv_30d: rolling std of returns
- atr_7d: rolling mean of true range
- ma_7, ma_21, bb_width_20
- Liquidity: liq_ratio, log_vol, log_mcap
- Calendar: dow
- Target: target_rv7_ahead = rv_7d shifted by minus 7

Split
- Time quantiles: 0.70 train, 0.15 val, 0.15 test

IO
- Inputs: dataset.csv
- Outputs: model pkl, metrics.json, predictions.csv
