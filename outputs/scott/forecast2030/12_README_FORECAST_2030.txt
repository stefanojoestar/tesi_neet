SCOTT FORECAST 2030
===================

PURPOSE
-------
Extend SCOTT from one-step prediction to defensible multi-horizon forecasting.

BACKTEST
--------
Forecast horizons:
    h = 1,...,7

Forecast origins:
    historical years beginning at 2012

Models:
    Persistence
    Drift
    Linear trend full history
    Linear trend 5-year window
    Linear trend 8-year window

No future socioeconomic covariates are invented.

WHY NOT RECURSIVE XGBOOST?
--------------------------
The existing SCOTT XGBoost model uses contemporaneous structural covariates.
Those future covariates are unknown for 2024-2030.

Recursively forecasting NEETRATE while silently holding or fabricating future
GDP/UNEMP/INAC/etc. would mix assumptions with model evidence.

Therefore:
- XGBoost remains part of SCOTT Predict / Explain;
- SCOTT Forecast 2030 uses models that can be honestly backtested at horizons
  1-7 using only the observed NEETRATE history.

MODEL SELECTION
---------------
For each horizon h, the model with the lowest historical backtest RMSE is used
for the baseline 2024-2030 forecast.

UNCERTAINTY
-----------
The 80% interval is empirical:
historical signed forecast errors for the selected model/horizon are used to
construct a forecast band.

This is a forecasting uncertainty band, not a causal confidence interval.

OUTPUT
------
12_multihorizon_predictions.csv
12_metrics_by_horizon.csv
12_best_model_by_horizon.csv
12_error_profile_by_horizon.csv
12_SCOTT_FORECAST_2024_2030.csv
12_SCOTT_2030_COUNTRY_SUMMARY.csv

INTERPRETATION
--------------
A 2030 forecast should always be reported together with:
- forecast horizon;
- historically observed error at that horizon;
- uncertainty interval;
- explicit statement that it is a baseline projection, not a deterministic
  prediction of the future.