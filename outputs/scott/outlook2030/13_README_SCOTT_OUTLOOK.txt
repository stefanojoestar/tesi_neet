SCOTT OUTLOOK 2030
==================

ARCHITECTURE
------------
Observed data:
    through 2023

Validated short-term forecast:
    2024

Scenario outlook:
    2025-2030

The 2025-2030 trajectories are NOT point forecasts.

SCENARIO CONSTRUCTION
---------------------
Each country's historical consecutive annual NEETRATE changes are used.

Improvement:
    25th percentile of historical annual change

Baseline:
    median historical annual change

Adverse:
    75th percentile of historical annual change

If fewer than 8 valid annual changes are available, pooled European
quantiles are used.

WHY
---
Module 12 demonstrated that persistence is the best backtested model at
every horizon h=1,...,7, but a pure persistence forecast is flat and becomes
progressively uncertain.

Rather than fabricate future socioeconomic covariates for XGBoost, this
module separates:

    forecast      = validated short-term statistical prediction
    outlook       = transparent long-term what-if trajectories

UNCERTAINTY
-----------
The historical 80% error envelope comes from module 12's empirical signed
forecast errors by horizon.

It is displayed around the baseline outlook for context.

It should NOT be interpreted as a causal confidence interval or as a formal
probability distribution over the three scenarios.

DASHBOARD
---------
Recommended presentation:

Forecast:
    2024 point forecast + historical error interval

Outlook 2030:
    Improvement / Baseline / Adverse scenario selector

Historical validation:
    multi-horizon RMSE degradation from module 12