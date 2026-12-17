SCOTT XGBOOST – METHODOLOGICAL NOTES
====================================

PRIMARY QUESTION
----------------
Does XGBoost improve one-year-ahead NEETRATE forecasting relative
to naive persistence?

FEATURE SETS
------------
1. with_EIRI
2. without_EIRI
3. structural_only_without_current_NEET

The third specification removes:
    NEETRATE
    NEET_LAG1
    NEET_CHANGE_1Y
    EIRI_Z
    EIRI_LAG1
    EIRI_CHANGE_1Y

Its purpose is not necessarily to maximize forecast accuracy.
It tests whether structural socioeconomic conditions alone contain
prospective information about next-year NEET vulnerability.

VALIDATION
----------
Expanding-window walk-forward validation.

No random split is used for final metrics.

HYPERPARAMETER TUNING
---------------------
Within each outer training fold, the latest available target year is
used as an inner temporal validation set.

Eight candidate configurations are evaluated because the panel is limited
in size. A massive hyperparameter search would add computational cost and
risk overfitting the validation procedure itself.

MISSING DATA
------------
Median imputation is fitted separately inside each training fold. Variables
that are entirely missing in a historical training window are excluded from
that fold and may enter later folds once observations become available.

EIRI ABLATION
-------------
The main XGBoost model is estimated both with and without EIRI-related
features.

For validation, all EIRI indicators and AROPE bridge parameters are fitted
within each training time window; lag and change are rebuilt consistently. The with/without EIRI comparison is evaluated on the exact same
paired country-year test sample.

INTERPRETATION
--------------
If XGBoost fails to beat persistence, the result must be reported.
SCOTT is not defined as "XGBoost at all costs".

The best validated predictive specification will be passed to:
    10_scott_explain.py

where SHAP-based global and local explanations will be produced.

NEXT
----
10_scott_explain.py
Qwen/Ollama integration
Streamlit mini-app