SCOTT BASELINE BENCHMARKS
=========================

MODELS
------
1. Naive persistence:
       prediction(t+1) = NEETRATE(t)

2. Ridge regression

3. Random Forest

VALIDATION
----------
Expanding-window walk-forward validation.

Test target years:
    2013-2023

No random train/test split is used.

PREPROCESSING
-------------
Ridge:
    median imputation -> standardization -> Ridge

Random Forest:
    median imputation -> Random Forest

All imputation/scaling parameters are estimated inside each
training fold only.

ABLATION
--------
Each ML baseline is tested:
    - with EIRI;
    - without EIRI.

EIRI-related features removed in the no-EIRI condition:
    EIRI_Z
    EIRI_LAG1
    EIRI_CHANGE_1Y

INTERPRETATION
--------------
The naive persistence model is a critical benchmark because
NEETRATE exhibits strong temporal persistence.

A more complex model should not be considered useful merely
because it has a high R2. It should improve genuinely
out-of-sample performance relative to persistence.

NEXT
----
09_scott_xgboost.py