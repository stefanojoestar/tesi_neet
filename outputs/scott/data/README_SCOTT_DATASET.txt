SCOTT DATASET v1.0
==================

FORECASTING TASK
----------------
Predict:
    NEETRATE(i,t+1)

using only information available at time t.

FEATURE YEARS
-------------
2007-2022

TARGET YEARS
------------
2008-2023

FEATURE GROUPS
--------------
Current state:
    NEETRATE(t)

Structural:
    UNEMP, EMP, DROPOUT, TERED, AROPE, SPEXP, FAMEXP, GDP, GINI, HOUSE, HEALTH, TEMP, INTERNET, OVQ, LIFEXP, INAC, EDEXP, SUICIDE, CRIME, PENSEXP

EIRI:
    EIRI_Z(t)

Dynamic:
    NEET_LAG1
    NEET_CHANGE_1Y
    EIRI_LAG1
    EIRI_CHANGE_1Y

EXCLUSIONS
----------
NEET decompositions:
    FORNEET, NATNEET, FORGAP, MNEET, FNEET, GGAP

Technical AROPE variables:
    AROPE_OLD, AROPE_NEW

RATIONALE
---------
The NEET decomposition variables are not used in the main SCOTT model
because they are alternative decompositions of the target construct and
would make the prediction task unnecessarily close to a reconstruction
of NEETRATE itself.

MISSING DATA
------------
No imputation is performed in this script.

All preprocessing parameters, including imputation and scaling for models
that require them, must be fitted on each training fold only.

VALIDATION
----------
Walk-forward / expanding-window validation.

The fold manifest starts testing at target year:
    2013

No random train/test split should be used for the final results.

NEXT
----
08_scott_baselines.py

Benchmark hierarchy:
    1. Naive persistence
    2. Ridge
    3. Random Forest

Then:
    09_scott_xgboost.py
    10_scott_explain.py
    Qwen/Ollama integration
    Streamlit mini-app