SCOTT EXPLAIN
=============

PURPOSE
-------
SCOTT Explain is distinct from SCOTT Predict.

SCOTT Predict evaluates one-year-ahead forecast accuracy and showed that
naive persistence is the strongest overall benchmark.

SCOTT Explain instead estimates a structural XGBoost model excluding:
- current NEETRATE;
- NEET lags / NEET change;
- EIRI and EIRI-derived features;
- INAC (potential overlap with the NEET definition).

WHY
---
The aim is to identify which observed socioeconomic conditions contribute
most strongly to the model's predicted next-year NEET vulnerability.

SHAP
----
SHAP values decompose a model prediction around its expected prediction.

Positive SHAP:
    pushes predicted NEETRATE upward.

Negative SHAP:
    pushes predicted NEETRATE downward.

IMPORTANT:
SHAP values are NOT causal effects.
Historical explanations use one model fitted through target 2022.
AROPE uses the same training-cutoff harmonization as the B ablation.
The 2023 check is for the modal-parameter Explain model, not the fold-specific B model.

QWEN
----
The JSON/JSONL outputs are intended as grounded context for the later
Qwen/Ollama layer. Qwen should explain the computed outputs rather than
performing its own statistical inference.

FILES
-----
10_global_shap_importance.csv
10_shap_direction_summary.csv
10_shap_importance_by_period.csv
10_local_shap_country_year.csv
10_qwen_global_context.json
10_qwen_context_country_year.jsonl

NEXT
----
11_scott_qwen.py
then Streamlit mini-app.