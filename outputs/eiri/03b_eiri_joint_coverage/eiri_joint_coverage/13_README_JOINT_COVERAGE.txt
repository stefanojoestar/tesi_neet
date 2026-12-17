EIRI CORE – JOINT COVERAGE DIAGNOSTICS
================================================================
Dataset: Master_Panel_TEST_VALIDATO.xlsx
Core indicators: 11
UNEMP, INAC, OVQ, DROPOUT, TERED, AROPE, HOUSE, GINI, GDP, FAMEXP, INTERNET

The script does not impute missing observations.
The goal is to select the longest period with sufficiently
homogeneous coverage before fixing the EIRI missing-data rule.

Candidate periods evaluated:
- 2004-2023
- 2007-2023
- 2008-2023
- 2011-2023

Interpretation guide:
- 11/11 = strict complete-case EIRI
- >=10/11 = one missing Core indicator at most
- >=9/11 = two missing Core indicators at most

Do NOT choose the final rule automatically.
Review temporal concentration of missingness and pillar coverage
before fixing the EIRI specification.