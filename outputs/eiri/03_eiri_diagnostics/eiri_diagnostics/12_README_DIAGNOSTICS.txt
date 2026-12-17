EIRI DIAGNOSTICS – PRELIMINARY REPORT
============================================================
Dataset: Master_Panel_TEST_VALIDATO.xlsx
N observations: 580
Countries: 29
Period: 2004-2023

IMPORTANT:
No variable is automatically included/excluded solely on the basis
of coverage or correlation. These are diagnostics supporting a
theory-driven final design decision.

Circularity exclusions:
- NEETRATE: Outcome principale per la validazione esterna/convergente dell'EIRI.
- FORNEET: Decomposizione/variante del fenomeno NEET: rischio di circolarità.
- NATNEET: Decomposizione/variante del fenomeno NEET: rischio di circolarità.
- FORGAP: Gap costruito da misure NEET: rischio di circolarità.
- MNEET: Decomposizione NEET per sesso: rischio di circolarità.
- FNEET: Decomposizione NEET per sesso: rischio di circolarità.
- GGAP: Gap costruito da misure NEET: rischio di circolarità.

High-correlation diagnostic threshold: |r| >= 0.80
Indicative high-coverage threshold: >= 85%
Indicative medium-coverage threshold: >= 60%

NEXT STEP:
Review 08_eiri_design_matrix.csv and freeze:
- final indicator set;
- pillar membership;
- risk direction;
- Core vs Extended vs Robustness status.

Only after this freeze should 04_eiri_build.py be written.