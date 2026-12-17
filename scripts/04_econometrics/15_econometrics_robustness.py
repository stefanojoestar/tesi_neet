"""
15_econometrics_robustness.py
Thesis: "Io non ho scelto niente"
Final robustness block for panel econometrics.

IMPORTANT:
This script does NOT reconstruct the main sample independently.
It reads the frozen GEO-YEAR IDs created by 14_econometrics_diagnostics.py.
"""

from pathlib import Path
import warnings
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
from linearmodels.panel import PanelOLS

warnings.filterwarnings("ignore")

MASTER = Path(__file__).resolve().parents[2] / "data" / "Master_Panel_TEST_VALIDATO.xlsx"
OUT = Path(__file__).resolve().parents[2] / "outputs" / "econometrics"
IDS = OUT / "14_econ_sample_ids.csv"
OUT.mkdir(exist_ok=True)

Y = "NEETRATE"
X = [
    "CRIME", "SUICIDE", "TEMP", "DROPOUT", "TERED", "FAMEXP",
    "GDP", "PENSEXP", "AROPE", "HOUSE", "GINI", "INTERNET"
]
XCORE = [
    "TEMP", "DROPOUT", "TERED", "FAMEXP", "GDP", "PENSEXP",
    "AROPE", "HOUSE", "GINI", "INTERNET"
]


def banner(txt):
    print("\n" + "=" * 78)
    print(txt)
    print("=" * 78)


def load():
    if not IDS.exists():
        raise FileNotFoundError(
            f"{IDS} not found. Run 14_econometrics_diagnostics.py first."
        )
    df = pd.read_excel(MASTER)
    df["YEAR"] = pd.to_numeric(df["YEAR"], errors="coerce")
    for c in [Y] + X:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=["GEO", "YEAR"]).copy()
    df["YEAR"] = df["YEAR"].astype(int)

    ids = pd.read_csv(IDS)
    ids["YEAR"] = ids["YEAR"].astype(int)
    econ = df.merge(ids, on=["GEO", "YEAR"], how="inner", validate="one_to_one")
    expected = df.dropna(subset=[Y] + X)[["GEO", "YEAR"]]
    if len(econ) != len(ids) or set(map(tuple, ids[["GEO", "YEAR"]].to_numpy())) != set(map(tuple, expected.to_numpy())):
        raise RuntimeError("Frozen sample IDs do not match the current master. Rerun script 14.")
    if econ[[Y] + X].isna().any().any():
        raise RuntimeError("Frozen econometric sample unexpectedly contains missing values.")
    return df.sort_values(["GEO", "YEAR"]), econ.sort_values(["GEO", "YEAR"])


def pindex(df):
    return df.set_index(["GEO", "YEAR"]).sort_index()


def panel_fe(df, features, time_effects=True, cov="clustered", bandwidth=None,
             extra=None):
    p = pindex(df)
    exog = list(features)
    if extra:
        exog = list(extra) + exog
    mod = PanelOLS(
        p[Y], p[exog],
        entity_effects=True,
        time_effects=time_effects,
        drop_absorbed=True,
        check_rank=False,
    )
    if cov == "clustered":
        return mod.fit(cov_type="clustered", cluster_entity=True)
    if cov == "kernel":
        return mod.fit(cov_type="kernel", kernel="bartlett", bandwidth=bandwidth)
    return mod.fit(cov_type="unadjusted")


def tidy(res, model):
    ci = res.conf_int()
    return pd.DataFrame({
        "model": model,
        "variable": res.params.index,
        "coef": res.params.values,
        "se": res.std_errors.values,
        "t": res.tstats.values,
        "p": res.pvalues.values,
        "ci_low": ci.iloc[:, 0].values,
        "ci_high": ci.iloc[:, 1].values,
        "N": res.nobs,
        "within_R2": getattr(res, "rsquared_within", np.nan),
    })


def first_difference(econ):
    d = econ.sort_values(["GEO", "YEAR"]).copy()
    for c in [Y] + X:
        d["D_" + c] = d.groupby("GEO")[c].diff()
    d["lag_year"] = d.groupby("GEO")["YEAR"].shift(1)
    d = d.loc[(d["YEAR"] - d["lag_year"]).eq(1)].copy()
    cols = ["D_" + Y] + ["D_" + c for c in X]
    d = d.dropna(subset=cols).copy()

    # Year dummies; drop first to avoid collinearity.
    yd = pd.get_dummies(d["YEAR"].astype(int), prefix="year", drop_first=True, dtype=float)
    XX = pd.concat([d[["D_" + c for c in X]].reset_index(drop=True),
                    yd.reset_index(drop=True)], axis=1)
    yy = d["D_" + Y].reset_index(drop=True)
    groups = d["GEO"].reset_index(drop=True)
    XX = sm.add_constant(XX, has_constant="add")
    res = sm.OLS(yy, XX).fit(cov_type="cluster", cov_kwds={"groups": groups})
    return res, d


def dynamic_fe(econ):
    d = econ.sort_values(["GEO", "YEAR"]).copy()
    d["L1_NEETRATE"] = d.groupby("GEO")[Y].shift(1)
    d["lag_year"] = d.groupby("GEO")["YEAR"].shift(1)
    d = d.loc[(d["YEAR"] - d["lag_year"]).eq(1)].dropna(
        subset=["L1_NEETRATE"] + [Y] + X
    )
    return panel_fe(d, X, True, "clustered", extra=["L1_NEETRATE"]), d


def main():
    banner("ECONOMETRIC ROBUSTNESS — PYTHON")
    full, econ = load()
    print(f"Frozen main sample N = {len(econ)}")
    print(f"Countries = {econ['GEO'].nunique()}")
    print(f"Period = {econ['YEAR'].min()}-{econ['YEAR'].max()}")

    results = []

    # M1
    banner("M1 — COUNTRY FE + COUNTRY-CLUSTERED SE")
    m1 = panel_fe(econ, X, False, "clustered")
    print(m1.summary)
    results.append(tidy(m1, "M1_FE_country"))

    # M2 main
    banner("M2 — TWO-WAY FE + COUNTRY-CLUSTERED SE [MAIN]")
    m2 = panel_fe(econ, X, True, "clustered")
    print(m2.summary)
    results.append(tidy(m2, "M2_FE_tw_cluster"))

    # M3 DK, lag/bandwidth 2 to match prior Stata exercise
    banner("M3 — TWO-WAY FE + DRISCOLL-KRAAY (BANDWIDTH=2)")
    m3 = panel_fe(econ, X, True, "kernel", bandwidth=2)
    print(m3.summary)
    results.append(tidy(m3, "M3_FE_tw_DK_bw2"))

    # M4 FD
    banner("M4 — FIRST DIFFERENCES + YEAR FE + COUNTRY-CLUSTERED SE")
    m4, fd = first_difference(econ)
    print(f"First-difference N = {len(fd)}")
    print(f"Countries = {fd['GEO'].nunique()}")
    print(m4.summary())
    fd_rows = []
    for v in X:
        name = "D_" + v
        if name in m4.params.index:
            fd_rows.append({
                "model": "M4_FD_cluster", "variable": v,
                "coef": m4.params[name], "se": m4.bse[name],
                "t": m4.tvalues[name], "p": m4.pvalues[name],
                "ci_low": m4.conf_int().loc[name, 0],
                "ci_high": m4.conf_int().loc[name, 1],
                "N": int(m4.nobs), "within_R2": np.nan
            })
    results.append(pd.DataFrame(fd_rows))

    # M5 dynamic diagnostic
    banner("M5 — DYNAMIC TWO-WAY FE [DIAGNOSTIC ONLY]")
    m5, dyn = dynamic_fe(econ)
    print(f"Dynamic sample N = {len(dyn)}")
    print(m5.summary)
    results.append(tidy(m5, "M5_dynamic_FE"))

    # M6 drop Türkiye — robust Unicode matching
    banner("M6 — TWO-WAY FE WITHOUT TÜRKİYE")
    names = econ["GEO"].astype(str).str.strip().str.casefold()
    is_turkiye = names.isin(["türkiye".casefold(), "turkiye", "turkey"])
    print(f"Türkiye rows detected and removed = {int(is_turkiye.sum())}")
    no_tr = econ.loc[~is_turkiye].copy()
    if is_turkiye.sum() == 0:
        print("WARNING: no Türkiye/Turkiye/Turkey rows matched.")
    m6 = panel_fe(no_tr, X, True, "clustered")
    print(m6.summary)
    results.append(tidy(m6, "M6_no_turkiye"))

    # M7 high coverage from MASTER, intentionally broader sample
    banner("M7 — HIGH-COVERAGE CORE WITHOUT CRIME/SUICIDE")
    core = full.dropna(subset=[Y] + XCORE).copy()
    print(f"Core N = {len(core)}")
    print(f"Countries = {core['GEO'].nunique()}")
    print(f"Period = {core['YEAR'].min()}-{core['YEAR'].max()}")
    m7 = panel_fe(core, XCORE, True, "clustered")
    print(m7.summary)
    results.append(tidy(m7, "M7_core"))

    # Save coefficient stability
    stab = pd.concat(results, ignore_index=True)
    stab.to_csv(OUT / "15_coefficient_stability.csv", index=False)

    # Compact comparison for key regressors
    key = ["TEMP", "DROPOUT", "AROPE", "GINI", "FAMEXP", "L1_NEETRATE"]
    compact = stab.loc[stab["variable"].isin(key)].copy()
    compact.to_csv(OUT / "15_key_coefficient_stability.csv", index=False)

    # Model summary
    summary = pd.DataFrame([
        {"model": "M1_FE_country", "N": m1.nobs,
         "countries": econ["GEO"].nunique(), "R2_within": m1.rsquared_within},
        {"model": "M2_FE_tw_cluster", "N": m2.nobs,
         "countries": econ["GEO"].nunique(), "R2_within": m2.rsquared_within},
        {"model": "M3_FE_tw_DK_bw2", "N": m3.nobs,
         "countries": econ["GEO"].nunique(), "R2_within": m3.rsquared_within},
        {"model": "M4_FD_cluster", "N": int(m4.nobs),
         "countries": fd["GEO"].nunique(), "R2_within": np.nan},
        {"model": "M5_dynamic_FE", "N": m5.nobs,
         "countries": dyn["GEO"].nunique(), "R2_within": m5.rsquared_within},
        {"model": "M6_no_turkiye", "N": m6.nobs,
         "countries": no_tr["GEO"].nunique(), "R2_within": m6.rsquared_within},
        {"model": "M7_core", "N": m7.nobs,
         "countries": core["GEO"].nunique(), "R2_within": m7.rsquared_within},
    ])
    summary.to_csv(OUT / "15_model_summary.csv", index=False)

    banner("ROBUSTNESS COMPLETED")
    print(summary.to_string(index=False))
    print(f"\nOutput directory: {OUT.resolve()}")



if __name__ == "__main__":
    main()
