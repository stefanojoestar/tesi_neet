"""
14_econometrics_diagnostics.py
Thesis: "Io non ho scelto niente"
Panel econometrics diagnostics + core FE specifications.

Python replacement for 14_econometrics_diagnostics.do.

Dependencies:
    pip install pandas numpy openpyxl scipy statsmodels linearmodels matplotlib
"""

from pathlib import Path
import warnings
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt
import statsmodels.api as sm
from linearmodels.panel import PanelOLS

warnings.filterwarnings("ignore")

MASTER = Path(__file__).resolve().parents[2] / "data" / "Master_Panel_TEST_VALIDATO.xlsx"
OUT = Path(__file__).resolve().parents[2] / "outputs" / "econometrics"
OUT.mkdir(exist_ok=True)

Y = "NEETRATE"
X = [
    "CRIME", "SUICIDE", "TEMP", "DROPOUT", "TERED", "FAMEXP",
    "GDP", "PENSEXP", "AROPE", "HOUSE", "GINI", "INTERNET"
]
ALL = [Y] + X


def banner(txt):
    print("\n" + "=" * 78)
    print(txt)
    print("=" * 78)


def load_panel():
    df = pd.read_excel(MASTER)
    required = ["GEO", "YEAR"] + ALL
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise KeyError(f"Missing columns: {missing}")

    df["YEAR"] = pd.to_numeric(df["YEAR"], errors="coerce")
    for c in ALL:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    df = df.dropna(subset=["GEO", "YEAR"]).copy()
    df["YEAR"] = df["YEAR"].astype(int)

    dup = df.duplicated(["GEO", "YEAR"], keep=False)
    if dup.any():
        raise ValueError(
            "Duplicate GEO-YEAR rows detected:\n"
            + df.loc[dup, ["GEO", "YEAR"]].to_string(index=False)
        )
    return df.sort_values(["GEO", "YEAR"]).reset_index(drop=True)


def sample_audit(df):
    """Freeze and document the exact complete-case econometric sample."""
    audit = []
    for c in ALL:
        audit.append({
            "variable": c,
            "missing_N": int(df[c].isna().sum()),
            "observed_N": int(df[c].notna().sum()),
            "missing_pct": float(df[c].isna().mean() * 100),
        })
    audit = pd.DataFrame(audit)
    audit.to_csv(OUT / "14_missingness_by_variable.csv", index=False)

    df = df.copy()
    df["nmiss_econ"] = df[ALL].isna().sum(axis=1)
    df["econ_sample"] = df["nmiss_econ"].eq(0)

    # Sequential attrition: useful to explain any old N=274 vs N=326 discrepancy.
    rows = []
    mask = pd.Series(True, index=df.index)
    rows.append({"step": "Master panel", "N": int(mask.sum())})
    for c in ALL:
        before = int(mask.sum())
        mask &= df[c].notna()
        rows.append({
            "step": f"+ require {c}",
            "N": int(mask.sum()),
            "dropped_at_step": before - int(mask.sum())
        })
    pd.DataFrame(rows).to_csv(OUT / "14_sample_attrition.csv", index=False)

    coverage = (
        df.groupby("GEO")["econ_sample"]
          .agg(econ_T="sum", total_rows="size")
          .reset_index()
    )
    coverage["coverage_pct"] = 100 * coverage["econ_T"] / coverage["total_rows"]
    coverage.to_csv(OUT / "14_country_coverage.csv", index=False)

    ids = df.loc[df["econ_sample"], ["GEO", "YEAR"]].copy()
    ids.to_csv(OUT / "14_econ_sample_ids.csv", index=False)

    econ = df.loc[df["econ_sample"]].copy()
    econ.to_csv(OUT / "Master_Panel_ECON_FINAL.csv", index=False)
    return df, econ, audit, coverage


def panel_index(df):
    return df.set_index(["GEO", "YEAR"]).sort_index()


def fit_fe(econ, time_effects):
    p = panel_index(econ)
    mod = PanelOLS(
        p[Y],
        p[X],
        entity_effects=True,
        time_effects=time_effects,
        drop_absorbed=True,
        check_rank=False,
    )
    return mod.fit(cov_type="clustered", cluster_entity=True)


def tidy_result(res, model):
    ci = res.conf_int()
    out = pd.DataFrame({
        "model": model,
        "variable": res.params.index,
        "coef": res.params.values,
        "se": res.std_errors.values,
        "t": res.tstats.values,
        "p": res.pvalues.values,
        "ci_low": ci.iloc[:, 0].values,
        "ci_high": ci.iloc[:, 1].values,
    })
    return out


def wooldridge_test(econ):
    """
    Wooldridge/Drukker AR(1) panel diagnostic.

    1) First-difference y and X within country.
    2) Regress Δy on ΔX without intercept.
    3) Regress residual e_it on lagged residual e_i,t-1 without intercept.
    4) Test H0 coefficient = -0.5 with country-clustered covariance.

    Under no serial correlation in level errors, differenced residuals have
    first-order correlation -0.5.
    """
    d = econ.sort_values(["GEO", "YEAR"]).copy()
    for c in ALL:
        d["D_" + c] = d.groupby("GEO")[c].diff()

    # Require consecutive years, not merely adjacent available rows.
    d["year_lag"] = d.groupby("GEO")["YEAR"].shift(1)
    consecutive = (d["YEAR"] - d["year_lag"]).eq(1)

    dx = ["D_" + c for c in X]
    fd = d.loc[consecutive].dropna(subset=["D_" + Y] + dx).copy()
    if fd.empty:
        return None

    aux1 = sm.OLS(fd["D_" + Y], fd[dx]).fit()
    fd["e"] = aux1.resid
    fd["e_lag"] = fd.groupby("GEO")["e"].shift(1)
    fd["year_lag2"] = fd.groupby("GEO")["YEAR"].shift(1)
    a = fd.loc[(fd["YEAR"] - fd["year_lag2"]).eq(1)].dropna(subset=["e", "e_lag"]).copy()
    if a.empty:
        return None

    aux2 = sm.OLS(a["e"], a[["e_lag"]]).fit(
        cov_type="cluster", cov_kwds={"groups": a["GEO"]}
    )
    b = float(aux2.params["e_lag"])
    se = float(aux2.bse["e_lag"])
    t = (b + 0.5) / se
    G = a["GEO"].nunique()
    p = 2 * stats.t.sf(abs(t), df=max(G - 1, 1))
    return {
        "N": len(a), "countries": G, "coef_e_lag": b,
        "se": se, "t_H0_minus_0_5": t, "p_value": p
    }


def pesaran_cd_unbalanced(residuals):
    """
    Pairwise-complete Pesaran CD diagnostic for an unbalanced panel.
    This is reported as supportive diagnostics because pair-specific T varies.
    """
    r = residuals.rename("resid").reset_index()
    wide = r.pivot(index="YEAR", columns="GEO", values="resid")
    vals, pairs = [], []
    cols = list(wide.columns)
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            z = wide[[cols[i], cols[j]]].dropna()
            if len(z) >= 3:
                rho = z.iloc[:, 0].corr(z.iloc[:, 1])
                if pd.notna(rho):
                    vals.append(np.sqrt(len(z)) * rho)
                    pairs.append(len(z))
    if not vals:
        return None
    cd = np.sqrt(2 / (len(cols) * (len(cols) - 1))) * np.sum(vals)
    p = 2 * stats.norm.sf(abs(cd))
    return {
        "countries": len(cols), "usable_pairs": len(vals),
        "mean_pair_T": float(np.mean(pairs)),
        "CD": float(cd), "p_value": float(p)
    }


def main():
    banner("ECONOMETRIC DIAGNOSTICS — PYTHON")
    df = load_panel()
    print(f"Master panel: {MASTER}")
    print(f"Rows: {len(df)}")
    print(f"Countries: {df['GEO'].nunique()}")
    print(f"Period: {df['YEAR'].min()}-{df['YEAR'].max()}")

    df, econ, miss, coverage = sample_audit(df)

    banner("COMPLETE-CASE ECONOMETRIC SAMPLE")
    print(f"N = {len(econ)}")
    print(f"Countries = {econ['GEO'].nunique()}")
    print(f"Period = {econ['YEAR'].min()}-{econ['YEAR'].max()}")
    print("\nCountry coverage:")
    print(coverage.to_string(index=False))

    banner("MISSINGNESS")
    print(miss.to_string(index=False))

    # Persistence
    s = econ.sort_values(["GEO", "YEAR"]).copy()
    s["L1_NEETRATE"] = s.groupby("GEO")[Y].shift(1)
    s["L1_YEAR"] = s.groupby("GEO")["YEAR"].shift(1)
    ok = (s["YEAR"] - s["L1_YEAR"]).eq(1)
    corr = s.loc[ok, [Y, "L1_NEETRATE"]].corr().iloc[0, 1]
    d_neet = s.loc[ok, Y] - s.loc[ok, "L1_NEETRATE"]
    banner("PERSISTENCE")
    print(f"Corr(NEETRATE_t, NEETRATE_t-1) = {corr:.4f}")
    print(f"Mean ΔNEETRATE = {d_neet.mean():.4f}")
    print(f"SD ΔNEETRATE = {d_neet.std():.4f}")

    # FE
    banner("FIXED EFFECTS")
    fe_country = fit_fe(econ, False)
    fe_tw = fit_fe(econ, True)
    print("\nCOUNTRY FE")
    print(fe_country.summary)
    print("\nTWO-WAY FE + COUNTRY-CLUSTERED SE")
    print(fe_tw.summary)

    pd.concat([
        tidy_result(fe_country, "FE_country"),
        tidy_result(fe_tw, "FE_two_way_cluster")
    ]).to_csv(OUT / "14_fe_coefficients.csv", index=False)

    # Joint time effects: compare residual SS via classical nested F as descriptive test.
    # Main inference remains the clustered two-way FE specification.
    ssr_r = float(np.sum(np.asarray(fe_country.resids) ** 2))
    ssr_u = float(np.sum(np.asarray(fe_tw.resids) ** 2))
    q = max(int(fe_tw.df_model - fe_country.df_model), 1)
    df_u = int(fe_tw.df_resid)
    F = ((ssr_r - ssr_u) / q) / (ssr_u / df_u)
    pF = stats.f.sf(F, q, df_u)
    banner("YEAR EFFECTS — NESTED F DIAGNOSTIC")
    print(f"F({q},{df_u}) = {F:.4f} | p = {pF:.6g}")

    # Wooldridge
    banner("WOOLDRIDGE SERIAL-CORRELATION DIAGNOSTIC")
    w = wooldridge_test(econ)
    print(w if w else "Not estimable")
    if w:
        pd.DataFrame([w]).to_csv(OUT / "14_wooldridge_test.csv", index=False)

    # Cross-sectional dependence
    banner("PESARAN CD — PAIRWISE-COMPLETE, UNBALANCED PANEL")
    cd = pesaran_cd_unbalanced(fe_tw.resids)
    print(cd if cd else "Not estimable")
    print("Interpret as supportive diagnostics because pair-specific overlap varies.")
    if cd:
        pd.DataFrame([cd]).to_csv(OUT / "14_pesaran_cd.csv", index=False)

    # Residual histogram
    resid = np.asarray(fe_tw.resids).ravel()
    plt.figure(figsize=(8, 5))
    plt.hist(resid, bins=20, density=True, alpha=0.75)
    if np.std(resid) > 0:
        xx = np.linspace(resid.min(), resid.max(), 300)
        plt.plot(xx, stats.norm.pdf(xx, resid.mean(), resid.std(ddof=1)))
    plt.title("Two-way FE residuals")
    plt.xlabel("Residual")
    plt.ylabel("Density")
    plt.tight_layout()
    plt.savefig(OUT / "14_fe_residuals_hist.png", dpi=180)
    plt.close()

    banner("DIAGNOSTICS COMPLETED")
    print(f"Output directory: {OUT.resolve()}")



if __name__ == "__main__":
    main()
