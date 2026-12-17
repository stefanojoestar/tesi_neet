"""
build_dataset_with_vif.py  –  Costruzione automatica del Master Panel per la tesi D'Ottavi
==================================================================================
Scarica i dati da Eurostat, OECD e World Bank tramite le rispettive API,
li integra in un unico panel paese-anno e salva il risultato in Excel.

Requisiti:
    pip install eurostat wbgapi pandas openpyxl requests statsmodels matplotlib

Uso:
    python 01_ETL/build_dataset_with_vif.py  # genera data/regenerated/Master_Panel_TEST_VALIDATO.xlsx
    python 01_ETL/build_dataset_with_vif.py --start 2004 --end 2023
    python 01_ETL/build_dataset_with_vif.py --output mio_file.xlsx

Autore: Stefano D'Ottavi – Tesi Master Data Science
Revisione per la pubblicazione: dicembre 2026
Il dataset storico della tesi va conservato separatamente dai dati rigenerati.
"""

import argparse
import warnings
import pandas as pd
import numpy as np
import eurostat
import wbgapi as wb
import requests
import io
import time
from pathlib import Path

import matplotlib.pyplot as plt
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor



# ─────────────────────────────────────────────────────
# CONFIGURAZIONE
# ─────────────────────────────────────────────────────

# 29 paesi europei del panel (codici ISO-2 Eurostat)
REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT = REPO_ROOT / "data" / "regenerated" / "Master_Panel_TEST_VALIDATO.xlsx"

COUNTRIES_EU = [
    "AT", "BE", "HR", "CZ", "DK", "EE", "FI", "FR", "DE", "EL",
    "HU", "IS", "IE", "IT", "LV", "LT", "LU", "NL", "NO", "PL",
    "PT", "RO", "SK", "SI", "ES", "SE", "CH", "TR", "UK"
]

# Mapping ISO-2 → nome paese (coerente col Master Panel originale)
ISO2_TO_NAME = {
    "AT": "Austria", "BE": "Belgium", "HR": "Croatia", "CZ": "Czechia",
    "DK": "Denmark", "EE": "Estonia", "FI": "Finland", "FR": "France",
    "DE": "Germany", "EL": "Greece", "HU": "Hungary", "IS": "Iceland",
    "IE": "Ireland", "IT": "Italy", "LV": "Latvia", "LT": "Lithuania",
    "LU": "Luxembourg", "NL": "Netherlands", "NO": "Norway", "PL": "Poland",
    "PT": "Portugal", "RO": "Romania", "SK": "Slovakia", "SI": "Slovenia",
    "ES": "Spain", "SE": "Sweden", "CH": "Switzerland", "TR": "Türkiye",
    "UK": "United Kingdom"
}

# ISO-3 per World Bank
ISO2_TO_ISO3 = {
    "AT": "AUT", "BE": "BEL", "HR": "HRV", "CZ": "CZE", "DK": "DNK",
    "EE": "EST", "FI": "FIN", "FR": "FRA", "DE": "DEU", "EL": "GRC",
    "HU": "HUN", "IS": "ISL", "IE": "IRL", "IT": "ITA", "LV": "LVA",
    "LT": "LTU", "LU": "LUX", "NL": "NLD", "NO": "NOR", "PL": "POL",
    "PT": "PRT", "RO": "ROU", "SK": "SVK", "SI": "SVN", "ES": "ESP",
    "SE": "SWE", "CH": "CHE", "TR": "TUR", "UK": "GBR"
}

# ISO-3 per OECD
ISO2_TO_OECD = {
    "AT": "AUT", "BE": "BEL", "HR": "HRV", "CZ": "CZE", "DK": "DNK",
    "EE": "EST", "FI": "FIN", "FR": "FRA", "DE": "DEU", "EL": "GRC",
    "HU": "HUN", "IS": "ISL", "IE": "IRL", "IT": "ITA", "LV": "LVA",
    "LT": "LTU", "LU": "LUX", "NL": "NLD", "NO": "NOR", "PL": "POL",
    "PT": "PRT", "RO": "ROU", "SK": "SVK", "SI": "SVN", "ES": "ESP",
    "SE": "SWE", "CH": "CHE", "TR": "TUR", "UK": "GBR"
}

COUNTRIES_ISO3 = list(ISO2_TO_ISO3.values())
COUNTRIES_OECD = list(ISO2_TO_OECD.values())

def analyze_arope_bridge(panel):
    """
    Analizza il raccordo tra:
    - AROPE_OLD: ilc_peps01  (Europe 2020)
    - AROPE_NEW: ilc_peps01n (EU 2030)

    Periodo di overlap utilizzato: 2015-2020.
    """

    overlap = panel[
        panel["YEAR"].between(2015, 2020)
        & panel["AROPE_OLD"].notna()
        & panel["AROPE_NEW"].notna()
    ].copy()

    # Differenza tra nuova e vecchia definizione
    overlap["AROPE_DIFF"] = (
        overlap["AROPE_NEW"] - overlap["AROPE_OLD"]
    )

    print("\n" + "=" * 70)
    print("AROPE BRIDGE ANALYSIS – 2015-2020")
    print("=" * 70)

    print(f"Osservazioni overlap: {len(overlap)}")

    # Correlazione complessiva
    corr = overlap["AROPE_OLD"].corr(overlap["AROPE_NEW"])
    print(f"Correlazione OLD/NEW: {corr:.4f}" if pd.notna(corr) else "Correlazione OLD/NEW: non calcolabile")

    # Statistiche complessive del differenziale
    print("\nDifferenza NEW - OLD:")
    print(overlap["AROPE_DIFF"].describe())

    # Analisi per paese
    country_stats = (
        overlap.groupby("GEO")
        .agg(
            N=("AROPE_DIFF", "count"),
            OLD_MEAN=("AROPE_OLD", "mean"),
            NEW_MEAN=("AROPE_NEW", "mean"),
            DELTA=("AROPE_DIFF", "mean"),
            DELTA_SD=("AROPE_DIFF", "std"),
            DELTA_MIN=("AROPE_DIFF", "min"),
            DELTA_MAX=("AROPE_DIFF", "max")
        )
        .reset_index()
    )

    # Coefficiente di variazione non è ideale quando media ~0:
    # usiamo quindi SD e range come indicatori di stabilità.
    country_stats["DELTA_RANGE"] = (
        country_stats["DELTA_MAX"] -
        country_stats["DELTA_MIN"]
    )

    print("\nStabilità del raccordo per paese:")
    print(country_stats.to_string(index=False))

    return overlap, country_stats


# ─────────────────────────────────────────────────────
# CONFIGURAZIONE ANALISI VIF
# ─────────────────────────────────────────────────────

VIF_VARS = [
    "CRIME",
    "SUICIDE",
    "TEMP",
    "DROPOUT",
    "TERED",
    "FAMEXP",
    "GDP",
    "PENSEXP",
    "AROPE",
    "HOUSE",
    "GINI",
    "INTERNET"
]


# ─────────────────────────────────────────────────────
# FUNZIONI DI UTILITÀ
# ─────────────────────────────────────────────────────

def log(msg):
    print(f"  → {msg}")


def eurostat_to_panel(dataset_code, filters, value_name, start_year, end_year):
    """
    Scarica un dataset Eurostat e lo converte in formato panel (GEO, YEAR, valore).

    Parameters
    ----------
    dataset_code : str
        Codice del dataset Eurostat (es. 'edat_lfse_20')
    filters : dict
        Filtri da applicare (es. {'age': 'Y15-29', 'sex': 'T'})
    value_name : str
        Nome da assegnare alla colonna dei valori
    """
    log(f"Eurostat: {dataset_code} → {value_name}")

    try:
        df = eurostat.get_data_df(dataset_code, flags=False)
    except Exception as e:
        # Alcuni codici dataset sono cambiati nel tempo; proviamo varianti
        print(f"    ⚠ Dataset {dataset_code} non trovato, provo con suffisso __custom: {e}")
        try:
            df = eurostat.get_data_df(dataset_code + "__custom", flags=False)
        except Exception as exc:
            raise RuntimeError(f"Eurostat {dataset_code}/{value_name}: download fallito") from exc

    # I filtri sono obbligatori: nessuna selezione implicita.
    for col, val in filters.items():
        matching = [c for c in df.columns if str(c).lower() == col.lower()]
        if len(matching) != 1:
            raise ValueError(f"Eurostat {dataset_code}/{value_name}: dimensione {col!r} assente o ambigua; colonne: {list(df.columns)}")
        dimension = matching[0]
        allowed = val if isinstance(val, list) else [val]
        df = df[df[dimension].isin(allowed)]
        if df.empty:
            raise ValueError(f"Eurostat {dataset_code}/{value_name}: nessuna riga per {col}={val}; controllare codici e metadati")

    # Individua la colonna geografica (può chiamarsi "geo", "geo\TIME_PERIOD", ecc.)
    geo_col = None
    for c in df.columns:
        if c.lower().startswith("geo"):
            geo_col = c
            break
    if geo_col is None:
        raise ValueError(f"Eurostat {dataset_code}/{value_name}: colonna geografica assente: {list(df.columns)}")

    df = df[df[geo_col].isin(COUNTRIES_EU)]

    # Le colonne anno sono quelle il cui nome (ripulito) è un numero intero
    year_cols = [c for c in df.columns if str(c).replace("\\", "").strip().isdigit()]
    id_cols = [c for c in df.columns if c not in year_cols]

    df_melted = df.melt(id_vars=id_cols, value_vars=year_cols,
                        var_name="YEAR", value_name=value_name)
    df_melted["YEAR"] = df_melted["YEAR"].astype(str).str.replace("\\", "").str.strip().astype(int)
    df_melted = df_melted[(df_melted["YEAR"] >= start_year) & (df_melted["YEAR"] <= end_year)]

    # Rinomina la colonna geo
    df_melted = df_melted.rename(columns={geo_col: "geo"})

    result = df_melted[["geo", "YEAR", value_name]].copy()
    result[value_name] = pd.to_numeric(result[value_name], errors="coerce")
    result = result.dropna(subset=[value_name])
    if result.duplicated(["geo", "YEAR"]).any():
        # Diagnostica delle dimensioni non filtrate, prima di scegliere una serie.
        dup_keys = result.loc[result.duplicated(["geo", "YEAR"], keep=False), ["geo", "YEAR"]].drop_duplicates()
        detail = df_melted.merge(dup_keys, on=["geo", "YEAR"], how="inner")
        detail[value_name] = pd.to_numeric(detail[value_name], errors="coerce")
        detail = detail.dropna(subset=[value_name])
        excluded = {"geo", "YEAR", value_name}
        dimensions = [c for c in id_cols if c != geo_col and c in detail.columns]
        print("\n" + "=" * 72)
        print(f"DIAGNOSTICA SERIE EUROSTAT MULTIPLE: {value_name} ({dataset_code})")
        print(f"Paesi-anni con più osservazioni: {len(dup_keys)}")
        print(f"Filtri già applicati: {filters}")
        print("Dimensioni residue e valori distinti:")
        for dim in dimensions:
            vals = detail[dim].dropna().astype(str).unique().tolist()
            print(f"  {dim}: {len(vals)} valori -> {vals[:20]}")
        sample_cols = ["geo", "YEAR"] + dimensions + [value_name]
        print("Esempi di righe concorrenti:")
        print(detail[sample_cols].sort_values(["geo", "YEAR"]).head(20).to_string(index=False))
        print("=" * 72 + "\n")
        raise ValueError(f"Eurostat {dataset_code}/{value_name}: {len(dup_keys)} paesi-anni con serie multiple; vedere la diagnostica sopra")
    return result


def oecd_rest_api(dataset_ref, filters, value_name, start_year, end_year):
    """
    Scarica dati OECD tramite REST API SDMX-CSV e filtra in Python.

    Parameters
    ----------
    dataset_ref : str
        Riferimento completo del dataset OECD (es. 'OECD.ELS.HD,DSD_HEALTH_STAT@DF_PHS,1.1')
    filters : dict
        Filtri da applicare sulle colonne SDMX (es. {'AGE': 'Y15T24', 'SEX': '_T'})
    value_name : str
        Nome da assegnare alla colonna dei valori
    """
    log(f"OECD REST: {dataset_ref} → {value_name}")

    url = f"https://sdmx.oecd.org/public/rest/data/{dataset_ref}"
    params = {
        "startPeriod": str(start_year),
        "endPeriod": str(end_year),
        "dimensionAtObservation": "AllDimensions"
    }
    headers = {"Accept": "application/vnd.sdmx.data+csv;version=2"}

    try:
        resp = requests.get(url, params=params, headers=headers, timeout=120)
        resp.raise_for_status()
        df = pd.read_csv(io.StringIO(resp.text))

        # Verifica rigorosa delle dimensioni SDMX.
        for col, val in filters.items():
            if col not in df.columns:
                raise ValueError(f"OECD {dataset_ref}/{value_name}: dimensione {col} assente; colonne: {list(df.columns)}")
            allowed = val if isinstance(val, list) else [val]
            df = df[df[col].isin(allowed)]
            if df.empty:
                raise ValueError(f"OECD {dataset_ref}/{value_name}: filtro {col}={val} senza risultati")
        for required in ("REF_AREA", "TIME_PERIOD", "OBS_VALUE"):
            if required not in df.columns:
                raise ValueError(f"OECD {dataset_ref}: colonna obbligatoria {required} assente")

        # Mappa codici OECD → ISO-2
        oecd_to_iso2 = {v: k for k, v in ISO2_TO_OECD.items()}
        df["geo"] = df["REF_AREA"].map(oecd_to_iso2)
        df["YEAR"] = pd.to_numeric(df["TIME_PERIOD"].astype(str).str[:4], errors="coerce")
        df[value_name] = pd.to_numeric(df["OBS_VALUE"], errors="coerce")

        result = df[["geo", "YEAR", value_name, "TIME_PERIOD"]].dropna(subset=[value_name, "geo", "YEAR"])
        if result.duplicated(["geo", "TIME_PERIOD"]).any():
            # Diagnostica le dimensioni SDMX senza selezionare serie arbitrarie.
            duplicated_keys = result.loc[
                result.duplicated(["geo", "TIME_PERIOD"], keep=False),
                ["geo", "TIME_PERIOD"]
            ].drop_duplicates()
            detail = df.merge(duplicated_keys, on=["geo", "TIME_PERIOD"], how="inner")
            excluded = {
                "REF_AREA", "TIME_PERIOD", "OBS_VALUE", "geo", "YEAR", value_name,
                "STRUCTURE", "STRUCTURE_ID", "STRUCTURE_NAME", "ACTION", "OBS_STATUS",
                "OBS_FLAG", "DECIMALS", "UNIT_MULT", "TIME_FORMAT",
            }
            dimension_cols = [c for c in detail.columns if c not in excluded]
            print("\n" + "=" * 72)
            print(f"DIAGNOSTICA SERIE OECD MULTIPLE: {value_name}")
            print(f"Paesi-periodi duplicati: {len(duplicated_keys)}")
            print(f"Colonne disponibili: {list(df.columns)}")
            print("Dimensioni/campi residui e valori distinti (max 12):")
            for c in dimension_cols:
                unique = detail[c].dropna().astype(str).unique()
                print(f"  {c}: {len(unique)} valori -> {list(unique[:12])}")
            example = detail.sort_values(["geo", "TIME_PERIOD"]).head(12)
            show_cols = ["geo", "TIME_PERIOD"] + dimension_cols + ["OBS_VALUE"]
            print("Esempi di righe concorrenti:")
            print(example[show_cols].to_string(index=False, max_cols=20))
            print("=" * 72 + "\n")
            raise ValueError(
                f"OECD {dataset_ref}/{value_name}: {len(duplicated_keys)} "
                "paesi-periodi con serie multiple; vedere la diagnostica qui sopra"
            )
        result = result.drop(columns="TIME_PERIOD")
        result["YEAR"] = result["YEAR"].astype(int)
        return result

    except Exception as e:
        raise RuntimeError(f"OECD {dataset_ref}/{value_name}: download o validazione fallita: {e}") from e


def worldbank_indicator(indicator_code, value_name, start_year, end_year):
    """
    Scarica un indicatore World Bank tramite wbgapi.
    """
    log(f"World Bank: {indicator_code} → {value_name}")

    try:
        df = wb.data.DataFrame(
            indicator_code,
            economy=COUNTRIES_ISO3,
            time=range(start_year, end_year + 1),
            labels=False
        )
        # Il DataFrame ha paesi come indice e anni come colonne (YR2004, YR2005, ...)
        df = df.reset_index()

        iso3_to_iso2 = {v: k for k, v in ISO2_TO_ISO3.items()}

        year_cols = [c for c in df.columns if c.startswith("YR")]
        df_melted = df.melt(id_vars=["economy"], value_vars=year_cols,
                            var_name="YEAR", value_name=value_name)
        df_melted["YEAR"] = df_melted["YEAR"].str.replace("YR", "").astype(int)
        df_melted["geo"] = df_melted["economy"].map(iso3_to_iso2)

        result = df_melted[["geo", "YEAR", value_name]].dropna(subset=[value_name, "geo"])
        if result.duplicated(["geo", "YEAR"]).any():
            raise ValueError(f"World Bank {indicator_code}/{value_name}: duplicati paese-anno")
        return result

    except Exception as e:
        raise RuntimeError(f"World Bank {indicator_code}/{value_name}: download o validazione fallita: {e}") from e


# ─────────────────────────────────────────────────────
# DOWNLOAD DI OGNI VARIABILE
# ─────────────────────────────────────────────────────

def download_all(start_year, end_year):
    """Scarica tutte le variabili e le restituisce come lista di DataFrame."""

    datasets = []

    # ── 1. NEETRATE: Tasso NEET 15-29 (Eurostat edat_lfse_20) ──
    print("\n[1/24] NEETRATE – Tasso di NEET (15-29)")
    df = eurostat_to_panel("edat_lfse_20",
                           {"age": "Y15-29", "sex": "T", "unit": "PC",
                            "training": "NO_FE_NO_NFE", "wstatus": "NEMP"},
                           "NEETRATE", start_year, end_year)
    datasets.append(df)

    # ── 2. UNEMP: Disoccupazione giovanile 15-24 (OECD) ──
    print("\n[2/24] UNEMP – Disoccupazione giovanile (15-24)")
    df = oecd_rest_api("OECD.SDD.TPS,DSD_LFS@DF_IALFS_UNE_M,",
                       {"AGE": "Y15T24", "SEX": "_T", "FREQ": "M", "ADJUSTMENT": "N"},
                       "UNEMP", start_year, end_year)
    if not df.empty:
        # OECD fornisce dati mensili: calcola media annuale
        # Accettiamo solo annualità con tutti e 12 i mesi osservati.
        monthly = df.groupby(["geo", "YEAR"])["UNEMP"].agg(["count", "mean"]).reset_index()
        incomplete = monthly[monthly["count"] != 12]
        if not incomplete.empty:
            log(f"UNEMP: {len(incomplete)} annualità con meno/più di 12 mesi escluse")
        df = monthly.loc[monthly["count"] == 12, ["geo", "YEAR", "mean"]].rename(columns={"mean": "UNEMP"})
    if df.empty:
        raise RuntimeError("UNEMP: OECD senza osservazioni; fallback World Bank disabilitato (stima ILO non equivalente)")
    datasets.append(df)

    # ── 3. EMP: Occupazione giovanile 15-29 (Eurostat yth_empl_020) ──
    print("\n[3/24] EMP – Tasso di occupazione giovanile (15-24)")
    df = eurostat_to_panel("yth_empl_020",
                           {"age": "Y15-24", "sex": "T", "unit": "PC",
                            "c_birth": "TOTAL"},
                           "EMP", start_year, end_year)
    datasets.append(df)

    # ── 4. DROPOUT: Abbandono scolastico precoce (Eurostat sdg_04_10) ──
    print("\n[4/24] DROPOUT – Abbandono scolastico precoce (18-24)")
    df = eurostat_to_panel("sdg_04_10",
                           {"sex": "T"},
                           "DROPOUT", start_year, end_year)
    datasets.append(df)

    # ── 5. TERED: Istruzione terziaria 25-34 (Eurostat sdg_04_20) ──
    print("\n[5/24] TERED – Istruzione terziaria (25-34)")
    df = eurostat_to_panel("sdg_04_20",
                           {"sex": "T"},
                           "TERED", start_year, end_year)
    datasets.append(df)

    # ── 7. SPEXP: Spesa protezione sociale % PIL (Eurostat spr_exp_func) ──
    print("\n[7/24] SPEXP – Spesa protezione sociale (% PIL)")
    df = eurostat_to_panel("spr_exp_type",
                           {"unit": "PC_GDP", "spdeps": "TOTAL"},
                           "SPEXP", start_year, end_year)
    datasets.append(df)

    # ── 8. FAMEXP: Spesa famiglia/figli % PIL (Eurostat spr_exp_ffa) ──
    print("\n[8/24] FAMEXP – Spesa famiglia/figli (% PIL)")
    df = eurostat_to_panel("spr_exp_ffa",
                           {"unit": "PC_GDP", "spdep": "SPR", "spdepm": "TOTAL"},
                           "FAMEXP", start_year, end_year)
    datasets.append(df)

    # ── 9. GDP: PIL pro capite PPS (Eurostat nama_10_pc) ──
    print("\n[9/24] GDP – PIL pro capite (PPS)")
    df = eurostat_to_panel("nama_10_pc",
                           {"unit": "CP_PPS_EU27_2020_HAB", "na_item": "B1GQ"},
                           "GDP", start_year, end_year)
    if df.empty:
        raise RuntimeError("GDP: Eurostat senza osservazioni; fallback World Bank disabilitato (unità non equivalente)")
    datasets.append(df)

    # ── 10. GINI: Indice di Gini (World Bank) ──
    print("\n[10/24] GINI – Indice di Gini")
    df = worldbank_indicator("SI.POV.GINI", "GINI", start_year, end_year)
    if df.empty:
        print("    ⚠ GINI non disponibile: proseguo senza sostituire i valori; controllare il report finale.")
    datasets.append(df)

    # ── 11. FORNEET: NEET nati all'estero (Eurostat edat_lfse_28) ──
    print("\n[11/24] FORNEET – NEET nati all'estero (15-29)")
    df = eurostat_to_panel("edat_lfse_28",
                           {"age": "Y15-29", "sex": "T", "c_birth": "FOR", "unit": "PC",
                            "training": "NO_FE_NO_NFE", "wstatus": "NEMP"},
                           "FORNEET", start_year, end_year)
    datasets.append(df)

    # ── 12. MNEET: NEET maschi (Eurostat edat_lfse_20) ──
    print("\n[12/24] MNEET – NEET maschi (15-29)")
    df = eurostat_to_panel("edat_lfse_20",
                           {"age": "Y15-29", "sex": "M", "unit": "PC",
                            "training": "NO_FE_NO_NFE", "wstatus": "NEMP"},
                           "MNEET", start_year, end_year)
    datasets.append(df)

    # ── 13. FNEET: NEET femmine (Eurostat edat_lfse_20) ──
    print("\n[13/24] FNEET – NEET femmine (15-29)")
    df = eurostat_to_panel("edat_lfse_20",
                           {"age": "Y15-29", "sex": "F", "unit": "PC",
                            "training": "NO_FE_NO_NFE", "wstatus": "NEMP"},
                           "FNEET", start_year, end_year)
    datasets.append(df)

    # ── 14. NATNEET: NEET nativi (Eurostat edat_lfse_28) ──
    print("\n[14/24] NATNEET – NEET nativi (15-29)")
    df = eurostat_to_panel("edat_lfse_28",
                           {"age": "Y15-29", "sex": "T", "c_birth": "NAT", "unit": "PC",
                            "training": "NO_FE_NO_NFE", "wstatus": "NEMP"},
                           "NATNEET", start_year, end_year)
    datasets.append(df)

    # HOUSE: rskpovth=TOTAL seleziona il totale; verificare la serie in output.
    # ── 15. HOUSE: Housing cost overburden (Eurostat ilc_lvho07a) ──
    print("\n[15/24] HOUSE – Housing cost overburden rate")
    df = eurostat_to_panel("ilc_lvho07a",
                           {"age": "TOTAL", "sex": "T", "rskpovth": "TOTAL"},
                           "HOUSE", start_year, end_year)
    datasets.append(df)

    # ── 16. HEALTH: Salute percepita 15-24 (OECD) ──
    print("\n[16/24] HEALTH – Salute percepita (15-24)")
    # OECD Health Status - perceived health good/very good, age 15-24
    df = oecd_rest_api("OECD.ELS.HD,DSD_HEALTH_STAT@DF_PHS,1.1",
                       {"AGE": "Y15T24", "SEX": "_T", "HEALTH_STATUS": "G"},
                       "HEALTH", start_year, end_year)
    if df.empty:
        raise RuntimeError("HEALTH: OECD senza osservazioni; fallback Eurostat disabilitato (fasce d'età differenti)")
    datasets.append(df)

    # ── 17. TEMP: Impiego temporaneo 15-24 (OECD) ──
    print("\n[17/24] TEMP – Impiego temporaneo (15-24)")
    df = oecd_rest_api("OECD.ELS.SAE,DSD_TEMP@DF_TEMP_I,1.0",
                       {"AGE": "Y15T24", "SEX": "_T", "MEASURE": "EMP_TEMP"},
                       "TEMP", start_year, end_year)
    if df.empty:
        raise RuntimeError("TEMP: OECD senza osservazioni; fallback Eurostat disabilitato (definizione da verificare)")
    datasets.append(df)

    # ── 18. INTERNET: Famiglie con accesso Internet (Eurostat isoc_ci_in_h) ──
    print("\n[18/24] INTERNET – Accesso Internet famiglie")
    df = eurostat_to_panel("isoc_ci_in_h",
                           {"unit": "PC_HH", "hhtyp": "TOTAL"},
                           "INTERNET", start_year, end_year)
    datasets.append(df)

    # ── 19. OVQ: Overqualification rate (Eurostat) ──
    print("\n[19/24] OVQ – Overqualification rate")
    df = eurostat_to_panel("lfsa_eoqgan",
                           {"age": "Y25-34", "sex": "T", "unit": "PC", "citizen": "TOTAL"},
                            "OVQ", start_year, end_year)
    datasets.append(df)

    # ── 20. LIFEXP: Life expectancy (World Bank) ──
    print("\n[20/26] LIFEXP – Life expectancy")
    df = worldbank_indicator("SP.DYN.LE00.IN", "LIFEXP", start_year, end_year)
    datasets.append(df)

    # ── 21. INAC: Inattività giovanile (Eurostat) ──
    print("\n[21/26] INAC – Inattività giovanile (15-29)")
    df = eurostat_to_panel("edat_lfse_20",
                           {"age": "Y15-29", "sex": "T", "unit": "PC",
                            "wstatus": "INAC"},
                           "INAC", start_year, end_year)
    datasets.append(df)

    # ── 22. EDEXP: Spesa pubblica in educazione (% GDP) ──
    print("\n[22/26] EDEXP – Spesa educazione (% GDP)")
    df = worldbank_indicator("SE.XPD.TOTL.GD.ZS", "EDEXP", start_year, end_year)
    datasets.append(df)

    # ── 23. SUICIDE: Tasso suicidi/autolesionismo (15-24) ──
    print("\n[23/26] SUICIDE – Mortalità per suicidio/autolesionismo (15-24)")
    df = eurostat_to_panel(
    "hlth_cd_acdr2",
    {
        "age": "Y15-24",
        "sex": "T",
        "unit": "RT",
        "icd10": "X60-X84_Y870"
    },
    "SUICIDE",
    start_year,
    end_year
)

    datasets.append(df)
    # ── AROPE: old vs new definition ──────────────────────────────
    print("\n[AROPE] Download old definition – Europe 2020")

    arope_old = eurostat_to_panel(
    "ilc_peps01",
    {
        "age": "Y18-24",
        "sex": "T",
        "unit": "PC"
    },"AROPE_OLD",start_year, end_year)

    print("\n[AROPE] Download new definition – EU 2030")

    arope_new = eurostat_to_panel( "ilc_peps01n",
    {
        "age": "Y18-24",
        "sex": "T",
        "unit": "PC"
    },
    "AROPE_NEW",
    start_year,
    end_year
)

    datasets.append(arope_old)
    datasets.append(arope_new)

    # ── 24. CRIME: Omicidi intenzionali registrati dalla polizia ──
    print("\n[24/26] CRIME – Intentional homicide rate (per 100,000 inhabitants)")

    df = eurostat_to_panel( "crim_off_cat",{ "freq": "A","unit": "P_HTHAB","iccs": "ICCS0101"},"CRIME", start_year, end_year)
    datasets.append(df)

    # ── 25. PENSEXP: Spesa per pensioni % PIL (Eurostat tps00103) ──
    df = eurostat_to_panel(
    "spr_exp_pens",
    {
        "unit": "PC_GDP",
        "spdepb": "TOTAL",
        "spdepm": "TOTAL"
    },
    "PENSEXP",
    start_year,
    end_year
)
    datasets.append(df)
    return datasets


# ─────────────────────────────────────────────────────
# ASSEMBLAGGIO PANEL
# ─────────────────────────────────────────────────────

def build_panel(datasets, start_year, end_year):
    """Unisce tutti i dataset in un unico panel e calcola le variabili derivate."""

    print("\n" + "=" * 60)
    print("ASSEMBLAGGIO PANEL")
    print("=" * 60)

    # Crea lo scaffold completo: tutti i paesi × tutti gli anni
    geos = list(ISO2_TO_NAME.keys())
    years = list(range(start_year, end_year + 1))
    scaffold = pd.DataFrame(
        [(g, y) for g in geos for y in years],
        columns=["geo", "YEAR"]
    )

    # Merge progressivo
    # Una serie completamente vuota interrompe la costruzione del panel.
    # Le osservazioni mancanti nelle serie non vuote restano NaN.
    panel = scaffold.copy()
    for df in datasets:
        value_cols = [c for c in df.columns if c not in ("geo", "YEAR")]

        if not value_cols:
            continue

        var_name = value_cols[0]

        if not df.empty:
            if df.duplicated(["geo", "YEAR"]).any():
                raise ValueError(f"{var_name}: duplicati paese-anno prima del merge")
            panel = panel.merge(df, on=["geo", "YEAR"], how="left", validate="one_to_one")
            n_vals = panel[var_name].notna().sum()
            log(f"{var_name}: {n_vals} osservazioni")
        else:
            raise ValueError(f"{var_name}: serie completamente vuota; acquisizione non validata")

    # ── Variabili derivate ──
    print("\nCalcolo variabili derivate...")

    if "FNEET" in panel.columns and "MNEET" in panel.columns:
        panel["GGAP"] = panel["FNEET"] - panel["MNEET"]
        log("GGAP = FNEET - MNEET")

    if "FORNEET" in panel.columns and "NATNEET" in panel.columns:
        panel["FORGAP"] = panel["FORNEET"] - panel["NATNEET"]
        log("FORGAP = FORNEET - NATNEET")



    # Raccordo retrospettivo 2015–2020: non equivale a una serie disponibile in tempo reale.
    # ── AROPE armonizzata ────────────────────────────────────────

    if "AROPE_OLD" in panel.columns and "AROPE_NEW" in panel.columns:

    # Periodo in cui entrambe le definizioni sono disponibili
        overlap = panel[
            panel["YEAR"].between(2015, 2020)
            & panel["AROPE_OLD"].notna()
            & panel["AROPE_NEW"].notna()
        ].copy()

        # Differenza NEW - OLD
        overlap["AROPE_DIFF"] = (
            overlap["AROPE_NEW"] - overlap["AROPE_OLD"]
        )

    # Correzione specifica per paese
        country_delta = (
            overlap.groupby("geo")["AROPE_DIFF"]
            .mean()
            .to_dict()
        )

    # La nuova definizione è quella di riferimento
        panel["AROPE"] = panel["AROPE_NEW"]

    # Ricostruiamo soltanto gli anni in cui NEW non esiste
        mask = (
            panel["AROPE_NEW"].isna()
            & panel["AROPE_OLD"].notna()
        )

    panel.loc[mask, "AROPE"] = (
            panel.loc[mask, "AROPE_OLD"]
            + panel.loc[mask, "geo"].map(country_delta)
        )

    log(
            f"AROPE armonizzata: "
            f"{panel['AROPE'].notna().sum()} osservazioni"
        )
    panel["GEO"] = panel["geo"].map(ISO2_TO_NAME)
    panel = panel.drop(columns=["geo"])

    # Riordina colonne come il Master Panel originale
    col_order = ["GEO", "YEAR", "NEETRATE", "UNEMP", "EMP", "DROPOUT", "TERED",
                 "AROPE", "SPEXP", "FAMEXP", "GDP", "GINI", "FORNEET", "NATNEET",
                 "FORGAP", "MNEET", "FNEET", "GGAP", "HOUSE", "HEALTH", "TEMP",
                 "INTERNET", "OVQ", "LIFEXP", "INAC", "EDEXP", "SUICIDE", "CRIME", "PENSEXP", "AROPE_OLD", "AROPE_NEW"]
    existing_cols = [c for c in col_order if c in panel.columns]
    panel = panel[existing_cols].sort_values(["GEO", "YEAR"]).reset_index(drop=True)

    return panel


# ─────────────────────────────────────────────────────
# REPORT DI QUALITÀ
# ─────────────────────────────────────────────────────

def quality_report(panel):
    """Stampa un report di completezza del dataset."""

    print("\n" + "=" * 60)
    print("REPORT DI QUALITÀ")
    print("=" * 60)

    total = len(panel)
    print(f"Dimensione panel: {total} osservazioni ({panel['GEO'].nunique()} paesi × {panel['YEAR'].nunique()} anni)")
    print(f"Periodo: {panel['YEAR'].min()} – {panel['YEAR'].max()}")
    print(f"\nCompletezza per variabile:")

    for col in panel.columns:
        if col in ("GEO", "YEAR"):
            continue
        n_valid = panel[col].notna().sum()
        n_miss = total - n_valid
        pct = n_valid / total * 100
        bar = "█" * int(pct / 5) + "░" * (20 - int(pct / 5))
        print(f"  {col:12s}  {bar}  {pct:5.1f}%  ({n_miss} missing)")



# ─────────────────────────────────────────────────────
# ANALISI VIF
# ─────────────────────────────────────────────────────

def save_dataframe_as_table_image(
    df,
    output_path,
    title=None,
    font_size=12,
    scale_x=1.2,
    scale_y=1.4
):
    """
    Salva un DataFrame come immagine tabellare.
    Usata per il report VIF.
    """
    n_rows, n_cols = df.shape

    fig_width = max(8, n_cols * 2.2)
    fig_height = max(3, n_rows * 0.6 + 1.5)

    fig, ax = plt.subplots(figsize=(fig_width, fig_height))
    ax.axis("off")

    if title:
        ax.set_title(title, fontsize=16, fontweight="bold", pad=20)

    table = ax.table(
        cellText=df.values,
        colLabels=df.columns,
        cellLoc="center",
        loc="center"
    )

    table.auto_set_font_size(False)
    table.set_fontsize(font_size)
    table.scale(scale_x, scale_y)

    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor("black")
        cell.set_linewidth(0.6)

        if row == 0:
            cell.set_text_props(weight="bold")
            cell.set_linewidth(1.0)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()


def run_vif_analysis(panel, output_dir, vif_vars=None):
    """
    Calcola missingness e Variance Inflation Factor sul panel appena costruito.

    Output:
        - missing_vif_variables.csv
        - missing_vif_variables.png
        - vif_subset.csv
        - vif_subset_tabella.png
    """
    print("\n" + "=" * 60)
    print("ANALISI VIF")
    print("=" * 60)

    if vif_vars is None:
        vif_vars = VIF_VARS

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    missing_vif_cols = [c for c in vif_vars if c not in panel.columns]

    if missing_vif_cols:
        raise ValueError(
            f"Variabili VIF mancanti nel dataset: {missing_vif_cols}. "
            f"Colonne disponibili: {panel.columns.tolist()}"
        )

    df_vif_all = panel[vif_vars].apply(pd.to_numeric, errors="coerce")

    missing_table = pd.DataFrame({
        "missing_n": df_vif_all.isna().sum(),
        "missing_pct": (df_vif_all.isna().mean() * 100).round(2),
        "non_missing_n": df_vif_all.notna().sum()
    }).sort_values(by="missing_pct", ascending=False)

    print("\nVariabili incluse nel VIF:")
    print(vif_vars)

    print("\nMissing values nelle variabili VIF:")
    print(missing_table)

    missing_csv = output_dir / "missing_vif_variables.csv"
    missing_table.to_csv(missing_csv)

    print("\nReport missing VIF salvato in:")
    print(missing_csv)

    missing_img = missing_table.reset_index().rename(columns={"index": "variable"})
    save_dataframe_as_table_image(
        missing_img,
        output_dir / "missing_vif_variables.png",
        title="Missing values nelle variabili VIF",
        font_size=12,
        scale_x=1.2,
        scale_y=1.4
    )

    df_vif = df_vif_all.dropna()

    print("\nOsservazioni totali nel dataset:")
    print(len(panel))

    print("\nOsservazioni complete disponibili per il VIF:")
    print(len(df_vif))

    if len(df_vif) < len(vif_vars) + 1:
        print("\nATTENZIONE:")
        print(
            f"Osservazioni complete insufficienti per calcolare il VIF. "
            f"Servono almeno {len(vif_vars) + 1}, ma ne restano {len(df_vif)}."
        )
        print(
            "Controlla soprattutto le variabili con maggiore missingness nel file "
            "missing_vif_variables.csv."
        )
        return None, missing_table

    # Calcolo VIF
    X = sm.add_constant(df_vif)

    vif_results = pd.DataFrame({
        "variable": X.columns,
        "VIF": [
            variance_inflation_factor(X.values, i)
            for i in range(X.shape[1])
        ]
    })

    vif_results = vif_results[vif_results["variable"] != "const"]
    vif_results = vif_results.sort_values(by="VIF", ascending=False)
    vif_results["VIF"] = vif_results["VIF"].round(3)

    print("\nRisultati VIF:")
    print(vif_results)

    vif_csv = output_dir / "vif_subset.csv"
    vif_results.to_csv(vif_csv, index=False)

    print("\nRisultati VIF salvati in:")
    print(vif_csv)

    save_dataframe_as_table_image(
        vif_results,
        output_dir / "vif_subset_tabella.png",
        title="Variance Inflation Factor",
        font_size=13,
        scale_x=1.3,
        scale_y=1.5
    )

    print("\nTabella VIF salvata come immagine in:")
    print(output_dir / "vif_subset_tabella.png")

    return vif_results, missing_table


# ─────────────────────────────────────────────────────
# CONFRONTO CON MASTER PANEL MANUALE (opzionale)
# ─────────────────────────────────────────────────────

def compare_with_manual(panel, manual_path):
    """Confronta il panel automatico con quello costruito manualmente."""

    print("\n" + "=" * 60)
    print("CONFRONTO CON MASTER PANEL MANUALE")
    print("=" * 60)

    try:
        manual = pd.read_excel(manual_path)
    except Exception as e:
        print(f"  ✗ Impossibile leggere {manual_path}: {e}")
        return

    common_cols = [c for c in panel.columns if c in manual.columns and c not in ("GEO", "YEAR")]

    merged = panel.merge(manual, on=["GEO", "YEAR"], how="inner", suffixes=("_auto", "_manual"))

    print(f"Osservazioni in comune: {len(merged)}")
    print(f"\nDifferenze per variabile:")

    for col in common_cols:
        auto_col = f"{col}_auto"
        man_col = f"{col}_manual"
        if auto_col in merged.columns and man_col in merged.columns:
            # Converti a numerico (il Master Panel manuale può contenere stringhe come " " o ":")
            merged[auto_col] = pd.to_numeric(merged[auto_col], errors="coerce")
            merged[man_col] = pd.to_numeric(merged[man_col], errors="coerce")
            both_valid = merged[[auto_col, man_col]].dropna()
            if len(both_valid) == 0:
                print(f"  {col:12s}  – nessun confronto possibile")
                continue
            diff = (both_valid[auto_col] - both_valid[man_col]).abs()
            n_match = (diff < 0.1).sum()
            n_total = len(both_valid)
            mae = diff.mean()
            print(f"  {col:12s}  match: {n_match}/{n_total} ({n_match/n_total*100:.1f}%)  MAE: {mae:.3f}")


# ─────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────

def validate_panel(panel, start_year, end_year):
    """Controlli strutturali, non sostituiscono la verifica dei metadati."""
    expected = len(COUNTRIES_EU) * (end_year - start_year + 1)
    if len(panel) != expected or panel.duplicated(["GEO", "YEAR"]).any():
        raise ValueError("Panel: struttura paese-anno non valida")
    for col in ["NEETRATE", "UNEMP", "EMP", "AROPE", "DROPOUT", "TERED", "TEMP"]:
        if col in panel:
            x = pd.to_numeric(panel[col], errors="coerce").dropna()
            if ((x < 0) | (x > 100)).any():
                raise ValueError(f"{col}: valori fuori dall'intervallo 0-100")
    for col in ["GGAP", "FORGAP"]:
        if col in panel:
            x = pd.to_numeric(panel[col], errors="coerce").dropna()
            if ((x < -100) | (x > 100)).any():
                raise ValueError(f"{col}: divario fuori dall'intervallo -100/+100")
    log("Validazione strutturale completata")


def main():
    parser = argparse.ArgumentParser(description="Costruzione automatica Master Panel tesi D'Ottavi")
    parser.add_argument("--start", type=int, default=2004, help="Anno iniziale (default: 2004)")
    parser.add_argument("--end", type=int, default=2023, help="Anno finale (default: 2023)")
    parser.add_argument("--output", type=str, default=str(DEFAULT_OUTPUT),
                        help="Percorso file output (default: data/regenerated/Master_Panel_TEST_VALIDATO.xlsx nella repository)")
    parser.add_argument("--compare", type=str, default=None,
                        help="Percorso Master Panel manuale per confronto (opzionale)")
    parser.add_argument("--skip-vif", action="store_true",
                        help="Salta l\'analisi VIF integrata")
    parser.add_argument("--vif-output", type=str, default=None,
                        help="Cartella output VIF (default: accanto al file Excel, output_corr_vif)")
    args = parser.parse_args()
    if Path(args.output).resolve() == (REPO_ROOT / "data" / "Master_Panel_TEST_VALIDATO.xlsx").resolve():
        parser.error("Il dataset storico della tesi non deve essere sovrascritto.")
    if args.start > args.end:
        parser.error("L’anno iniziale non può superare quello finale.")

    print("╔══════════════════════════════════════════════════════════╗")
    print("║   BUILD DATASET – Tesi D'Ottavi (Open Data & NEET)     ║")
    print("╠══════════════════════════════════════════════════════════╣")
    print(f"║   Periodo: {args.start} – {args.end}                            ║")
    print(f"║   Output:  {args.output:<45s}║")
    print("╚══════════════════════════════════════════════════════════╝")

    # Download
    datasets = download_all(args.start, args.end)

    # Assemblaggio
    panel = build_panel(datasets, args.start, args.end)
    validate_panel(panel, args.start, args.end)
    # Analisi raccordo AROPE OLD vs NEW
    arope_overlap, arope_bridge = analyze_arope_bridge(panel)

    # Quality report
    quality_report(panel)

    # Analisi VIF integrata
    if not args.skip_vif:
        output_path = Path(args.output)
        base_dir = output_path.parent if str(output_path.parent) not in ("", ".") else Path(".")
        vif_output_dir = Path(args.vif_output) if args.vif_output else base_dir / "output_corr_vif"
        run_vif_analysis(panel, vif_output_dir, VIF_VARS)

    # Salvataggio
    output_path = Path(args.output)
    if str(output_path.parent) not in ("", "."):
        output_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"\nSalvataggio → {args.output}")

    with pd.ExcelWriter(args.output, engine="openpyxl") as writer:

        panel.to_excel(
            writer,
            sheet_name="Panel",
            index=False
        )

        arope_overlap.to_excel(
            writer,
            sheet_name="AROPE_overlap",
            index=False
        )

        arope_bridge.to_excel(
            writer,
            sheet_name="AROPE_bridge",
            index=False
        )

    print("✓ Dataset salvato con successo!")

    # Confronto opzionale
    if args.compare:
        compare_with_manual(panel, args.compare)
    print("\n✓ Completato!")


if __name__ == "__main__":
    main()
