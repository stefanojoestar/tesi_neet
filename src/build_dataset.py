"""
build_dataset.py  –  Costruzione automatica del Master Panel per la tesi D'Ottavi
==================================================================================
Scarica i dati da Eurostat, OECD e World Bank tramite le rispettive API,
li integra in un unico panel paese-anno e salva il risultato in Excel.

Requisiti:
    pip install eurostat wbgapi pandas openpyxl requests

Uso:
    python build_dataset.py                  # genera DB_Tesi/Master_Panel_auto.xlsx
    python build_dataset.py --start 2004 --end 2023
    python build_dataset.py --output mio_file.xlsx

Autore: Stefano D'Ottavi – Tesi Master Data Science
Ultima modifica: marzo 2026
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

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────
# CONFIGURAZIONE
# ─────────────────────────────────────────────────────

# 29 paesi europei del panel (codici ISO-2 Eurostat)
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
        except Exception:
            print(f"    ✗ Impossibile scaricare {dataset_code}")
            return pd.DataFrame(columns=["geo", "YEAR", value_name])

    # Applica filtri sulle colonne categoriali
    for col, val in filters.items():
        col_lower = col.lower()
        # Cerca la colonna (case-insensitive)
        matching = [c for c in df.columns if c.lower() == col_lower]
        if matching:
            if isinstance(val, list):
                df = df[df[matching[0]].isin(val)]
            else:
                df = df[df[matching[0]] == val]

    # Individua la colonna geografica (può chiamarsi "geo", "geo\TIME_PERIOD", ecc.)
    geo_col = None
    for c in df.columns:
        if c.lower().startswith("geo"):
            geo_col = c
            break
    if geo_col is None:
        print(f"    ✗ Colonna geografica non trovata. Colonne: {list(df.columns)}")
        return pd.DataFrame(columns=["geo", "YEAR", value_name])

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

    return df_melted[["geo", "YEAR", value_name]].dropna(subset=[value_name])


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

        # Applica filtri
        for col, val in filters.items():
            if col in df.columns:
                if isinstance(val, list):
                    df = df[df[col].isin(val)]
                else:
                    df = df[df[col] == val]

        # Mappa codici OECD → ISO-2
        oecd_to_iso2 = {v: k for k, v in ISO2_TO_OECD.items()}
        df["geo"] = df["REF_AREA"].map(oecd_to_iso2)
        df["YEAR"] = pd.to_numeric(df["TIME_PERIOD"].astype(str).str[:4], errors="coerce").astype(int)
        df[value_name] = pd.to_numeric(df["OBS_VALUE"], errors="coerce")

        return df[["geo", "YEAR", value_name]].dropna(subset=[value_name, "geo"])

    except Exception as e:
        print(f"    ✗ OECD REST failed for {dataset_ref}: {e}")
        return pd.DataFrame(columns=["geo", "YEAR", value_name])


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

        return df_melted[["geo", "YEAR", value_name]].dropna(subset=[value_name])

    except Exception as e:
        print(f"    ✗ World Bank failed for {indicator_code}: {e}")
        return pd.DataFrame(columns=["geo", "YEAR", value_name])


# ─────────────────────────────────────────────────────
# DOWNLOAD DI OGNI VARIABILE
# ─────────────────────────────────────────────────────

def download_all(start_year, end_year):
    """Scarica tutte le  variabili e le restituisce come lista di DataFrame."""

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
                       {"AGE": "Y15T24", "SEX": "_T", "FREQ": "M"},
                       "UNEMP", start_year, end_year)
    if not df.empty:
        # OECD fornisce dati mensili: calcola media annuale
        df = df.groupby(["geo", "YEAR"], as_index=False)["UNEMP"].mean()
    if df.empty:
        log("Fallback: World Bank")
        df = worldbank_indicator("SL.UEM.1524.ZS", "UNEMP", start_year, end_year)
    datasets.append(df)

    # ── 3. EMP: Occupazione giovanile 15-29 (Eurostat yth_empl_020) ──
    print("\n[3/24] EMP – Tasso di occupazione giovanile (15-29)")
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

    # ── 6. AROPE: Rischio povertà 18-24 (Eurostat ilc_li02) ──
    print("\n[6/24] AROPE – Rischio povertà (18-24)")
    df = eurostat_to_panel("ilc_li02",
                           {"age": "Y18-24", "sex": "T", "unit": "PC",
                            "indic_il": "LI_R_MD60"},
                           "AROPE", start_year, end_year)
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
        log("Fallback: World Bank")
        df = worldbank_indicator("NY.GDP.PCAP.PP.CD", "GDP", start_year, end_year)
    datasets.append(df)

    # ── 10. GINI: Indice di Gini (World Bank) ──
    print("\n[10/24] GINI – Indice di Gini")
    df = worldbank_indicator("SI.POV.GINI", "GINI", start_year, end_year)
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

    # ── 15. HOUSE: Housing cost overburden (Eurostat ilc_lvho07a) ──
    print("\n[15/24] HOUSE – Housing cost overburden rate")
    df = eurostat_to_panel("ilc_lvho07a",
                           {"age": "TOTAL", "sex": "T", "incgrp": "A_MD60"},
                           "HOUSE", start_year, end_year)
    datasets.append(df)

    # ── 16. HEALTH: Salute percepita 15-24 (OECD) ──
    print("\n[16/24] HEALTH – Salute percepita (15-24)")
    # OECD Health Status - perceived health good/very good, age 15-24
    df = oecd_rest_api("OECD.ELS.HD,DSD_HEALTH_STAT@DF_PHS,1.1",
                       {"AGE": "Y15T24", "SEX": "_T", "HEALTH_STATUS": "G"},
                       "HEALTH", start_year, end_year)
    if df.empty:
        log("Fallback: Eurostat hlth_silc_01")
        df = eurostat_to_panel("hlth_silc_01",
                               {"age": "Y16-24", "sex": "T", "levels": "GD_VGD",
                                "unit": "PC"},
                               "HEALTH", start_year, end_year)
    datasets.append(df)

    # ── 17. TEMP: Impiego temporaneo 15-24 (OECD) ──
    print("\n[17/24] TEMP – Impiego temporaneo (15-24)")
    df = oecd_rest_api("OECD.ELS.SAE,DSD_TEMP@DF_TEMP_I,1.0",
                       {"AGE": "Y15T24", "SEX": "_T", "MEASURE": "EMP_TEMP"},
                       "TEMP", start_year, end_year)
    if df.empty:
        log("Fallback: Eurostat lfsa_etpgan")
        df = eurostat_to_panel("lfsa_etpgan",
                               {"age": "Y15-24", "sex": "T", "unit": "PC_EMP",
                                "citizen": "TOTAL"},
                               "TEMP", start_year, end_year)
    datasets.append(df)

    # ── 18. INTERNET: Famiglie con accesso Internet (Eurostat isoc_ci_in_h) ──
    print("\n[18/24] INTERNET – Accesso Internet famiglie")
    df = eurostat_to_panel("isoc_ci_in_h",
                           {"unit": "PC_HH", "hhtyp": "TOTAL"},
                           "INTERNET", start_year, end_year)
    datasets.append(df)

    # ── 21. OVQ: Overqualification rate (Eurostat) ──
    print("\n[21] OVQ – Overqualification rate")
    df = eurostat_to_panel("lfsa_eoqgan",
                           {"age": "Y15-34", "sex": "T", "unit": "PC_ACT"},
                           "OVQ", start_year, end_year)
    datasets.append(df)

    # ── 22. LIFEXP: Life expectancy (World Bank) ──
    print("\n[22] LIFEXP – Life expectancy")
    df = worldbank_indicator("SP.DYN.LE00.IN", "LIFEXP", start_year, end_year)
    datasets.append(df)

    # ── 23. INAC: Inattività giovanile (Eurostat) ──
    print("\n[23] INAC – Inattività giovanile (15-29)")
    df = eurostat_to_panel("edat_lfse_20",
                           {"age": "Y15-29", "sex": "T", "unit": "PC",
                            "wstatus": "INAC"},
                           "INAC", start_year, end_year)
    datasets.append(df)

    # ── 24. EDEXP: Spesa pubblica in educazione (% GDP) ──
    print("\n[24] EDEXP – Spesa educazione (% GDP)")
    df = worldbank_indicator("SE.XPD.TOTL.GD.ZS", "EDEXP", start_year, end_year)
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
    panel = scaffold.copy()
    for df in datasets:
        if not df.empty:
            var_name = [c for c in df.columns if c not in ("geo", "YEAR")][0]
            df_dedup = df.drop_duplicates(subset=["geo", "YEAR"], keep="first")
            panel = panel.merge(df_dedup, on=["geo", "YEAR"], how="left")
            n_vals = panel[var_name].notna().sum()
            log(f"{var_name}: {n_vals} osservazioni")

    # ── Variabili derivate ──
    print("\nCalcolo variabili derivate...")

    if "FNEET" in panel.columns and "MNEET" in panel.columns:
        panel["GGAP"] = panel["FNEET"] - panel["MNEET"]
        log("GGAP = FNEET - MNEET")

    if "FORNEET" in panel.columns and "NATNEET" in panel.columns:
        panel["FORGAP"] = panel["FORNEET"] - panel["NATNEET"]
        log("FORGAP = FORNEET - NATNEET")

    # Sostituisci codici ISO-2 con nomi paese
    panel["GEO"] = panel["geo"].map(ISO2_TO_NAME)
    panel = panel.drop(columns=["geo"])

    # Riordina colonne come il Master Panel originale
    col_order = ["GEO", "YEAR", "NEETRATE", "UNEMP", "EMP", "DROPOUT", "TERED",
                 "AROPE", "SPEXP", "FAMEXP", "GDP", "GINI", "FORNEET", "NATNEET",
                 "FORGAP", "MNEET", "FNEET", "GGAP", "HOUSE", "HEALTH", "TEMP", "INTERNET", "OVQ", "LIFEXP", "INAC", "EDEXP"]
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

def main():
    parser = argparse.ArgumentParser(description="Costruzione automatica Master Panel tesi D'Ottavi")
    parser.add_argument("--start", type=int, default=2004, help="Anno iniziale (default: 2004)")
    parser.add_argument("--end", type=int, default=2023, help="Anno finale (default: 2023)")
    parser.add_argument("--output", type=str, default="DB_Tesi/Master_Panel_auto.xlsx",
                        help="Percorso file output (default: DB_Tesi/Master_Panel_auto.xlsx)")
    parser.add_argument("--compare", type=str, default=None,
                        help="Percorso Master Panel manuale per confronto (opzionale)")
    args = parser.parse_args()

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

    # Quality report
    quality_report(panel)

    # Salvataggio
    print(f"\nSalvataggio → {args.output}")
    panel.to_excel(args.output, index=False, sheet_name="Panel")
    print("✓ Dataset salvato con successo!")

    # Confronto opzionale
    if args.compare:
        compare_with_manual(panel, args.compare)
    elif "DB_Tesi/Master Panel.xlsx" in [f"DB_Tesi/Master Panel.xlsx"]:
        # Confronto automatico se il file manuale è nella stessa cartella
        import os
        manual_path = "DB_Tesi/Master Panel.xlsx"
        if os.path.exists(manual_path):
            compare_with_manual(panel, manual_path)

    print("\n✓ Completato!")


if __name__ == "__main__":
    main()
