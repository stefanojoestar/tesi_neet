
# Io non ho scelto niente

Open Data per lo studio della vulnerabilità giovanile in Europa:
analisi data-driven, modelli di intelligenza artificiale e visual analytics.

## Il progetto

Repository scientifico a supporto della tesi del Master di II livello
in Scienza dei dati per il Processo Decisionale Pubblico,
Università di Roma Tor Vergata.

Il progetto analizza la vulnerabilità giovanile in Europa attraverso
l'integrazione di Open Data, tecniche statistiche, modelli econometrici,
Machine Learning e Visual Analytics.

## Componenti

- EYVP — European Youth Vulnerability Panel: 29 paesi europei,
  periodo 2004–2023, 580 unità paese-anno potenziali.
- Analisi delle componenti principali (PCA).
- EIRI — European Index of Risk and Inclusion.
- Modelli econometrici per dati panel.
- Machine Learning e interpretabilità mediante SHAP.
- SCOTT — Social Context-Oriented Trajectory Tracker.
- Cinque dashboard interattive realizzate con Tableau.

## Struttura del repository

| Directory | Contenuto |
|---|---|
| `data/` | Master Panel ufficiale validato |
| `scripts/` | Pipeline statistica e computazionale |
| `outputs/` | Risultati scientifici validati |
| `scott/` | Applicazione Streamlit e risorse runtime |
| `tableau/` | Origini dati e cinque workbook Tableau |
| `tests/` | Controlli di integrità e sintassi |

## Installazione

Ambiente di riferimento: Python 3.9.13.

Creazione dell'ambiente virtuale e installazione delle dipendenze:

```bash
python -m venv .venv
python -m pip install -r requirements.txt
```

Il file `requirements-lock.txt` documenta le versioni dei pacchetti
presenti nell'ambiente originale di ricerca.

## Riproducibilità

La pipeline deve essere eseguita dalla radice del repository,
utilizzando l'ambiente virtuale configurato.

Ordine di esecuzione:

1. ETL — `scripts/01_etl/` (facoltativo).
2. PCA — `scripts/02_pca/`.
3. EIRI — `scripts/03_eiri/`.
4. Econometria — `scripts/04_econometrics/` (17, 14, 15).
5. Machine Learning — `scripts/05_machine_learning/` (07, 08, 09, 18).
6. Explainability — `scripts/06_explainability/`.
7. Forecast e Outlook — `scripts/07_forecast_outlook/`.

Il Master Panel incluso costituisce la fonte ufficiale della ricerca.
Una nuova acquisizione dalle fonti online potrebbe produrre dati
differenti a causa delle revisioni statistiche.

Si raccomanda di eseguire la pipeline su una copia del repository,
per preservare gli output scientifici originali.

I modelli serializzati non sono inclusi e possono essere rigenerati.

## SCOTT

SCOTT integra modelli XGBoost, contributi SHAP, analisi previsionali,
scenari esplorativi e un assistente linguistico locale basato su
Qwen 2.5 3B tramite Ollama.

Le risposte dell'assistente sono vincolate a informazioni validate,
con meccanismi di controllo e fallback deterministico.

Gli input runtime dell'applicazione sono inclusi nella directory
`scott/` e devono essere sincronizzati esplicitamente in caso
di rigenerazione dei risultati scientifici.

## Tableau

La directory `tableau/` contiene le origini dati definitive
e i cinque workbook TWBX utilizzati nella ricerca.

## Integrità

Il file `SOURCE_MANIFEST.csv` documenta la provenienza e gli hash
SHA-256 dei materiali inclusi.

Per verificare l'integrità dei file e la sintassi degli script:

```bash
python tests/check_integrity.py
```
### Fonti statistiche e condizioni di riutilizzo

L'European Youth Vulnerability Panel (EYVP) integra dati statistici aggregati relativi a 29 paesi europei per il periodo 2004–2023.

**Eurostat**

Dataset utilizzati: `edat_lfse_20`, `edat_lfse_28`, `yth_empl_020`, `sdg_04_10`, `sdg_04_20`, `spr_exp_type`, `spr_exp_ffa`, `nama_10_pc`, `ilc_lvho07a`, `isoc_ci_in_h`, `lfsa_eoqgan`, `hlth_cd_acdr2`, `ilc_peps01`, `ilc_peps01n`, `crim_off_cat`, `spr_exp_pens`.

- [Eurostat Data Browser](https://ec.europa.eu/eurostat/databrowser/)
- [Copyright notice and free re-use of data](https://ec.europa.eu/eurostat/help/copyright-notice)

**OECD**

- Infra-annual labour statistics — `OECD.SDD.TPS,DSD_LFS@DF_IALFS_UNE_M`
- Perceived health status — `OECD.ELS.HD,DSD_HEALTH_STAT@DF_PHS,1.1`
- Employment by permanency of the job – Incidence — `OECD.ELS.SAE,DSD_TEMP@DF_TEMP_I,1.0`

Consultabili tramite [OECD Data Explorer](https://data-explorer.oecd.org/), secondo i relativi [Terms & Conditions](https://www.oecd.org/en/about/terms-conditions.html).

**World Bank – World Development Indicators**

- [Gini index](https://data.worldbank.org/indicator/SI.POV.GINI) — Poverty and Inequality Platform, Luxembourg Income Study e fonti statistiche nazionali.
- [Life expectancy at birth](https://data.worldbank.org/indicator/SP.DYN.LE00.IN) — United Nations Population Division, istituti statistici nazionali ed Eurostat.
- [Government expenditure on education](https://data.worldbank.org/indicator/SE.XPD.TOTL.GD.ZS) — UNESCO Institute for Statistics.

Gli indicatori riportano la licenza [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/).

**Elaborazioni e redistribuzione**

I dati originari sono stati sottoposti a procedure di selezione, aggregazione temporale, armonizzazione, integrazione e trasformazione, documentate nella tesi e negli script del repository.

Il dataset è distribuito nell'ambito di un progetto accademico e di ricerca non commerciale. Il successivo riutilizzo rimane subordinato alle condizioni dei rispettivi fornitori, inclusi gli obblighi di attribuzione, le restrizioni commerciali eventualmente applicabili e i diritti di terze parti.

La licenza MIT si applica esclusivamente al codice originale del progetto.

Le elaborazioni, gli indicatori compositi, le interpretazioni e i risultati presentati sono responsabilità esclusiva dell'autore e non rappresentano le posizioni ufficiali delle istituzioni citate.
## Licenza

Il codice originale del progetto è distribuito sotto licenza MIT.

La licenza non si estende automaticamente ai dati, ai modelli
preaddestrati e agli asset di terze parti, che rimangono soggetti
alle rispettive condizioni di utilizzo e redistribuzione.

### Crediti musicali

L'accompagnamento musicale di SCOTT è tratto dal canale [Chiptune Planet](https://www.youtube.com/watch?v=Xj7bCwbrJEg).

Il contenuto audio non è distribuito con il repository e rimane un asset locale facoltativo. Tutti i diritti appartengono ai rispettivi titolari. La licenza MIT del progetto non si estende al materiale musicale.

