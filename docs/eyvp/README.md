# EYVP — metadati e provenienza

Panel annuale di 29 paesi, 2004–2023. Il file ufficiale resta `data/Master_Panel_TEST_VALIDATO.xlsx`, foglio Panel. `provenance.json` identifica mediante SHA-256 la copia analizzata. `data_dictionary.csv` registra codici, filtri e provenienza; `countries.csv` documenta il perimetro e la disponibilità NEET; `coverage.csv` riporta la copertura finale su 580 unità. Celle mancanti non equivalgono a zero.

Acquisizione automatizzata: Eurostat tramite eurostat.get_data_df (flags=False), OECD tramite REST SDMX-CSV 2.0, World Bank tramite wbgapi. Le date originarie di estrazione non sono documentate nella copia disponibile; la data di audit non è una data di estrazione. Il codice non conserva i flag Eurostat e OECD nel panel e non applica correzioni autonome della discontinuità EU-LFS 2021. UNEMP: media dei 12 valori mensili non destagionalizzati, con esclusione degli anni incompleti. AROPE: nuova definizione quando disponibile, altrimenti vecchia definizione più differenza media nazionale NEW−OLD nel 2015–2020. Raccordo retrospettivo, non informazione disponibile in tempo reale. GGAP e FORGAP sono differenze in punti percentuali.

Perimetro geografico predefinito nel codice; non è documentata una soglia quantitativa originaria di inclusione. Nessuna generalizzazione automatica all'intera UE. Il panel contiene tutte le combinazioni paese-anno; i campioni analitici possono essere incompleti.

## Riutilizzo

Proposta di licenza CC BY 4.0 per i contributi originali alla documentazione e struttura del panel, subordinata all'approvazione dell'autore; non modifica i diritti sui dati di terzi. La licenza del codice è distinta. Attribuire sempre le fonti e indicare le trasformazioni. Eurostat non è responsabile delle elaborazioni dell'autore. Non è implicata alcuna approvazione da parte delle fonti.

- Eurostat: https://ec.europa.eu/eurostat/help/copyright-notice
- OECD: https://www.oecd.org/en/about/terms-conditions.html
- World Bank: https://www.worldbank.org/ext/en/legal/terms-conditions/datasets
- EU-LFS: https://ec.europa.eu/eurostat/statistics-explained/index.php?title=EU_labour_force_survey_-_correction_for_breaks_in_time_series

Le condizioni generali sono state consultate il 19 dicembre 2026; eventuali restrizioni specifiche e diritti di terzi richiedono verifica per serie. Non si certifica una licenza uniforme per tutti i valori.
