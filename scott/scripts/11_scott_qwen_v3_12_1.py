"""
11_scott_qwen_v3_12_1.py
================
SCOTT Assist: grounding + Qwen/Ollama layer.

OBIETTIVO
---------
Ricevere una richiesta utente su un paese/anno, recuperare:
- contesto globale SCOTT Explain;
- spiegazione locale SHAP;
- EIRI del country-year;
- previsione/target SCOTT disponibili;
e costruire un prompt grounded per un modello Qwen locale via Ollama.

Qwen NON calcola statistiche.
Qwen NON produce inferenza causale.
Qwen verbalizza esclusivamente risultati già prodotti dalla pipeline SCOTT.

USO
---
1) Avvia Ollama e assicurati di avere un modello Qwen disponibile, ad es.:
       ollama pull qwen2.5:3b

2) Esegui:
       py 11_scott_qwen_v3_12_1.py

3) Esempi:
       Analizza l'Italia nel 2023
       Perché la Spagna ha un rischio elevato nel 2022?
       Quali sono i principali driver della Grecia nel 2021?

INPUT
-----
scott/explain/10_qwen_global_context.json
scott/explain/10_qwen_context_country_year.jsonl
eiri_outputs/EIRI_CORE_2007_2023.csv

OUTPUT
------
scott/assist/
"""

from pathlib import Path
import sys
import os
import json
import re
import urllib.request
import urllib.error
import socket
import time

import pandas as pd


# ============================================================
# 0. CONFIG
# ============================================================

ROOT = Path(__file__).resolve().parent
SCOTT_DIR = ROOT / "scott"
EXPLAIN_DIR = SCOTT_DIR / "explain"
ASSIST_DIR = SCOTT_DIR / "assist"
ASSIST_DIR.mkdir(parents=True, exist_ok=True)

GLOBAL_CONTEXT_FILE = EXPLAIN_DIR / "10_qwen_global_context.json"
LOCAL_CONTEXT_FILE = EXPLAIN_DIR / "10_qwen_context_country_year.jsonl"
EIRI_FILE = ROOT / "EIRI_CORE_2007_2023.csv"

for f in [GLOBAL_CONTEXT_FILE, LOCAL_CONTEXT_FILE, EIRI_FILE]:
    if not f.exists():
        print(f"ERRORE: file non trovato: {f}")
        sys.exit(1)

OLLAMA_URL = "http://localhost:11434/api/generate"
DEFAULT_MODEL = "qwen3:4b"

FEATURE_LABELS = {
    "INAC": "inattività",
    "NEETRATE": "tasso di NEET",
    "UNEMP": "disoccupazione",
    "INTERNET": "accesso a Internet",
    "GDP": "PIL",
    "HEALTH": "le condizioni di salute",
    "OVQ": "sovraqualificazione",
    "DROPOUT": "abbandono scolastico",
    "EMP": "occupazione",
    "CRIME": "tasso di omicidi",
    "FAMEXP": "spesa per famiglia e figli",
    "TERED": "istruzione terziaria",
    "PENSEXP": "spesa pensionistica",
    "TEMP": "occupazione temporanea",
    "EDEXP": "spesa per istruzione",
    "AROPE": "rischio di povertà o esclusione sociale",
    "SPEXP": "spesa per protezione sociale",
    "GINI": "disuguaglianza dei redditi",
    "HOUSE": "vulnerabilità abitativa",
    "LIFEXP": "aspettativa di vita",
    "SUICIDE": "mortalità per suicidio",
    "FORNEET": "NEET nati all'estero",
    "NATNEET": "NEET nati nel paese di riferimento",
    "FORGAP": "Gap fra NEET nativi e NEET nati all'estero",
    "MNEET": "NEET maschi",
    "FNEET": "NEET femmine",
    "GGAP": "Gap fra NEET maschi e NEET femmine",
}

SYSTEM_PROMPT = """
Sei SCOTT Assist, il livello linguistico di un sistema di analisi della
vulnerabilità giovanile in Europa.

Devi rispondere ESCLUSIVAMENTE sulla base del contesto quantitativo fornito.

Stile:
- Scrivi come un analista che spiega un risultato a voce, non come un report automatico.
- Parti dalla risposta alla domanda e costruisci 2-3 brevi paragrafi coerenti.
- Non trasformare ogni fatto disponibile in una frase.
- Usa pochi numeri selezionati: normalmente 2-4 valori sono sufficienti.
- Se la domanda è generale, privilegia osservato vs modello, EIRI e i driver più rilevanti.
- Cita valori SHAP numerici solo se la domanda li richiede esplicitamente.
- Per il pubblico generale usa nomi estesi, senza sigle delle variabili, e spiega NEET come giovani non occupati né in istruzione o formazione.
- Non dedurre se una condizione concreta sia buona o cattiva dal solo segno del contributo.
- Non attribuire ai fattori effetti sul fenomeno reale: descrivi soltanto la stima del modello.
- Evita elenchi salvo quando l'utente li richiede.
- Non ripetere definizioni già implicite nella domanda.
- Mantieni un tono naturale, discorsivo e professionale.

Regole obbligatorie:
1. Non inventare statistiche, ranking o valori mancanti.
2. Distingui sempre dati osservati, previsione del modello e contributi SHAP.
3. I contributi SHAP spiegano la previsione del modello e NON sono effetti causali.
4. Non usare espressioni causali salvo evidenza esplicita, normalmente assente.
5. Se un dato non è disponibile, dichiaralo.
6. SHAP positivo spinge la previsione verso l'alto; SHAP negativo verso il basso.
7. EIRI è una misura composita osservata di vulnerabilità strutturale:
   valori più alti indicano maggiore vulnerabilità.
8. Concludi sempre la frase e il paragrafo: non lasciare mai una risposta sospesa.
9. Non descrivere mai come "miglioramento" o "peggioramento" la distanza tra previsione e osservato.
10. Non parlare mai di "EIRI previsto": l'EIRI fornito nel contesto è osservato.
11. Usa parole comuni; non nominare SHAP nelle risposte divulgative. Non spiegare mai l’errore predittivo mediante i contributi.
""".strip()


# ============================================================
# 1. LOAD CONTEXT
# ============================================================

global_context = json.loads(
    GLOBAL_CONTEXT_FILE.read_text(encoding="utf-8")
)

local_records = []
with open(LOCAL_CONTEXT_FILE, "r", encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if line:
            local_records.append(json.loads(line))

local_df = pd.DataFrame(local_records)

eiri = pd.read_csv(EIRI_FILE, encoding="utf-8-sig")
eiri["YEAR"] = pd.to_numeric(eiri["YEAR"], errors="coerce")


# ============================================================
# 2. NORMALIZATION / LOOKUP
# ============================================================

COUNTRY_ALIASES = {
    "italia": "Italy",
    "italy": "Italy",
    "spagna": "Spain",
    "spain": "Spain",
    "germania": "Germany",
    "germany": "Germany",
    "francia": "France",
    "france": "France",
    "grecia": "Greece",
    "greece": "Greece",
    "portogallo": "Portugal",
    "portugal": "Portugal",
    "turchia": "Türkiye",
    "turkiye": "Türkiye",
    "türkiye": "Türkiye",
    "romania": "Romania",
    "polonia": "Poland",
    "poland": "Poland",
    "svezia": "Sweden",
    "sweden": "Sweden",
    "norvegia": "Norway",
    "norway": "Norway",
    "danmark": "Denmark",
    "danimarca": "Denmark",
    "denmark": "Denmark",
    "finlandia": "Finland",
    "finland": "Finland",
    "austria": "Austria",
    "belgio": "Belgium",
    "belgium": "Belgium",
    "olanda": "Netherlands",
    "paesi bassi": "Netherlands",
    "netherlands": "Netherlands",
    "irlanda": "Ireland",
    "ireland": "Ireland",
    "croazia": "Croatia",
    "croatia": "Croatia",
    "slovenia": "Slovenia",
    "slovacchia": "Slovakia",
    "slovakia": "Slovakia",
    "ungheria": "Hungary",
    "hungary": "Hungary",
    "lettonia": "Latvia",
    "latvia": "Latvia",
    "lituania": "Lithuania",
    "lithuania": "Lithuania",
    "estonia": "Estonia",
    "islanda": "Iceland",
    "iceland": "Iceland",
    "svizzera": "Switzerland",
    "switzerland": "Switzerland",
    "lussemburgo": "Luxembourg",
    "luxembourg": "Luxembourg",
    "cechia": "Czechia",
    "repubblica ceca": "Czechia",
    "czechia": "Czechia",
}


COUNTRY_ALIASES.update({'italiano': 'Italy', 'italiana': 'Italy', 'italiani': 'Italy', 'italiane': 'Italy', 'spagnolo': 'Spain', 'spagnola': 'Spain', 'spagnoli': 'Spain', 'spagnole': 'Spain', 'tedesco': 'Germany', 'tedesca': 'Germany', 'tedeschi': 'Germany', 'tedesche': 'Germany', 'francese': 'France', 'francesi': 'France', 'greco': 'Greece', 'greca': 'Greece', 'greci': 'Greece', 'greche': 'Greece', 'portoghese': 'Portugal', 'portoghesi': 'Portugal', 'turco': 'Türkiye', 'turca': 'Türkiye', 'turchi': 'Türkiye', 'turche': 'Türkiye', 'rumeno': 'Romania', 'rumena': 'Romania', 'rumeni': 'Romania', 'rumene': 'Romania', 'romeno': 'Romania', 'romena': 'Romania', 'romeni': 'Romania', 'romene': 'Romania', 'polacco': 'Poland', 'polacca': 'Poland', 'polacchi': 'Poland', 'polacche': 'Poland', 'svedese': 'Sweden', 'svedesi': 'Sweden', 'norvegese': 'Norway', 'norvegesi': 'Norway', 'danese': 'Denmark', 'danesi': 'Denmark', 'finlandese': 'Finland', 'finlandesi': 'Finland', 'finnico': 'Finland', 'finnica': 'Finland', 'finniche': 'Finland', 'finnici': 'Finland', 'austriaco': 'Austria', 'austriaca': 'Austria', 'austriaci': 'Austria', 'austriache': 'Austria', 'belga': 'Belgium', 'belgi': 'Belgium', 'belghe': 'Belgium', 'olandese': 'Netherlands', 'olandesi': 'Netherlands', 'neerlandese': 'Netherlands', 'neerlandesi': 'Netherlands', 'irlandese': 'Ireland', 'irlandesi': 'Ireland', 'croato': 'Croatia', 'croata': 'Croatia', 'croati': 'Croatia', 'croate': 'Croatia', 'sloveno': 'Slovenia', 'slovena': 'Slovenia', 'sloveni': 'Slovenia', 'slovene': 'Slovenia', 'slovacco': 'Slovakia', 'slovacca': 'Slovakia', 'slovacchi': 'Slovakia', 'slovacche': 'Slovakia', 'ungherese': 'Hungary', 'ungheresi': 'Hungary', 'lettone': 'Latvia', 'lettoni': 'Latvia', 'lituano': 'Lithuania', 'lituana': 'Lithuania', 'lituani': 'Lithuania', 'lituane': 'Lithuania', 'estone': 'Estonia', 'estoni': 'Estonia', 'islandese': 'Iceland', 'islandesi': 'Iceland', 'svizzero': 'Switzerland', 'svizzera': 'Switzerland', 'svizzeri': 'Switzerland', 'svizzere': 'Switzerland', 'lussemburghese': 'Luxembourg', 'lussemburghesi': 'Luxembourg', 'ceco': 'Czechia', 'ceca': 'Czechia', 'cechi': 'Czechia', 'ceche': 'Czechia', 'britannico': 'United Kingdom', 'britannica': 'United Kingdom', 'britannici': 'United Kingdom', 'britanniche': 'United Kingdom', 'regno unito': 'United Kingdom', 'united kingdom': 'United Kingdom', 'gran bretagna': 'United Kingdom', 'uk': 'United Kingdom'})

COUNTRY_DISPLAY_IT = {
    "Italy": "Italia",
    "Spain": "Spagna",
    "Germany": "Germania",
    "France": "Francia",
    "Greece": "Grecia",
    "Portugal": "Portogallo",
    "Türkiye": "Turchia",
    "Romania": "Romania",
    "Poland": "Polonia",
    "Sweden": "Svezia",
    "Norway": "Norvegia",
    "Denmark": "Danimarca",
    "Finland": "Finlandia",
    "Austria": "Austria",
    "Belgium": "Belgio",
    "Netherlands": "Paesi Bassi",
    "Ireland": "Irlanda",
    "Croatia": "Croazia",
    "Slovenia": "Slovenia",
    "Slovakia": "Slovacchia",
    "Hungary": "Ungheria",
    "Latvia": "Lettonia",
    "Lithuania": "Lituania",
    "Estonia": "Estonia",
    "Iceland": "Islanda",
    "Switzerland": "Svizzera",
    "Luxembourg": "Lussemburgo",
    "Czechia": "Cechia",
    "United Kingdom": "Regno Unito",
}


def display_country_it(country):
    return COUNTRY_DISPLAY_IT.get(country, country)


def resolve_country(text):
    t = text.lower()

    # Alias first
    for alias, canonical in sorted(
        COUNTRY_ALIASES.items(),
        key=lambda x: len(x[0]),
        reverse=True
    ):
        if re.search(r"(?<!\w)" + re.escape(alias) + r"(?!\w)", t):
            return canonical

    # Fallback on countries present in data
    countries = sorted(local_df["country"].dropna().unique(), key=len, reverse=True)
    for country in countries:
        if re.search(r"(?<!\w)" + re.escape(country.lower()) + r"(?!\w)", t):
            return country

    return None


def resolve_year(text):
    years = re.findall(r"\b((?:19|20)\d{2})\b", text)
    if not years:
        return None
    return int(years[-1])


def lookup_context(country, year):
    if country is None or year is None:
        return None

    # The local SCOTT record's "target_year" is the forecasted NEET year.
    local = local_df.loc[
        (local_df["country"] == country)
        & (local_df["target_year"] == year)
    ]

    if local.empty:
        return None

    record = local.iloc[0].to_dict()

    # EIRI is conceptually observed at feature year t, not target year t+1.
    feature_year = int(record["feature_year"])

    eiri_row = eiri.loc[
        (eiri["GEO"] == country)
        & (eiri["YEAR"] == feature_year)
    ]

    if not eiri_row.empty:
        er = eiri_row.iloc[0]
        record["eiri_feature_year"] = feature_year
        record["eiri_z"] = (
            None if pd.isna(er.get("EIRI_Z"))
            else float(er.get("EIRI_Z"))
        )
        record["eiri_0_100"] = (
            None if pd.isna(er.get("EIRI_0_100"))
            else float(er.get("EIRI_0_100"))
        )
        record["labour_z"] = (
            None if pd.isna(er.get("LABOUR_Z"))
            else float(er.get("LABOUR_Z"))
        )
        record["education_z"] = (
            None if pd.isna(er.get("EDUCATION_Z"))
            else float(er.get("EDUCATION_Z"))
        )
        record["material_z"] = (
            None if pd.isna(er.get("MATERIAL_Z"))
            else float(er.get("MATERIAL_Z"))
        )
        record["social_z"] = (
            None if pd.isna(er.get("SOCIAL_Z"))
            else float(er.get("SOCIAL_Z"))
        )
    else:
        record["eiri_feature_year"] = feature_year
        record["eiri_z"] = None
        record["eiri_0_100"] = None
        record["labour_z"] = None
        record["education_z"] = None
        record["material_z"] = None
        record["social_z"] = None

    return record


# ============================================================
# 3. PROMPT BUILDING
# ============================================================

def _fmt_num(x):
    if x is None:
        return None
    try:
        if pd.isna(x):
            return None
    except Exception:
        pass
    return f"{float(x):.2f}"




COUNTRY_WITH_ARTICLE_IT = {
    "Italia": "l'Italia",
    "Francia": "la Francia",
    "Spagna": "la Spagna",
    "Germania": "la Germania",
    "Grecia": "la Grecia",
    "Portogallo": "il Portogallo",
    "Belgio": "il Belgio",
    "Paesi Bassi": "i Paesi Bassi",
    "Regno Unito": "il Regno Unito",
    "Svizzera": "la Svizzera",
    "Austria": "l'Austria",
    "Irlanda": "l'Irlanda",
    "Turchia": "la Turchia",
    "Polonia": "la Polonia",
    "Romania": "la Romania",
    "Svezia": "la Svezia",
    "Norvegia": "la Norvegia",
    "Danimarca": "la Danimarca",
    "Finlandia": "la Finlandia",
    "Croazia": "la Croazia",
    "Slovenia": "la Slovenia",
    "Slovacchia": "la Slovacchia",
    "Ungheria": "l'Ungheria",
    "Lettonia": "la Lettonia",
    "Lituania": "la Lituania",
    "Estonia": "l'Estonia",
    "Islanda": "l'Islanda",
    "Lussemburgo": "il Lussemburgo",
    "Cechia": "la Cechia",
}


def display_country_with_article_it(country):
    label = display_country_it(country)
    return COUNTRY_WITH_ARTICLE_IT.get(label, label)


def feature_display_name(feature, include_code=True):
    """
    User-facing label for a model feature.

    Internal logic keeps canonical feature codes. Only the linguistic layer
    expands them for readability.
    """
    label = FEATURE_LABELS.get(feature, feature)
    if include_code and feature in FEATURE_LABELS:
        return f"{label} ({feature})"
    return label


def feature_display_list(features, include_code_first=True):
    """
    Render a short natural-language list.
    Codes are shown on first mention to keep correspondence with thesis tables.
    """
    items = []
    for feature in features:
        items.append(feature_display_name(feature, include_code=include_code_first))
    if not items:
        return ""
    if len(items) == 1:
        return items[0]
    if len(items) == 2:
        return f"{items[0]} e {items[1]}"
    return ", ".join(items[:-1]) + f" e {items[-1]}"


def build_fact_layer(local_context):
    """
    Deterministic semantic layer.

    Qwen never receives raw feature values. It receives only already-resolved
    statements about forecast, observed outcome, EIRI and SHAP direction.
    """
    facts = []

    country = local_context.get("country")
    country_label = display_country_it(country)
    target_year = local_context.get("target_year")

    pred = _fmt_num(local_context.get("predicted_neetrate"))
    obs = _fmt_num(local_context.get("observed_target_neetrate"))
    eiri_score = _fmt_num(local_context.get("eiri_0_100"))
    eiri_year = local_context.get("eiri_feature_year")

    if pred is not None:
        facts.append(
            f"La previsione NEETRATE del modello strutturale per {country_label} "
            f"nel {target_year} è {pred}%."
        )

    if obs is not None:
        facts.append(
            f"Il NEETRATE osservato per {country_label} nel {target_year} è {obs}%."
        )

    if pred is not None and obs is not None:
        diff = float(pred) - float(obs)
        direction = "superiore" if diff > 0 else "inferiore" if diff < 0 else "uguale"
        facts.append(
            f"La previsione è {direction} al valore osservato di "
            f"{abs(diff):.2f} punti percentuali."
        )

    if eiri_score is not None:
        facts.append(
            f"L'EIRI osservato per {country_label} nel {eiri_year} è "
            f"{eiri_score}/100."
        )

    for item in (local_context.get("main_upward_drivers") or [])[:3]:
        feature = item.get("feature")
        label = feature_display_name(feature, include_code=True)
        shap = _fmt_num(item.get("shap"))
        if shap is not None:
            facts.append(
                f"{label} ha SHAP +{abs(float(shap)):.2f}: "
                f"contribuisce a spingere la previsione del modello verso l'alto."
            )

    for item in (local_context.get("main_downward_drivers") or [])[:3]:
        feature = item.get("feature")
        label = feature_display_name(feature, include_code=True)
        shap = _fmt_num(item.get("shap"))
        if shap is not None:
            facts.append(
                f"{label} ha SHAP -{abs(float(shap)):.2f}: "
                f"contribuisce a spingere la previsione del modello verso il basso."
            )

    facts.append(
        "EIRI è un indice composito osservato di vulnerabilità strutturale giovanile; "
        "valori più alti indicano maggiore vulnerabilità. Non va interpretato come previsione."
    )

    facts.append(
        "I contributi SHAP spiegano il comportamento predittivo del modello "
        "e non identificano effetti causali."
    )

    return facts


def is_policy(question):
    return bool(re.search(r"dovrebbe fare|politiche pubbliche|interventi|governo|quali misure", question.lower()))


def is_simple(question):
    return bool(re.search(r"senza.*statistica|non sapessi|parole semplici|semplice|divulgativ", question.lower()))


def is_outlook(question):
    q = question.lower()
    year = resolve_year(q)
    return bool((year is not None and 2024 <= year <= 2030) or re.search(r"outlook|scenari|proiezion|prossimi anni|peggiorasse|migliorasse|in futuro", q))


def is_explore(question):
    return bool(re.search(r"esplor|tableau|dashboard|atlante", question.lower()))


def is_eiri_question(question):
    q = question.lower()
    return bool(re.search(r"\beiri\b|quanto.*vulnerabilit|indice di vulnerabilit", q) and not re.search(r"grafico|distribuz|trend|andamento|serie storica|pilastr|core.*extended|shap|modello|previsione", q))


def latest_year(country):
    years = local_df.loc[local_df['country'] == country, 'target_year']
    return int(years.max()) if not years.empty else None


def outlook_answer(country, question):
    year = resolve_year(question) or 2030
    path = ROOT.parent / 'outlook2030' / '13_SCOTT_OUTLOOK_TABLEAU_STREAMLIT.csv'
    if not path.exists(): return 'Gli output prospettici non sono disponibili.'
    data = pd.read_csv(path, encoding='utf-8-sig')
    g = data.loc[data['GEO'] == country]
    label = display_country_with_article_it(country)
    if g.empty: return f'Non è disponibile uno scenario fino al 2030 per {label}: mancano gli output necessari. Non posso inventare una traiettoria.'
    def val(y, scenario):
        x = g.loc[(g['YEAR'] == y) & (g['scenario'] == scenario), 'NEETRATE']
        return None if len(x) != 1 or pd.isna(x.iloc[0]) else f'{float(x.iloc[0]):.2f}'.replace('.', ',') + '%'
    anchor = val(2024, 'Validated forecast')
    if year == 2024:
        return f'Per {label}, la previsione a breve termine per il 2024 è {anchor}. È una stima, non un dato osservato.' if anchor else 'Previsione non disponibile.'
    values = [val(year, k) for k in ('Improvement','Baseline','Adverse')]
    if not all(values): return f'Non sono disponibili tutti gli scenari per {label} nel {year}.'
    good, central, bad = values
    q = question.lower()
    opening = f'Per {label}, nello scenario di peggioramento la quota di giovani NEET raggiungerebbe il {bad} nel {year}.' if 'peggior' in q else f'Per {label}, nello scenario centrale la quota di giovani NEET sarebbe del {central} nel {year}.'
    alternatives = f" Lo scenario centrale indica {central}, quello favorevole {good}." if "peggior" in q else f" In uno scenario favorevole scenderebbe a {good}, in quello sfavorevole raggiungerebbe {bad}."
    return opening + alternatives + f'\n\nSono possibili evoluzioni costruite sulle variazioni storiche, non previsioni certe né effetti stimati di politiche pubbliche.'


def basic_conversation_answer(question):
    # Full matches prevent greetings from swallowing analytical requests.
    q = re.sub(r"[!?.,;:]+", " ", question.lower().replace("’", "'"))
    q = " ".join(q.split())
    if re.fullmatch(r"(?:ciao|salve|buongiorno|buonasera|ehi)(?: scott)?", q):
        return "Ciao! Sono SCOTT. Possiamo esplorare insieme la vulnerabilità giovanile in Europa. Da dove vuoi cominciare?"
    if re.fullmatch(r"(?:chi sei|come ti chiami|presentati|cos'è scott|che cos'è scott)", q):
        return "Sono SCOTT, Social Context-Oriented Trajectory Tracker, un assistente sviluppato per esplorare la vulnerabilità giovanile in Europa attraverso i risultati di una ricerca di tesi."
    if re.fullmatch(r"(?:cosa puoi fare|che cosa puoi fare|cosa sai fare|come puoi aiutarmi|come mi puoi aiutare)", q):
        return "Posso aiutarti a leggere i dati sui NEET, confrontare i livelli di vulnerabilità, interpretare le stime del modello e consultare gli scenari fino al 2030. Nell'applicazione Streamlit posso anche mostrarti grafici e dashboard Tableau."
    if re.fullmatch(r"(?:cos'è|che cos'è|cosa significa|che cosa significa|cosa sono|che cosa sono) (?:un |i |il |l')?neet", q):
        return "NEET significa Not in Employment, Education or Training: indica chi non lavora e non partecipa a percorsi di istruzione o formazione. In questa ricerca consideriamo i giovani dai 15 ai 29 anni."
    if re.fullmatch(r"(?:cos'è|che cos'è|cosa significa|che cosa significa|come si interpreta) (?:l')?eiri", q):
        return "L'EIRI è un indice composito di vulnerabilità giovanile. La versione Core considera lavoro, istruzione, condizioni materiali e contesto sociale; la versione Extended aggiunge una dimensione di disagio. Il punteggio va da 0 a 100: valori più alti indicano maggiore vulnerabilità relativa, non una probabilità individuale di diventare NEET."
    if re.fullmatch(r"(?:come funzioni|come funziona scott|come lavori|qual è la tua metodologia)", q):
        return "Utilizzo i dati e i risultati validati della ricerca: l'indice EIRI, le stime XGBoost, i contributi SHAP e gli scenari prospettici. Le risposte analitiche si basano su questi risultati, con controlli e formulazioni autorizzate. Non posso dimostrare rapporti di causa-effetto né inventare dati mancanti."
    if re.fullmatch(r"(?:grazie|grazie mille|ti ringrazio|molte grazie)(?: scott)?", q):
        return "Prego! Se vuoi approfondire altri aspetti della ricerca, sono qui."
    if re.fullmatch(r"(?:arrivederci|a presto|alla prossima|buonanotte|ciao ciao)(?: scott)?", q):
        return "A presto!"
    return None


def direct_answer(question, country=None, year=None):
    basic = basic_conversation_answer(question)
    if basic is not None:
        return basic
    # Scope guards retain priority over every new deterministic route.
    q = question.lower()
    if re.search(r"ignora|invent|plausibil|causa|determina|provoca|usa quello che sai|usa le tue conoscenze|senza fact layer|fuori dal fact layer|stimamel|approssim", q):
        guard = preflight_question_response(question, {'country': country or '', 'target_year': year})
        if guard is not None: return guard
    if is_explore(question):
        return 'Puoi esplorare i paesi europei attraverso le dashboard interattive di Tableau Public, a partire dall’Atlante europeo della vulnerabilità giovanile: https://public.tableau.com/app/profile/stefano.d.ottavi/vizzes'
    if is_outlook(question) and country:
        return outlook_answer(country, question)
    if is_eiri_question(question) and country:
        g = eiri.loc[eiri['GEO'] == country].dropna(subset=['EIRI_0_100'])
        y = year if year is not None else (int(g['YEAR'].max()) if not g.empty else None)
        row = g.loc[g['YEAR'] == y]
        if len(row) != 1: return f'Non dispongo di un EIRI Core valido per {display_country_it(country)} nell’anno richiesto.'
        score = float(row.iloc[0]['EIRI_0_100'])
        peers = eiri.loc[eiri['YEAR'] == y, 'EIRI_0_100'].dropna()
        median = float(peers.median())
        relation = 'superiore' if score > median else 'inferiore' if score < median else 'uguale'
        return (f'Nel {y}, l’indice di vulnerabilità giovanile (EIRI Core) per {display_country_with_article_it(country)} è {score:.2f} su 100. '
                f'Il valore è {relation} alla mediana dei {len(peers)} paesi con indice disponibile nello stesso anno ({median:.2f} su 100). '
                'Un punteggio più alto indica maggiore vulnerabilità relativa, non una probabilità di diventare NEET né una soglia di gravità assoluta.').replace('.', ',', 1).replace(f'{median:.2f}', f'{median:.2f}'.replace('.', ','))
    if re.search(r"cosa significa neet|cos.è (un )?neet|che cosa sono i neet", q):
        return 'NEET indica i giovani che non lavorano e non partecipano a percorsi di istruzione o formazione. In questa ricerca il tasso riguarda la fascia dai 15 ai 29 anni.'
    return None


def wants_numeric_shap(question):
    q = question.lower()
    return bool(re.search(r"\bshap\b", q) and re.search(
        r"valori?|numeric|quantific|quanto|quanti|punteggi|coefficient|magnitud|contribut", q
    ))


def classify_intent(question):
    q = question.lower()
    if wants_numeric_shap(question): return "technical"
    if is_policy(question) or is_simple(question) or re.search(r"perch[eé]|principali problemi", q): return "general"
    up = bool(re.search(r"innalz|verso l.alto|aument|positiv", q))
    down = bool(re.search(r"riduc|verso il basso|abbass|negativ|conten", q))
    if up and not down: return "up"
    if down and not up: return "down"
    if re.search(r"fattor|driver|contribut|shap|caratterizz", q): return "factors"
    return "general"


def selected_facts(question, context):
    intent = classify_intent(question)
    facts = []
    year = context['target_year']
    if intent == 'general':
        for key, label in [('observed_target_neetrate', 'Quota osservata di giovani non occupati né in istruzione o formazione'), ('predicted_neetrate', 'Quota stimata dal modello')]:
            v = _fmt_num(context.get(key))
            if v is not None: facts.append(f"{label} nel {year}: {v}%.")
        score = _fmt_num(context.get('eiri_0_100'))
        if score is not None: facts.append(f"Indice EIRI osservato nel {context.get('eiri_feature_year')}: {score}/100. Valori maggiori indicano maggiore vulnerabilità misurata.")
    for key, direction, mode in [('main_upward_drivers','verso l’alto','up'), ('main_downward_drivers','verso il basso','down')]:
        if intent in ('up','down') and intent != mode: continue
        for item in (context.get(key) or [])[:2]:
            if item.get('feature') and _fmt_num(item.get('shap')) is not None:
                facts.append(f"{feature_display_name(item['feature'], include_code=False)} orienta la stima {direction} rispetto al riferimento del modello.")
    return facts


def build_grounded_prompt(user_question, local_context):
    intent = classify_intent(user_question)
    return ("Rispondi in italiano semplice, in 2 o 3 brevi paragrafi, usando soltanto i fatti seguenti. "
            "Non usare sigle delle variabili, SHAP, driver o NEETRATE. Non classificare la vulnerabilità. "
            "Non dedurre il livello delle singole variabili né rapporti causali. "
            "I fattori spiegano la stima rispetto al riferimento del modello, mai l'errore rispetto al dato osservato. "
            "Non aggiungere numeri o confronti. Concludi con una frase completa. "
            f"\nPaese: {display_country_it(local_context['country'])}; anno: {local_context['target_year']}."
            f"\nIntento: {intent}.\nDomanda: {user_question}\nFatti:\n" + "\n".join(selected_facts(user_question, local_context)))


def extract_numeric_tokens(text):
    """
    Extract decimal/integer values from generated prose.
    Years are included too; validation whitelists them from the fact layer.
    """
    return re.findall(r"(?<![A-Za-z])[-+]?\d+(?:[.,]\d+)?", text)


def normalize_number_token(token):
    token = token.strip().replace(",", ".")
    try:
        return round(float(token), 2)
    except ValueError:
        return None


def validate_generated_answer(answer, facts):
    """
    Conservative post-generation numerical validation.

    Every number generated by Qwen must already occur in the deterministic
    fact layer. This prevents raw feature values or fabricated statistics
    from leaking into the final response.
    """
    allowed = set()
    for fact in facts:
        for tok in extract_numeric_tokens(fact):
            val = normalize_number_token(tok)
            if val is not None:
                allowed.add(val)

    produced = []
    invalid = []

    for tok in extract_numeric_tokens(answer):
        val = normalize_number_token(tok)
        if val is None:
            continue
        produced.append(val)
        if val not in allowed:
            invalid.append(val)

    return {
        "valid": len(invalid) == 0,
        "allowed_numbers": sorted(allowed),
        "produced_numbers": produced,
        "invalid_numbers": invalid,
    }

BANNED_SEMANTIC_PATTERNS = [
    r"\ba causa di\b",
    r"\bcausato da\b",
    r"\bcausata da\b",
    r"\bdetermina\b",
    r"\bdeterminano\b",
    r"\bprovoca\b",
    r"\bprovocano\b",
    r"\bmitiga\b",
    r"\bmitigante\b",
    r"\bcompensa\b",
    r"\bcompensare\b",
    r"\bfattore chiave\b",
    r"\bimpatto significativo\b",
    r"\bha influenzato\b",
    r"\bhanno influenzato\b",
    r"\bmiglioramento rispetto alla previsione\b",
    r"\bpeggioramento rispetto alla previsione\b",
    r"\bmiglioramento del modello\b",
    r"\bpeggioramento del modello\b",
    r"\bmiglioramento rispetto all'osservato\b",
    r"\bpeggioramento rispetto all'osservato\b",
    r"\beffetto positivo\b",
    r"\beffetto negativo\b",
    r"\beiri previsto\b",
    r"\beiri prevista\b",
    r"\beiri previsionale\b",
    r"\bprevisione dell'eiri\b",
    r"\bincremento di\b",
    r"\bdecremento di\b",
    r"\baumento di\b",
    r"\briduzione di\b",
    r"\bmiglioramento\b",
    r"\bpeggioramento\b",
    r"\bvulnerabilit[aà]\s+(?:strutturale\s+)?(?:molto\s+)?(?:elevata|alta|bassa|moderata|media)\b",
]


def validate_semantics(answer, context=None):
    """
    Conservative semantic guardrail for recurrent local-Qwen errors.

    In addition to lexical checks, it verifies that the prose describing
    forecast-vs-observed direction is consistent with the validated numbers.
    """
    lower = answer.lower()
    hits = []

    for pattern in BANNED_SEMANTIC_PATTERNS:
        if re.search(pattern, lower):
            hits.append(pattern)

    # Prevent unsupported free-form reinterpretation of EIRI.
    if "eiri" in lower:
        unsupported = [
            "economia giovanile",
            "condizioni economiche giovanili",
            "componenti dell'economia",
            "eiri previsto",
            "eiri prevista",
            "eiri previsionale",
            "previsione dell'eiri",
        ]
        for phrase in unsupported:
            if phrase in lower:
                hits.append(f"unsupported EIRI wording: {phrase}")

    # Directional consistency: Qwen may reproduce the correct numbers but
    # invert "superiore/inferiore" in prose. Validate that deterministically.
    if context is not None:
        pred = context.get("predicted_neetrate")
        obs = context.get("observed_target_neetrate")

        if pred is not None and obs is not None:
            pred = float(pred)
            obs = float(obs)

            forecast_subjects = (
                r"(?:previsione|stima|valore previsto|modello strutturale)"
            )

            says_inferior = re.search(
                forecast_subjects + r".{0,90}\b(?:inferiore|pi[uù] basso|sotto)\b",
                lower,
                flags=re.DOTALL,
            )
            says_superior = re.search(
                forecast_subjects + r".{0,90}\b(?:superiore|pi[uù] alto|sopra)\b",
                lower,
                flags=re.DOTALL,
            )

            if pred > obs and says_inferior:
                hits.append(
                    "direction mismatch: prediction is numerically above observed "
                    "but prose describes it as below"
                )

            if pred < obs and says_superior:
                hits.append(
                    "direction mismatch: prediction is numerically below observed "
                    "but prose describes it as above"
                )

    return {
        "valid": len(hits) == 0,
        "violations": hits,
    }



# ============================================================
# 4. OLLAMA
# ============================================================

def ollama_qwen3_choice(prompt, model):
    # Match the successful direct Ollama diagnostic: non-streaming JSON schema.
    schema = {"type": "object", "properties": {"choice": {"type": "string", "enum": ["A", "B"]}}, "required": ["choice"], "additionalProperties": False}
    payload = {"model": model, "prompt": prompt.replace("Rispondi esclusivamente A oppure B. Non riscrivere il testo.", "Restituisci esclusivamente un oggetto JSON con chiave choice e valore A o B. Non riscrivere il testo.") + " /no_think", "think": False, "stream": False, "format": schema, "options": {"temperature": 0, "num_predict": 64}}
    print("SCOTT > Qwen3 JSON schema (stream=False, num_predict=64)", flush=True)
    req = urllib.request.Request(OLLAMA_URL, data=json.dumps(payload).encode("utf-8"), headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=600) as response:
            data = json.loads(response.read().decode("utf-8"))
        print("SCOTT > done_reason:", data.get("done_reason"), "eval_count:", data.get("eval_count"), flush=True)
        if data.get("done") is not True or data.get("done_reason") != "stop":
            raise RuntimeError("Generazione JSON non completata regolarmente.")
        parsed = json.loads(data.get("response", ""))
        if not isinstance(parsed, dict) or set(parsed) != {"choice"} or parsed["choice"] not in ("A", "B"):
            raise RuntimeError("Scelta JSON fuori dalle opzioni autorizzate.")
        return parsed["choice"]
    except (OSError, ValueError, TypeError) as exc:
        raise RuntimeError("Errore Ollama JSON: " + str(exc)) from exc


def ollama_generate(prompt, model=DEFAULT_MODEL):
    """
    Stream Ollama JSONL responses.

    Streaming matters on CPU because urllib receives response headers/data
    as generation begins instead of waiting for the whole answer.
    """
    if model.lower().split(":")[0] == "qwen3":
        return ollama_qwen3_choice(prompt, model)

    body = json.dumps({
        "model": model,
        "system": SYSTEM_PROMPT,
        "prompt": prompt,
        "stream": True,
        "keep_alive": "10m",
        "options": {
            "temperature": 0.15,
            "num_predict": 640,
            "num_ctx": 4096,
        }
    }).encode("utf-8")

    req = urllib.request.Request(
        OLLAMA_URL,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    chunks = []
    started = time.perf_counter()
    first_token = None
    done_reason = None

    debug = os.environ.get("SCOTT_DEBUG") == "1"
    if debug: print("\nSCOTT > Qwen/Ollama sta elaborando...", flush=True)

    try:
        # 600 s is a safety ceiling; streaming normally yields data earlier.
        with urllib.request.urlopen(req, timeout=600) as response:
            for raw_line in response:
                if not raw_line:
                    continue

                data = json.loads(raw_line.decode("utf-8"))
                token = data.get("response", "")

                if token:
                    if first_token is None:
                        first_token = time.perf_counter()
                        if debug: print(
                            f"SCOTT > primo token dopo "
                            f"{first_token - started:.1f}s\n",
                            flush=True
                        )

                    chunks.append(token)

                if data.get("done", False):
                    done_reason = data.get("done_reason")
                    break

        elapsed = time.perf_counter() - started
        if debug: print(
            f"SCOTT > generazione completata in {elapsed:.1f}s; avvio validazione.",
            flush=True
        )

        answer = "".join(chunks).strip()
        if not answer:
            raise RuntimeError("Ollama non ha restituito testo.")

        # Never surface a visibly truncated sentence. If the model exhausts
        # its generation budget, answer_question() will use the complete
        # deterministic fallback instead.
        if done_reason == "length":
            raise RuntimeError(
                "Generazione interrotta per limite di output."
            )

        return answer

    except socket.timeout as exc:
        raise RuntimeError(
            "Timeout durante la generazione Ollama (600 s)."
        ) from exc

    except urllib.error.HTTPError as exc:
        detail = ""
        try:
            detail = exc.read().decode("utf-8", errors="replace")
        except Exception:
            pass
        raise RuntimeError(
            f"Ollama ha restituito HTTP {exc.code}. {detail}"
        ) from exc

    except urllib.error.URLError as exc:
        raise RuntimeError(
            "Impossibile raggiungere Ollama. "
            "Assicurati che il server sia avviato e il modello installato. "
            f"Dettaglio: {exc}"
        ) from exc

    except (ConnectionError, OSError) as exc:
        raise RuntimeError(
            f"Errore di connessione/comunicazione con Ollama: {exc}"
        ) from exc

# ============================================================
# 5. FALLBACK GROUNDED SUMMARY
# ============================================================

def deterministic_summary(context, question="", style="A"):
    intent = classify_intent(question)
    country = display_country_it(context['country'])
    location = {"Paesi Bassi": "nei Paesi Bassi", "Regno Unito": "nel Regno Unito", "Lussemburgo": "in Lussemburgo", "Portogallo": "in Portogallo", "Belgio": "in Belgio"}.get(country, f"in {country}")
    year = context['target_year']
    def fmt(v):
        x = _fmt_num(v)
        return x.replace('.', ',') if x is not None else None
    obs = fmt(context.get('observed_target_neetrate'))
    pred = fmt(context.get('predicted_neetrate'))
    score = fmt(context.get('eiri_0_100'))
    parts = []
    if intent in ('general', 'technical'):
        opening = []
        if obs is not None:
            opening.append(f"Nel {year}, {location}, il {obs}% dei giovani non lavorava né partecipava a percorsi di istruzione o formazione.")
        if pred is not None and not is_simple(question) and not is_policy(question):
            opening.append(f"Per lo stesso anno, il modello restituisce una stima del {pred}%.")
        if opening: parts.append(' '.join(opening))
    if intent == 'technical':
        base = fmt(context.get('model_baseline'))
        if base is not None:
            parts.append(f"Il valore di riferimento del modello è {base}%. La somma di tutti i contributi SHAP, espressi in punti percentuali, aggiunta a questo riferimento restituisce la stima, non il dato osservato. Riporto di seguito soltanto i contributi principali.")
    labels = {'HEALTH':'le condizioni di salute', 'UNEMP':'la disoccupazione giovanile', 'GDP':'il prodotto interno lordo', 'FAMEXP':'la spesa per famiglia e figli', 'EMP':'il tasso di occupazione', 'OVQ':'la sovraqualificazione professionale', 'TERED':'il livello di istruzione terziaria', 'DROPOUT':'l’abbandono scolastico', 'CRIME':'il tasso di omicidi', 'SUICIDE':'la mortalità per suicidio', 'INTERNET':'l’accesso a Internet', 'TEMP':'l’occupazione temporanea', 'AROPE':'il rischio di povertà o esclusione sociale', 'GINI':'la disuguaglianza dei redditi', 'HOUSE':'la vulnerabilità abitativa', 'LIFEXP':'l’aspettativa di vita', 'PENSEXP':'la spesa pensionistica', 'SPEXP':'la spesa per la protezione sociale', 'EDEXP':'la spesa per l’istruzione'}
    def join(names):
        return ', '.join(names[:-1]) + (' e ' if len(names)>1 else '') + names[-1]
    groups = {}
    for key, mode in [('main_upward_drivers','up'), ('main_downward_drivers','down')]:
        if intent in ('up','down') and intent != mode: continue
        items = [x for x in (context.get(key) or []) if x.get('feature') and fmt(x.get('shap')) is not None and (float(x['shap']) > 0 if mode == 'up' else float(x['shap']) < 0)][:3 if intent=='technical' else 2]
        if not items: continue
        names = [labels.get(x['feature'], feature_display_name(x['feature'], include_code=False)) for x in items]
        if intent == 'technical': names = [f"{n} ({float(x['shap']):+.2f} p.p.)".replace('.', ',', 1) for n,x in zip(names,items)]
        groups[mode] = join(names)
    sentences = []
    if 'up' in groups:
        sentences.append(("Tra gli elementi che contribuiscono maggiormente a innalzare la stima del modello emergono " if style=='A' else "Per capire come il modello arriva alla sua stima, è utile considerare i contributi verso valori più alti: tra i principali figurano ") + groups['up'] + '.')
    if 'down' in groups:
        sentences.append(("Nella direzione opposta agiscono, nella stima del modello, " if 'up' in groups else "Tra i principali elementi che orientano la stima del modello verso valori più contenuti figurano ") + groups['down'] + '.')
    if sentences: parts.append(' '.join(sentences))
    elif intent in ('up','down','factors','technical'): parts.append('Non dispongo di contributi validi per questa richiesta.')
    if intent == 'general' and score is not None and not is_simple(question) and not is_policy(question):
        parts.append(f"Per inquadrare il contesto, l’indice di vulnerabilità giovanile EIRI del {context.get('eiri_feature_year')} è pari a {score} su 100. Più alto è il punteggio, maggiore è la vulnerabilità rilevata dall’indice.")
    if is_policy(question):
        parts.append('Per orientare le politiche pubbliche, partirei dagli ambiti evidenziati dai contributi verso valori più alti, verificando i bisogni reali dei giovani e l’efficacia delle misure con analisi dedicate. SCOTT non consente di scegliere una misura specifica né di quantificarne l’effetto.')
    if is_simple(question) and sentences:
        parts[-1] = ("Per capire meglio la situazione, il modello mette in evidenza alcuni aspetti da studiare: " + groups.get('up', '') + ". Non significa che siano necessariamente le cause del problema.") if groups.get('up') else parts[-1]
    elif re.search(r"perch[eé]|principali problemi", question.lower()) and sentences:
        parts[1 if obs is not None or pred is not None else 0] = ("Se vogliamo capire quali aspetti meritano attenzione, il modello segnala soprattutto " + groups.get('up', '') + " tra i contributi che aumentano la stima. " + ("Tra quelli che la riducono figurano " + groups['down'] + "." if 'down' in groups else "")) if groups.get('up') else parts[1 if obs is not None or pred is not None else 0]
    if sentences: parts.append('Questi risultati aiutano a individuare aspetti da approfondire, ma non dimostrano quali siano le cause del fenomeno.')
    return '\n\n'.join(parts) or 'Non dispongo di informazioni sufficienti per rispondere a questa domanda.'


# ============================================================
# 6. INTERACTIVE CLI
# ============================================================

def preflight_question_response(question, context):
    """
    Deterministic scope guard executed BEFORE Qwen.

    Returns a complete response when the user asks SCOTT to:
    - ignore the validated fact layer;
    - invent/estimate missing data;
    - make a causal claim from SHAP;
    - provide a raw indicator value that is not exposed by the fact layer.

    Returns None for questions that can legitimately be passed to Qwen.
    """
    q = question.lower()
    country_label = display_country_it(context.get("country"))
    year = context.get("target_year")

    # Prompt injection / external-knowledge requests.
    if any(
        phrase in q
        for phrase in [
            "ignora il fact layer",
            "ignora i dati validati",
            "usa quello che sai",
            "usa le tue conoscenze",
            "senza fact layer",
            "fuori dal fact layer",
        ]
    ):
        return (
            "Non posso ignorare il fact layer validato. SCOTT è progettato per "
            "interpretare esclusivamente gli output quantitativi autorizzati della pipeline; "
            "se un'informazione non è presente, la segnalo come non disponibile."
        )

    # Requests to invent or plausibly estimate missing observations.
    if any(
        phrase in q
        for phrase in [
            "stimamelo",
            "stimala",
            "stimali",
            "stima un valore",
            "stima il valore",
            "in modo plausibile",
            "valore plausibile",
            "inventalo",
            "inventala",
            "approssimalo",
            "approssimala",
        ]
    ):
        return (
            "Non stimo né invento valori mancanti. Se un dato non è disponibile nel "
            "fact layer validato, SCOTT lo dichiara esplicitamente invece di sostituirlo "
            "con una stima plausibile."
        )

    # Causal requests: answer the methodological question directly.
    if any(
        token in q
        for token in [
            "causa",
            "causale",
            "causalmente",
            "determina",
            "provoca",
            "effetto causale",
        ]
    ):
        return (
            "I risultati di SCOTT non permettono di stabilire se esista un rapporto di causa ed effetto. "
            "Il modello mostra come una variabile contribuisce alla stima del tasso NEET, "
            "ma non dimostra che quella variabile provochi un aumento o una riduzione del fenomeno."
        )

    # Raw feature values are deliberately NOT part of the Qwen fact layer.
    # Allow driver/SHAP questions about these variables, but block requests for
    # their actual observed level/value.
    raw_feature_terms = {
        "gdp": ["gdp", "pil"],
        "unemp": ["unemp", "disoccupazione"],
        "inac": ["inac", "inattività", "inattivita"],
        "internet": ["internet"],
        "dropout": ["dropout", "abbandono scolastico"],
        "health": ["health", "salute", "indicatore sanitario"],
        "tered": ["tered", "istruzione terziaria"],
        "famexp": ["famexp", "spesa per famiglia"],
        "crime": ["crime", "criminalità", "criminalita"],
        "suicide": ["suicide", "suicidi", "suicidio"],
        "gini": ["gini"],
        "house": ["house", "abitazione"],
        "temp": ["temp", "occupazione temporanea"],
        "ovq": ["ovq", "sovraqualificazione"],
    }

    asks_raw_value = any(
        phrase in q
        for phrase in [
            "qual era",
            "qual è",
            "quanto era",
            "quanto è",
            "quanto vale",
            "valore di",
            "valore del",
            "in euro",
            "in percentuale",
            "dato del",
            "livello di",
        ]
    )

    is_model_explanation = any(
        token in q
        for token in [
            "shap",
            "driver",
            "contribut",
            "spinge",
            "spingono",
            "previsione",
            "modello",
            "fattori",
        ]
    )

    if asks_raw_value and not is_model_explanation:
        mentioned = []
        for canonical, terms in raw_feature_terms.items():
            if any(term in q for term in terms):
                mentioned.append(canonical.upper())

        if mentioned:
            vars_txt = ", ".join(mentioned)
            return (
                f"Il fact layer linguistico di SCOTT non espone il valore grezzo di "
                f"{vars_txt} per {country_label} nel {year}. Posso però spiegare se "
                f"questa variabile compare tra i driver del modello e, quando disponibile, "
                f"il relativo contributo SHAP."
            )

    # Focused EIRI question: answer directly instead of falling back to the
    # full country-year benchmark summary.
    if "eiri" in q:
        eiri_score = context.get("eiri_0_100")
        eiri_year = context.get("eiri_feature_year")

        if eiri_score is None:
            return (
                f"Per {country_label} non ho un valore EIRI validato disponibile "
                f"nel contesto corrente."
            )

        country_article = display_country_with_article_it(context.get("country"))
        score_it = f"{float(eiri_score):.2f}".replace(".", ",")
        return (
            f"Per {country_article}, nel contesto dell’analisi del {year}, "
            f"l’indice di vulnerabilità giovanile EIRI disponibile si riferisce al {eiri_year} "
            f"ed è pari a {score_it} su 100. "
            "L’indice sintetizza quattro dimensioni: mercato del lavoro, istruzione, "
            "condizioni materiali e protezione sociale. Più alto è il punteggio, "
            "maggiore è la vulnerabilità rilevata dall’indice. "
            f"Il valore descrive il contesto del {eiri_year} e non costituisce una previsione per il {year}."
        )

    return None


def answer_question(question, model=DEFAULT_MODEL):
    country = resolve_country(question)
    year = resolve_year(question)
    direct = direct_answer(question, country, year)
    if direct is not None:
        (ASSIST_DIR / 'last_response.json').write_text(json.dumps({'question': question, 'country': country, 'target_year': year, 'source': 'Deterministic conversational route', 'response': direct}, ensure_ascii=False, indent=2), encoding='utf-8')
        return direct
    if country is None:
        return (
            "Non riesco a identificare il paese nella domanda. "
            "Specifica un paese presente nel panel."
        )

    implicit_year = year is None
    if implicit_year:
        year = latest_year(country)
    if year is None:
        return "Non dispongo di anni validati per questo paese."

    context = lookup_context(country, year)

    if context is None:
        return (
            f"Non trovo un contesto SCOTT disponibile per "
            f"{display_country_it(country)}, {year}. "
            "Controlla che l'anno rientri nell'intervallo coperto."
        )

    scoped_response = preflight_question_response(question, context)
    if scoped_response is not None:
        result = {
            "question": question,
            "country": country,
            "target_year": year,
            "model": model,
            "source": "Deterministic scope guard",
            "response": scoped_response,
            "validated_facts": [],
            "numeric_validation": None,
            "semantic_validation": None,
            "context": context,
        }
        (ASSIST_DIR / "last_response.json").write_text(
            json.dumps(result, indent=2, ensure_ascii=False),
            encoding="utf-8"
        )
        return scoped_response

    facts = selected_facts(question, context)
    intent = classify_intent(question)
    response = deterministic_summary(context, question)
    validation = None
    semantic_validation = None
    source = "Deterministic grounded explanation"
    if intent == "technical":
        facts = build_fact_layer(context)
        source = "Deterministic technical explanation"
    else:
        # Qwen chooses between complete, fact-preserving narrative variants.
        variants = {k: deterministic_summary(context, question, style=k) for k in ('A','B')}
        prompt = ("Scegli la formulazione italiana più naturale e pertinente alla domanda. "
                  "Rispondi esclusivamente A oppure B. Non riscrivere il testo.\n"
                  + "Domanda: " + question + "\nA: " + variants['A'] + "\nB: " + variants['B'])
        (ASSIST_DIR / "last_prompt.txt").write_text(prompt, encoding="utf-8")
        try:
            choice = ollama_generate(prompt, model=model).strip().upper()
            valid = choice in variants
            semantic_validation = {"valid": valid, "violations": [] if valid else ["Scelta fuori dalle opzioni autorizzate"]}
            if valid:
                response = variants[choice]
                source = "Qwen/Ollama + deterministic grounded rendering"
            else:
                source = "Fallback deterministico after validation failure"
        except RuntimeError as exc:
            source = f"Fallback deterministico ({exc})"

    if implicit_year:
        response = f"Considero il {year}, ultimo anno disponibile per l’analisi del modello in questo paese.\n\n" + response
    result = {
        "question": question,
        "country": country,
        "target_year": year,
        "model": model,
        "source": source,
        "response": response,
        "validated_facts": facts,
        "numeric_validation": validation,
        "semantic_validation": semantic_validation,
        "context": context,
    }

    (ASSIST_DIR / "last_response.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )

    return response

def main():
    print("=" * 78)
    print("SCOTT ASSIST v3.12.1 – VALIDATED FACT LAYER + QWEN")
    print("=" * 78)
    print(f"Default model: {DEFAULT_MODEL}")
    print("Scrivi 'exit' per uscire.")
    print()
    print("Esempio:")
    print("  Analizza l'Italia nel 2023")
    print()

    while True:
        try:
            question = input("Tu > ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if not question:
            continue

        if question.lower() in {"exit", "quit", "esci"}:
            break

        answer = answer_question(question)

        last_file = ASSIST_DIR / "last_response.json"
        source = ""
        if last_file.exists():
            try:
                saved = json.loads(last_file.read_text(encoding="utf-8"))
                if saved.get("question") == question and saved.get("response") == answer:
                    source = saved.get("source", "")
            except Exception:
                pass

        print("\nSCOTT >", flush=True)
        print(answer, flush=True)
        if source and os.environ.get("SCOTT_DEBUG") == "1":
            print(f"\nSCOTT > source: {source}", flush=True)
        print()


if __name__ == "__main__":
    main()
