"""
SCOTT Mini App — v6 Chat-first UI
=================================
Frontend Streamlit per il prototipo di tesi SCOTT.

Principi della v6
-----------------
- Chat come interfaccia principale.
- Nessuna modifica a modelli, EIRI, XGBoost, SHAP, fact layer,
  validatori o backend Qwen/Ollama.
- I grafici locali sono costruiti deterministicamente da output validati.
- Tableau resta il livello di visual analytics avanzato e può essere
  richiamato contestualmente dalla chat.

Struttura attesa (coerente con l'attuale SCOTT_UI)
--------------------------------------------------
SCOTT_UI/
├── app/
│   ├── scott_app_v6_chat.py
│   ├── scott_logo.png
│   └── ...
├── scripts/
│   ├── 11_scott_qwen_v3_12_1.py
│   └── scott/
│       ├── explain/
│       └── assist/
├── forecast2030/
├── outlook2030/
├── data/
├── outputs/
├── models/
└── explain/
"""

from pathlib import Path
import base64
import html
import importlib.util
import json
import re
import uuid
from datetime import datetime

import altair as alt
import pandas as pd
import streamlit as st
from PIL import Image


# ============================================================
# 0. PAGE CONFIG / PATHS
# ============================================================

APP_DIR = Path(__file__).resolve().parent
ROOT = APP_DIR.parent

LOGO_FILE = APP_DIR / "scott_logo.png"
USER_AVATAR_FILE = APP_DIR / "user_avatar.png"  # optional
AUDIO_FILE = APP_DIR / "scott_theme.mp3"
BACKEND_FILE = ROOT / "scripts" / "11_scott_qwen_v3_12_1.py"

FORECAST2030_DIR = ROOT / "forecast2030"
OUTLOOK2030_DIR = ROOT / "outlook2030"

OUTLOOK_FILE = OUTLOOK2030_DIR / "13_SCOTT_OUTLOOK_TABLEAU_STREAMLIT.csv"
SHORT_TERM_FILE = OUTLOOK2030_DIR / "13_short_term_forecast_2024.csv"
SUMMARY_2030_FILE = OUTLOOK2030_DIR / "13_SCOTT_2030_SCENARIO_SUMMARY.csv"

# ------------------------------------------------------------------
# TABLEAU PUBLIC — WHITELISTED DASHBOARDS
# ------------------------------------------------------------------
# Qwen non sceglie URL Tableau: il router deterministico può richiamare
# esclusivamente queste cinque dashboard pubblicate.

TABLEAU_PROFILE_URL = "https://public.tableau.com/app/profile/stefano.d.ottavi/vizzes"
TABLEAU_URL = TABLEAU_PROFILE_URL

TABLEAU_VIEWS = {
    "atlante": {
        "title": "Atlante europeo della vulnerabilità giovanile",
        "embed_url": "https://public.tableau.com/views/Dash_1_17954607596890/DASH_01_ATLANTE_EUROPEO",
        "public_url": "https://public.tableau.com/app/profile/stefano.d.ottavi/viz/Dash_1_17954607596890/DASH_01_ATLANTE_EUROPEO",
        "native_width": 1392,
        "native_height": 891,
    },
    "anatomia": {
        "title": "Anatomia NEET: differenze di genere e cittadinanza",
        "embed_url": "https://public.tableau.com/views/Dash_2_17967453728170/DASH_02_ANATOMIA_NEET",
        "public_url": "https://public.tableau.com/app/profile/stefano.d.ottavi/viz/Dash_2_17967453728170/DASH_02_ANATOMIA_NEET",
        "native_width": 1380,
        "native_height": 883,
    },
    "contesto": {
        "title": "Contesto socioeconomico europeo",
        "embed_url": "https://public.tableau.com/views/Dash_3_17954590500800/Dashboard1",
        "public_url": "https://public.tableau.com/app/profile/stefano.d.ottavi/viz/Dash_3_17954590500800/Dashboard1",
        "native_width": 1384,
        "native_height": 873,
    },
    "architettura": {
        "title": "Architettura dell’indice",
        "embed_url": "https://public.tableau.com/views/Dash_4_17954596045430/Dashboard1",
        "public_url": "https://public.tableau.com/app/profile/stefano.d.ottavi/viz/Dash_4_17954596045430/Dashboard1",
        "native_width": 1385,
        "native_height": 783,
    },
    "dna": {
        "title": "Vulnerabilità DNA",
        "embed_url": "https://public.tableau.com/views/Dash_5_17974619812660/Dashboard1",
        "public_url": "https://public.tableau.com/app/profile/stefano.d.ottavi/viz/Dash_5_17974619812660/Dashboard1",
        "native_width": 884,
        "native_height": 606,
    },
}

TABLEAU_VIEW_URLS = {
    key: meta["embed_url"]
    for key, meta in TABLEAU_VIEWS.items()
}

SCOTT_PAGE_ICON = Image.open(LOGO_FILE) if LOGO_FILE.exists() else None

st.set_page_config(
    page_title="S.C.O.T.T. · Youth Vulnerability Intelligence.",
    page_icon=SCOTT_PAGE_ICON,
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# 1. VISUAL CONSTANTS / CSS
# ============================================================

BG = "#494A7A"
SURFACE = "#3D3E68"
SURFACE_2 = "#35365D"
SURFACE_3 = "#2F3054"
TEXT = "#F8F8F8"
TEXT_MUTED = "#C9CAE3"
CYAN = "#35C8E6"
CYAN_SOFT = "#71DDF0"
CORAL = "#E48663"
CORAL_SOFT = "#F1A184"
CREAM = "#FFE0A6"
GREEN = "#69E0AE"

st.markdown(
    f"""
    <style>
    :root {{
        --scott-bg: {BG};
        --scott-surface: {SURFACE};
        --scott-surface-2: {SURFACE_2};
        --scott-surface-3: {SURFACE_3};
        --scott-text: {TEXT};
        --scott-muted: {TEXT_MUTED};
        --scott-cyan: {CYAN};
        --scott-cyan-soft: {CYAN_SOFT};
        --scott-coral: {CORAL};
        --scott-cream: {CREAM};
        --scott-green: {GREEN};
    }}

    .stApp {{
        background:
            linear-gradient(rgba(255,255,255,.014) 1px, transparent 1px),
            linear-gradient(90deg, rgba(255,255,255,.014) 1px, transparent 1px),
            radial-gradient(circle at 70% 0%, rgba(113,221,240,.055), transparent 30rem),
            var(--scott-bg);
        background-size: 24px 24px, 24px 24px, auto, auto;
        color: var(--scott-text);
    }}

    .block-container {{
        max-width: 980px;
        padding-top: 1.2rem;
        padding-bottom: 2rem;
    }}

    html, body, [class*="css"] {{
        font-family: Inter, ui-sans-serif, -apple-system, BlinkMacSystemFont,
                     "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    }}

    #MainMenu {{visibility:hidden;}}
    footer {{visibility:hidden;}}
    header[data-testid="stHeader"] {{background:transparent;}}

    section[data-testid="stSidebar"] {{
        background: linear-gradient(180deg, rgba(35,36,68,.98), rgba(42,43,77,.98));
        border-right: 1px solid rgba(255,255,255,.08);
    }}

    section[data-testid="stSidebar"] label {{
        color: var(--scott-muted) !important;
        font-size: .75rem !important;
        font-weight: 750 !important;
        letter-spacing: .07em;
        text-transform: uppercase;
    }}

    section[data-testid="stSidebar"] [data-baseweb="select"] > div {{
        background: rgba(255,255,255,.04);
        border-color: rgba(255,255,255,.15);
        border-radius: 11px;
        color: var(--scott-text);
        min-height: 43px;
    }}

    .side-brand {{
        font-family: "Courier New", ui-monospace, monospace;
        color: white;
        font-size: 1.12rem;
        font-weight: 900;
        letter-spacing: .18em;
        margin-bottom: .25rem;
    }}

    .side-sub {{
        color: var(--scott-muted);
        font-size: .73rem;
        line-height: 1.45;
        margin-bottom: 1.1rem;
    }}

    .side-status {{
        margin-top: 1rem;
        padding: .7rem .75rem;
        border: 1px solid rgba(255,255,255,.09);
        border-radius: 11px;
        background: rgba(255,255,255,.025);
        color: var(--scott-muted);
        font-size: .73rem;
        line-height: 1.5;
    }}

    .side-status strong {{color: var(--scott-green);}}

    .scott-hero {{
        text-align: center;
        margin: 0 auto 1rem;
    }}

    .scott-logo {{
        width: 72px;
        max-width: 20vw;
        image-rendering: pixelated;
        image-rendering: crisp-edges;
        display: block;
        margin: 0 auto .15rem;
        filter: drop-shadow(0 8px 18px rgba(18,18,45,.20));
    }}

    .scott-wordmark {{
        display: inline-block;
        font-family: "Courier New", ui-monospace, monospace;
        font-size: clamp(2rem, 4.8vw, 3.2rem);
        font-weight: 900;
        line-height: 1;
        letter-spacing: .13em;
        margin-left: .13em;
        color: #fff;
        -webkit-text-stroke: 1.5px var(--scott-cyan);
        text-shadow: 3px 3px 0 rgba(30,125,191,.55);
    }}

    .scott-tagline {{
        margin-top: .55rem;
        color: var(--scott-cyan-soft);
        font-size: .74rem;
        font-weight: 800;
        letter-spacing: .19em;
        text-transform: uppercase;
    }}

    .scott-intro {{
        max-width: 700px;
        margin: .65rem auto 0;
        color: var(--scott-muted);
        font-size: .76rem;
        line-height: 1.55;
    }}

    .context-strip {{
        display:flex;
        justify-content:center;
        gap:.45rem;
        flex-wrap:wrap;
        margin:.65rem 0 1rem;
    }}

    .context-chip {{
        border:1px solid rgba(255,255,255,.10);
        background:rgba(31,32,65,.30);
        border-radius:999px;
        padding:.30rem .58rem;
        font-size:.64rem;
        font-weight:800;
        letter-spacing:.05em;
        text-transform:uppercase;
        color:var(--scott-muted);
    }}
    .context-chip.ok {{color:var(--scott-green);}}
    .context-chip.ai {{color:var(--scott-cyan-soft);}}
    .context-chip.case {{color:var(--scott-cream);}}

    /* One unified conversation panel: messages + composer live together. */
    [data-testid="stVerticalBlockBorderWrapper"] {{
        background:
            linear-gradient(180deg, rgba(35,36,68,.54), rgba(45,46,82,.46)) !important;
        border: 1px solid rgba(255,255,255,.11) !important;
        border-radius: 22px !important;
        box-shadow: 0 14px 34px rgba(17,18,43,.14);
        overflow: visible !important;
    }}

    [data-testid="stVerticalBlockBorderWrapper"] > div {{
        padding: .82rem .92rem .78rem !important;
    }}

    /* SCOTT keeps Streamlit's native chat message, aligned left. */
    [data-testid="stChatMessage"] {{
        background: transparent !important;
        border: 0 !important;
        padding: .24rem 0 !important;
        margin-bottom: .34rem !important;
        overflow: visible !important;
        max-height: none !important;
        box-shadow: none !important;
    }}

    [data-testid="stChatMessage"] > div,
    [data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] {{
        max-height: none !important;
        overflow: visible !important;
    }}

    [data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] {{
        background: rgba(255,255,255,.045) !important;
        border: 1px solid rgba(255,255,255,.065) !important;
        border-radius: 16px 16px 16px 5px !important;
        padding: .62rem .82rem !important;
        width: fit-content !important;
        max-width: 100% !important;
        box-sizing: border-box !important;
        overflow-wrap: anywhere;
    }}

    [data-testid="stChatMessage"] p {{
        line-height: 1.54;
        margin-bottom: .40rem;
    }}

    /* User bubble is custom HTML, so right alignment is reliable. */
    .user-message-row {{
        width: 100%;
        display: flex;
        justify-content: flex-end;
        align-items: flex-end;
        gap: .55rem;
        margin: .22rem 0 .52rem;
        box-sizing: border-box;
    }}

    .user-message-bubble {{
        max-width: 72%;
        width: fit-content;
        padding: .60rem .82rem;
        color: var(--scott-text);
        background: rgba(113,221,240,.105);
        border: 1px solid rgba(113,221,240,.16);
        border-radius: 16px 16px 5px 16px;
        font-size: .94rem;
        line-height: 1.52;
        overflow-wrap: anywhere;
    }}

    .user-message-avatar {{
        width: 32px;
        height: 32px;
        flex: 0 0 32px;
        border-radius: 9px;
        overflow: hidden;
        display: flex;
        align-items: center;
        justify-content: center;
        background: transparent;
        border: 0;
        box-shadow: none;
        font-size: 1rem;
    }}

    .user-message-avatar img {{
        width: 100%;
        height: 100%;
        object-fit: cover;
        display: block;
    }}

    /* Composer: one visual surface and one outline. */
    [data-testid="stForm"] {{
        border: 0 !important;
        padding: 0 !important;
        margin: .52rem 0 0 !important;
        width: 100% !important;
        box-sizing: border-box;
        background: transparent !important;
    }}

    [data-testid="stForm"] > div {{
        gap: .42rem !important;
    }}

    [data-testid="stTextInput"] {{
        margin: 0 !important;
    }}

    [data-testid="stTextInput"] div[data-baseweb="input"] {{
        min-height: 43px !important;
        background: rgba(69,70,118,.72) !important;
        border: 1.7px solid rgba(113,221,240,.58) !important;
        border-radius: 15px !important;
        box-shadow: none !important;
        overflow: hidden !important;
    }}

    [data-testid="stTextInput"] div[data-baseweb="input"]:focus-within {{
        border-color: rgba(113,221,240,.88) !important;
        box-shadow: 0 0 0 2px rgba(113,221,240,.08) !important;
    }}

    [data-testid="stTextInput"] div[data-baseweb="base-input"],
    [data-testid="stTextInput"] div[data-baseweb="base-input"] > div {{
        background: transparent !important;
        border: 0 !important;
        box-shadow: none !important;
    }}

    [data-testid="stTextInput"] input {{
        color: var(--scott-text) !important;
        background: transparent !important;
        border: 0 !important;
        outline: 0 !important;
        box-shadow: none !important;
        caret-color: var(--scott-cyan-soft) !important;
        font-size: .90rem !important;
    }}

    [data-testid="stTextInput"] input::placeholder {{
        color: rgba(235,236,248,.72) !important;
        opacity: 1 !important;
    }}

    [data-testid="stFormSubmitButton"] button {{
        min-height: 43px !important;
        height: 43px !important;
        width: 100% !important;
        padding: 0 !important;
        border-radius: 13px !important;
        border: 1.7px solid rgba(113,221,240,.58) !important;
        background: rgba(69,70,118,.72) !important;
        color: var(--scott-text) !important;
        font-size: 1.08rem !important;
        box-shadow: none !important;
    }}

    [data-testid="stFormSubmitButton"] button:hover {{
        border-color: rgba(113,221,240,.88) !important;
        color: var(--scott-cyan-soft) !important;
        background: rgba(76,77,126,.84) !important;
    }}

    .scott-typing-row {{
        display: flex;
        align-items: center;
        gap: .55rem;
        margin: .18rem 0 .45rem;
        min-height: 34px;
    }}

    .scott-typing-avatar {{
        width: 32px;
        height: 32px;
        flex: 0 0 32px;
        border-radius: 9px;
        overflow: hidden;
        display: flex;
        align-items: center;
        justify-content: center;
    }}

    .scott-typing-avatar img {{
        width: 100%;
        height: 100%;
        object-fit: cover;
        display: block;
    }}

    .scott-typing {{
        display: inline-flex;
        align-items: center;
        gap: .48rem;
        color: var(--scott-muted);
        font-size: .76rem;
        padding: .10rem .05rem;
    }}

    .scott-typing-dots {{
        display: inline-flex;
        align-items: center;
        gap: .26rem;
    }}

    .scott-typing-dots span {{
        width: 6px;
        height: 6px;
        display: block;
        border-radius: 999px;
        background: var(--scott-cyan-soft);
        animation: scottTyping 1.15s infinite ease-in-out;
        opacity: .35;
    }}

    .scott-typing-dots span:nth-child(2) {{ animation-delay: .16s; }}
    .scott-typing-dots span:nth-child(3) {{ animation-delay: .32s; }}

    @keyframes scottTyping {{
        0%, 60%, 100% {{
            transform: translateY(0);
            opacity: .30;
        }}
        30% {{
            transform: translateY(-4px);
            opacity: 1;
        }}
    }}

    .visual-caption {{
        margin:.45rem 0 .2rem;
        color:var(--scott-muted);
        font-size:.70rem;
        line-height:1.45;
    }}

    .tableau-card {{
        margin-top:1.2rem;
        padding:1rem 1.05rem;
        border:1px solid rgba(255,255,255,.10);
        border-radius:15px;
        background:rgba(35,36,68,.36);
    }}
    .tableau-title {{
        color:var(--scott-text);
        font-weight:800;
        font-size:.9rem;
        margin-bottom:.25rem;
    }}
    .tableau-text {{
        color:var(--scott-muted);
        font-size:.74rem;
        line-height:1.5;
    }}

    .scott-footer {{
        margin-top:1.25rem;
        padding-top:.85rem;
        border-top:1px solid rgba(255,255,255,.08);
        color:var(--scott-muted);
        font-size:.64rem;
        text-align:center;
        letter-spacing:.03em;
    }}

    .stButton > button {{
        border-radius:10px;
        border:1px solid rgba(255,255,255,.12);
        background:rgba(255,255,255,.035);
        color:var(--scott-text);
    }}
    .stButton > button:hover {{border-color:var(--scott-cyan); color:var(--scott-cyan-soft);}}

    /* Tableau links: same visual language as SCOTT. */
    .tableau-link-wrap {{
        margin-top: .65rem;
    }}

    .tableau-link-button {{
        display: flex;
        align-items: center;
        justify-content: center;
        width: 100%;
        min-height: 43px;
        padding: .62rem .85rem;
        box-sizing: border-box;
        border-radius: 13px;
        border: 1.4px solid rgba(113,221,240,.42);
        background: rgba(69,70,118,.74);
        color: var(--scott-text) !important;
        text-decoration: none !important;
        font-size: .80rem;
        font-weight: 700;
        line-height: 1.25;
        text-align: center;
        transition: .16s ease;
    }}

    .tableau-link-button:hover {{
        border-color: rgba(113,221,240,.88);
        background: rgba(76,77,126,.92);
        color: var(--scott-cyan-soft) !important;
        box-shadow: 0 0 0 2px rgba(113,221,240,.06);
    }}

    .sidebar-tableau-link {{
        margin-top: 1rem;
        padding-top: .85rem;
        border-top: 1px solid rgba(255,255,255,.08);
        position: sticky;
        bottom: .8rem;
        z-index: 3;
    }}

    [data-testid="stExpander"] {{
        background:rgba(35,36,68,.27);
        border:1px solid rgba(255,255,255,.08);
        border-radius:11px;
    }}

    @media (max-width: 760px) {{
        .block-container {{padding-left:.85rem; padding-right:.85rem;}}
        .scott-wordmark {{-webkit-text-stroke-width:1px;}}
    }}
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# 2. BACKEND — UNCHANGED
# ============================================================

if not BACKEND_FILE.exists():
    st.error(
        "Backend SCOTT non trovato.\n\n"
        f"Atteso in: {BACKEND_FILE}"
    )
    st.stop()


@st.cache_resource
def load_backend():
    spec = importlib.util.spec_from_file_location("scott_backend", BACKEND_FILE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


backend = load_backend()

# ============================================================
# 2B. PERSISTENT CONVERSATION HISTORY
# ============================================================

ASSIST_DIR_UI = Path(getattr(backend, "ASSIST_DIR", ROOT / "assist"))
ASSIST_DIR_UI.mkdir(parents=True, exist_ok=True)
HISTORY_FILE = ASSIST_DIR_UI / "conversation_history.json"


def load_conversation_history():
    if not HISTORY_FILE.exists():
        return []
    try:
        data = json.loads(HISTORY_FILE.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except Exception:
        return []


def save_conversation_history(history):
    tmp = HISTORY_FILE.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(history, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    tmp.replace(HISTORY_FILE)


def conversation_title(messages):
    for message in messages:
        if message.get("role") == "user" and message.get("content"):
            title = " ".join(str(message["content"]).split())
            return title[:58] + ("…" if len(title) > 58 else "")
    return "Conversazione SCOTT"


def persist_current_conversation():
    messages = st.session_state.get("scott_messages", [])
    if not messages:
        return

    conversation_id = st.session_state.get("scott_conversation_id")
    if not conversation_id:
        conversation_id = uuid.uuid4().hex
        st.session_state.scott_conversation_id = conversation_id

    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    record = {
        "id": conversation_id,
        "title": conversation_title(messages),
        "updated_at": now,
        "country": st.session_state.get("scott_active_country"),
        "year": st.session_state.get("scott_active_year"),
        "messages": messages,
    }

    history = load_conversation_history()
    history = [x for x in history if x.get("id") != conversation_id]
    history.insert(0, record)
    save_conversation_history(history[:50])


def load_conversation_from_history(conversation_id):
    for record in load_conversation_history():
        if record.get("id") == conversation_id:
            st.session_state.scott_conversation_id = conversation_id
            st.session_state.scott_messages = record.get("messages", [])
            st.session_state.scott_active_country = record.get("country")
            st.session_state.scott_active_year = record.get("year")
            return True
    return False


def start_new_conversation():
    persist_current_conversation()
    st.session_state.scott_conversation_id = uuid.uuid4().hex
    st.session_state.scott_messages = []
    st.session_state.scott_active_country = None
    st.session_state.scott_active_year = None


def clear_conversation_history():
    """Clear the persisted chat archive without closing the conversation on screen."""
    save_conversation_history([])
    st.session_state.scott_conversation_id = uuid.uuid4().hex


def display_country(country):
    """User-facing country label; internal lookups keep canonical English names."""
    formatter = getattr(backend, "display_country_it", None)
    if callable(formatter):
        return formatter(country)
    return country


def display_country_with_article(country):
    label = display_country(country)
    articles = {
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
    return articles.get(label, label)


# ============================================================
# 3. LOAD VALIDATED OUTPUTS
# ============================================================

@st.cache_data
def load_outlook_data():
    data = {
        "outlook": None,
        "short_term": None,
        "summary_2030": None,
    }

    if OUTLOOK_FILE.exists():
        data["outlook"] = pd.read_csv(OUTLOOK_FILE, encoding="utf-8-sig")
    if SHORT_TERM_FILE.exists():
        data["short_term"] = pd.read_csv(SHORT_TERM_FILE, encoding="utf-8-sig")
    if SUMMARY_2030_FILE.exists():
        data["summary_2030"] = pd.read_csv(SUMMARY_2030_FILE, encoding="utf-8-sig")

    return data


forecast_data = load_outlook_data()

cases = backend.local_df.copy()
countries = sorted(cases["country"].dropna().unique().tolist())

if not countries:
    st.error("Nessun caso SCOTT disponibile.")
    st.stop()


# ============================================================
# 4. GENERIC HELPERS
# ============================================================

def image_to_data_uri(path: Path):
    if not path.exists():
        return None
    mime = {
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".webp": "image/webp",
    }.get(path.suffix.lower())
    if not mime:
        return None
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{encoded}"


def render_user_message(content):
    """Render a deterministic right-aligned user bubble."""
    safe_content = html.escape(str(content)).replace("\n", "<br>")

    if USER_AVATAR_FILE.exists():
        avatar_uri = image_to_data_uri(USER_AVATAR_FILE)
        avatar_html = (
            f'<img src="{avatar_uri}" alt="User avatar">'
            if avatar_uri else "👤"
        )
    else:
        avatar_html = "👤"

    st.markdown(
        f"""
        <div class="user-message-row">
            <div class="user-message-bubble">{safe_content}</div>
            <div class="user-message-avatar">{avatar_html}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_typing_indicator():
    """Render only a compact typing row; no second Streamlit chat box."""
    logo_uri = image_to_data_uri(LOGO_FILE) if LOGO_FILE.exists() else None
    avatar_html = (
        f'<img src="{logo_uri}" alt="SCOTT">'
        if logo_uri else ""
    )

    st.markdown(
        f"""
        <div class="scott-typing-row">
            <div class="scott-typing-avatar">{avatar_html}</div>
            <div class="scott-typing">
                <span>Sto pensando...</span>
                <span class="scott-typing-dots">
                    <span></span><span></span><span></span>
                </span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def safe_float(value):
    try:
        if value is None or pd.isna(value):
            return None
        return float(value)
    except Exception:
        return None


def render_header():
    logo_uri = image_to_data_uri(LOGO_FILE) if LOGO_FILE.exists() else None
    logo_html = (
        f'<img class="scott-logo" src="{logo_uri}" alt="SCOTT logo">'
        if logo_uri else ""
    )
    st.markdown(
        f"""
        <div class="scott-hero">
            {logo_html}
            <div class="scott-wordmark">SCOTT</div>
            <div class="scott-tagline">Social Context-Oriented Trajectory Tracker</div>
            <div class="scott-intro">
                Una lente d'ingrandimento sulla vulnerabilità giovanile in Europa attraverso Open Data, modelli predittivi e intelligenza artificiale.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def read_last_response_audit():
    # Usa la directory realmente configurata dal backend; fallback alla root UI.
    assist_dir = Path(getattr(backend, "ASSIST_DIR", ROOT / "assist"))
    response_file = assist_dir / "last_response.json"

    audit = {
        "source": "n.d.",
        "numeric_validation": None,
        "semantic_validation": None,
    }

    if not response_file.exists():
        return audit

    try:
        result = json.loads(response_file.read_text(encoding="utf-8"))
        audit["source"] = result.get("source", "n.d.")
        audit["numeric_validation"] = result.get("numeric_validation")
        audit["semantic_validation"] = result.get("semantic_validation")
    except Exception:
        pass

    return audit


def render_background_audio(audio_path: Path):
    if not audio_path.exists():
        return
    encoded = base64.b64encode(audio_path.read_bytes()).decode("ascii")
    audio_html = (
        '<audio autoplay loop style="display:none">'
        f'<source src="data:audio/mpeg;base64,{encoded}" type="audio/mpeg">'
        '</audio>'
    )
    st.markdown(audio_html, unsafe_allow_html=True)


def latest_year_for_country(country):
    if not country:
        return None
    years = (
        cases.loc[cases["country"] == country, "target_year"]
        .dropna()
        .astype(int)
        .tolist()
    )
    return max(years) if years else None


def resolve_effective_case(prompt, fallback_country=None, fallback_year=None):
    """Use explicit years, reuse active case for follow-ups, otherwise latest validated year."""
    explicit_country = None

    try:
        explicit_country = backend.resolve_country(prompt)
    except Exception:
        pass

    explicit_years = re.findall(r"\b((?:19|20)\d{2})\b", prompt)
    explicit_year = int(explicit_years[-1]) if explicit_years else None

    country = explicit_country or fallback_country
    year = explicit_year

    if year is None:
        if explicit_country is None:
            # Normal conversational follow-up: reuse current case.
            year = fallback_year
        elif explicit_country == fallback_country and fallback_year is not None:
            # User names the same country again: preserve active year.
            year = fallback_year
        else:
            # New country: use latest validated model year.
            year = latest_year_for_country(country)

    return country, (int(year) if year is not None else None)


def prompt_explicit_country(prompt):
    try:
        return backend.resolve_country(prompt)
    except Exception:
        return None


def prompt_explicit_year(prompt):
    years = re.findall(r"\b((?:19|20)\d{2})\b", prompt)
    return int(years[-1]) if years else None


def build_backend_prompt(user_prompt, country, year):
    """Passa a Qwen il contesto con etichetta localizzata, mantenendo il canonical name nei lookup."""
    country_label = display_country(country)
    return (
        f"Contesto selezionato: {country_label}, anno target {year}. "
        f"Domanda utente: {user_prompt}"
    )


def lookup_context_safe(country, year):
    try:
        return backend.lookup_context(country, int(year))
    except Exception:
        return None


# ============================================================
# 5. DETERMINISTIC VISUAL ROUTER
# ============================================================

# SCOTT_SCOPE_MENU_V1
def scope_and_menu(prompt, messages):
    q = prompt.lower().strip()
    if re.search(r"\b(?:inventa\w*|fabbrica\w*|falsifica\w*)\b|ignora\s+(?:le istruzioni|i dati|il fact layer)", q):
        return "Non posso inventare dati o ignorare le informazioni validate della ricerca.", None
    if re.search(r"\b(?:giappone|japan|australia|cina|china|india|canada|brasile|brazil|stati uniti|usa|russia|messico|ucraina|bulgaria|cipro|malta)\b", q):
        return "Il paese richiesto non è incluso nell’EYVP. Non lo sostituisco con il paese della conversazione precedente.", None
    previous = messages[-2] if len(messages) >= 2 else {}
    pending = previous.get('audit', {}).get('source') == 'Deterministic Tableau menu'
    keys = list(TABLEAU_VIEWS)
    if pending:
        match = re.fullmatch(r"(?:dashboard\s*)?([1-5])[.!]?", q)
        if match:
            return None, keys[int(match.group(1))-1]
        if q in keys:
            return None, q
    if re.search(r"\b(?:tableau|dashboard)\b", q):
        if not re.search(r"\b(?:atlante|anatomia|contesto|architettura|dna|genere|cittadinanza|pilastri|core|extended|socioeconomico|mappa|ranking)\b", q):
            match = re.search(r"\bdashboard\s*([1-5])\b", q)
            if match:
                return None, keys[int(match.group(1))-1]
            return "Quale dashboard vuoi visualizzare?\n\n" + "\n".join(f"{i}. {TABLEAU_VIEWS[k]['title']}" for i,k in enumerate(keys,1)) + "\n\nRispondi con il numero o il nome della dashboard.", 'menu'
    if backend.basic_conversation_answer(prompt) is not None:
        return None, None
    if re.search(r"\b(?:capitale|meteo|ricetta|calcio|presidente|barzelletta)\b", q):
        return "Questa domanda esula dal dominio di SCOTT. Posso aiutarti con NEET, EIRI, SHAP, previsioni e dashboard della ricerca.", None
    country = backend.resolve_country(prompt)
    if country is None and re.search(r"\banalizza\s+(?:(?:il|lo|la|i|gli|le)\s+|l['’])?[^?]+\s+nel\s+(?:19|20)\d{2}\b", q):
        return "Non riconosco il paese richiesto tra quelli del panel. Specifica un paese incluso nell’EYVP.", None
    if not country and not re.search(r"\b(?:neet|eiri|shap|scott|fattor\w*|contribut\w*|stima\w*|modell\w*|vulnerabil\w*|previs\w*|scenar\w*|outlook|grafico|andamento|trend|distribuz\w*|confront\w*|esplor\w*|perch[eé]|approfond\w*|spieg\w*|semplic\w*|caus\w*|positiv\w*|negativ\w*|innalz\w*|riduc\w*|pilastri|indic\w*|mappa|ranking|classifica|dna|anatomia|atlante|contesto|architettura)\b|\b(?:19|20)\d{2}\b", q):
        return "Non riconosco una richiesta pertinente alla ricerca. Chiedimi di NEET, EIRI, SHAP, previsioni o dashboard.", None
    return None, None

def route_visual_request(prompt):
    """
    Router deterministico per grafici locali e dashboard Tableau.
    Qwen non sceglie mai URL o viste Tableau.
    """
    t = prompt.lower()
    if backend.is_outlook(prompt):
        return {"type": "local", "chart": "outlook"}
    if "esplor" in t and not any(k in t for k in ["dna", "anatomia", "architettura", "contesto socioeconomico"]):
        return {"type": "tableau", "view": "atlante"}

    visual_intent = any(
        k in t
        for k in [
            "tableau", "dashboard", "mostra", "mostrami", "visualizza",
            "visualizzazione", "grafico", "vista", "mappa", "heatmap",
            "classifica", "ranking", "confronta", "confronto", "profilo",
        ]
    )

    if (
        "vulnerabilità dna" in t
        or "vulnerabilita dna" in t
        or "confronto multidimensionale" in t
        or ("confront" in t and "pilastr" in t)
        or ("confront" in t and "paes" in t)
    ):
        return {"type": "tableau", "view": "dna"}

    if any(
        k in t
        for k in [
            "anatomia neet", "divario di genere", "differenza di genere",
            "differenze di genere", "gender gap", "cittadinanza",
            "nati all'estero", "nati all’estero", "nativi", "stranieri",
            "prevalenza femminile", "prevalenza maschile",
        ]
    ):
        return {"type": "tableau", "view": "anatomia"}

    if (
        "architettura dell'indice" in t
        or "architettura dell’indice" in t
        or "eiri core" in t
        or "eiri extended" in t
        or ("core" in t and "extended" in t)
        or "profilo multidimensionale" in t
        or (visual_intent and "pilastri" in t and "confront" not in t)
    ):
        return {"type": "tableau", "view": "architettura"}

    if any(k in t for k in ["atlante", "mappa", "map", "coroplet", "classifica", "ranking"]):
        return {"type": "tableau", "view": "atlante"}

    socioeconomic_terms = [
        "contesto socioeconomico", "profilo socioeconomico",
        "profili socioeconomici", "macrosezion", "heatmap", "z-score",
        "z score", "pil pro capite", "socioeconomico",
        "indicatori socioeconomici", "indicatore socioeconomico",
    ]
    if (
        any(k in t for k in socioeconomic_terms)
        or (
            visual_intent
            and any(
                k in t
                for k in [
                    "pil", "gdp", "disoccupazione", "unemp", "occupazione",
                    "internet", "povertà", "poverta", "gini",
                ]
            )
        )
    ):
        return {"type": "tableau", "view": "contesto"}

    if "tableau" in t or "dashboard" in t:
        return {"type": "tableau", "view": "atlante"}

    if any(k in t for k in ["shap", "driver", "fattor", "contribut", "spinge", "spingono"]):
        return {"type": "local", "chart": "shap"}

    if any(k in t for k in ["2030", "scenario", "outlook", "proiezion"]):
        return {"type": "local", "chart": "outlook"}

    if any(k in t for k in ["istogram", "histogram", "distribuz"]):
        if "eiri" in t:
            return {"type": "local", "chart": "eiri_distribution"}
        return {"type": "local", "chart": "neet_distribution"}

    if any(k in t for k in ["andamento", "trend", "evoluz", "serie storica", "nel tempo"]):
        if "eiri" in t:
            return {"type": "local", "chart": "eiri_trend"}
        return {"type": "local", "chart": "neet_trend"}

    if "eiri" in t and any(k in t for k in ["grafico", "mostra", "visual", "confront"]):
        return {"type": "local", "chart": "eiri_distribution"}

    if any(k in t for k in ["previs", "prediction", "predetto", "stima del modello"]):
        return {"type": "local", "chart": "observed_vs_model"}

    return {"type": "none"}


# ============================================================
# 6. LOCAL CHARTS — VALIDATED DATA ONLY
# ============================================================

def chart_base_config(chart):
    return (
        chart
        .configure_view(stroke=None, fill=SURFACE_3)
        .configure(background=SURFACE_3)
    )


def render_observed_vs_model(context):
    if not context:
        return

    obs = safe_float(context.get("observed_target_neetrate"))
    pred = safe_float(context.get("predicted_neetrate"))
    if obs is None and pred is None:
        return

    rows = []
    if obs is not None:
        rows.append({"series": "Observed", "value": obs})
    if pred is not None:
        rows.append({"series": "Structural XGBoost", "value": pred})

    df = pd.DataFrame(rows)
    chart = (
        alt.Chart(df)
        .mark_bar(cornerRadiusTopLeft=5, cornerRadiusTopRight=5)
        .encode(
            x=alt.X("series:N", title=None, axis=alt.Axis(labelColor=TEXT_MUTED, ticks=False, domain=False)),
            y=alt.Y("value:Q", title="NEET rate (%)", axis=alt.Axis(labelColor=TEXT_MUTED, titleColor=TEXT_MUTED, gridColor="#62658F", gridOpacity=.25, domain=False)),
            color=alt.Color("series:N", scale=alt.Scale(domain=["Observed", "Structural XGBoost"], range=[CYAN_SOFT, CORAL]), legend=None),
            tooltip=[alt.Tooltip("series:N"), alt.Tooltip("value:Q", format=".2f")],
        )
        .properties(height=250)
    )
    st.altair_chart(chart_base_config(chart), use_container_width=True)
    st.markdown('<div class="visual-caption">Observed outcome versus the structural XGBoost estimate. This is not a causal comparison.</div>', unsafe_allow_html=True)


def render_shap_chart(context):
    if not context:
        return

    rows = []
    for item in context.get("main_upward_drivers", []) or []:
        rows.append({"feature": item.get("feature"), "shap": safe_float(item.get("shap"))})
    for item in context.get("main_downward_drivers", []) or []:
        rows.append({"feature": item.get("feature"), "shap": safe_float(item.get("shap"))})

    df = pd.DataFrame(rows).dropna(subset=["shap"])
    if df.empty:
        return

    df["label"] = df["feature"].map(lambda x: backend.FEATURE_LABELS.get(x, x))
    df["direction"] = df["shap"].map(lambda x: "Upward" if x >= 0 else "Downward")
    df["abs_shap"] = df["shap"].abs()
    order = df.sort_values("abs_shap", ascending=False)["label"].tolist()

    zero = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color="#A8AAC9", opacity=.65).encode(x="x:Q")
    bars = (
        alt.Chart(df)
        .mark_bar(cornerRadiusEnd=5, size=18)
        .encode(
            x=alt.X("shap:Q", title="SHAP contribution", axis=alt.Axis(labelColor=TEXT_MUTED, titleColor=TEXT_MUTED, gridColor="#62658F", gridOpacity=.25, domain=False)),
            y=alt.Y("label:N", sort=order, title=None, axis=alt.Axis(labelColor=TEXT, ticks=False, domain=False, labelLimit=280)),
            color=alt.Color("direction:N", scale=alt.Scale(domain=["Upward", "Downward"], range=[CORAL, CYAN]), legend=None),
            tooltip=[alt.Tooltip("feature:N"), alt.Tooltip("label:N"), alt.Tooltip("shap:Q", format="+.4f")],
        )
    )
    chart = (zero + bars).properties(height=max(260, len(df) * 32))
    st.altair_chart(chart_base_config(chart), use_container_width=True)
    st.markdown('<div class="visual-caption">⚠ I valori SHAP spiegano come ciascuna variabile contribuisce alla previsione del modello strutturale; non indicano relazioni causali.</div>', unsafe_allow_html=True)


def render_neet_trend(country):
    g = cases.loc[cases["country"] == country].copy()
    if g.empty:
        return

    g["target_year"] = pd.to_numeric(g["target_year"], errors="coerce")
    g["observed_target_neetrate"] = pd.to_numeric(g["observed_target_neetrate"], errors="coerce")
    g = g.dropna(subset=["target_year", "observed_target_neetrate"]).sort_values("target_year")
    if g.empty:
        return

    chart = (
        alt.Chart(g)
        .mark_line(point=True, color=CYAN_SOFT, strokeWidth=2.4)
        .encode(
            x=alt.X("target_year:Q", title="Year", axis=alt.Axis(format="d", labelColor=TEXT_MUTED, titleColor=TEXT_MUTED, grid=False)),
            y=alt.Y("observed_target_neetrate:Q", title="Observed NEET rate (%)", axis=alt.Axis(labelColor=TEXT_MUTED, titleColor=TEXT_MUTED, gridColor="#62658F", gridOpacity=.25, domain=False)),
            tooltip=[alt.Tooltip("target_year:Q", format="d", title="Year"), alt.Tooltip("observed_target_neetrate:Q", format=".2f", title="NEET rate")],
        )
        .properties(height=300)
    )
    st.altair_chart(chart_base_config(chart), use_container_width=True)


def render_neet_distribution(year):
    g = cases.loc[cases["target_year"] == int(year), ["country", "observed_target_neetrate"]].copy()
    g["observed_target_neetrate"] = pd.to_numeric(g["observed_target_neetrate"], errors="coerce")
    g = g.dropna()
    if g.empty:
        return

    chart = (
        alt.Chart(g)
        .mark_bar(color=CYAN_SOFT, opacity=.9)
        .encode(
            x=alt.X("observed_target_neetrate:Q", bin=alt.Bin(maxbins=9), title="Observed NEET rate (%)", axis=alt.Axis(labelColor=TEXT_MUTED, titleColor=TEXT_MUTED)),
            y=alt.Y("count():Q", title="Countries", axis=alt.Axis(labelColor=TEXT_MUTED, titleColor=TEXT_MUTED, gridColor="#62658F", gridOpacity=.25, domain=False)),
            tooltip=[alt.Tooltip("count():Q", title="Countries")],
        )
        .properties(height=290)
    )
    st.altair_chart(chart_base_config(chart), use_container_width=True)
    st.markdown(f'<div class="visual-caption">Distribution across available countries for target year {int(year)}.</div>', unsafe_allow_html=True)


def get_eiri_df():
    eiri = getattr(backend, "eiri", None)
    if isinstance(eiri, pd.DataFrame):
        return eiri.copy()
    return None


def render_eiri_distribution(context=None, target_year=None):
    eiri = get_eiri_df()
    if eiri is None or "EIRI_0_100" not in eiri.columns:
        return

    if target_year is not None:
        display_year = int(target_year)
    else:
        display_year = int(pd.to_numeric(eiri["YEAR"], errors="coerce").dropna().max())
    g = eiri.loc[eiri["YEAR"] == display_year, ["GEO", "EIRI_0_100"]].copy()
    g["EIRI_0_100"] = pd.to_numeric(g["EIRI_0_100"], errors="coerce")
    g = g.dropna()
    if g.empty:
        return

    chart = (
        alt.Chart(g)
        .mark_bar(color=CREAM, opacity=.9)
        .encode(
            x=alt.X("EIRI_0_100:Q", bin=alt.Bin(maxbins=9), title="EIRI (0–100)", axis=alt.Axis(labelColor=TEXT_MUTED, titleColor=TEXT_MUTED)),
            y=alt.Y("count():Q", title="Paesi", axis=alt.Axis(labelColor=TEXT_MUTED, titleColor=TEXT_MUTED, gridColor="#62658F", gridOpacity=.25, domain=False)),
            tooltip=[alt.Tooltip("count():Q", title="Paesi")],
        )
        .properties(height=290)
    )
    st.altair_chart(chart_base_config(chart), use_container_width=True)
    st.markdown(f'<div class="visual-caption">Distribuzione europea dell’EIRI per l’anno {display_year}.</div>', unsafe_allow_html=True)


def render_eiri_trend(country):
    eiri = get_eiri_df()
    if eiri is None or "EIRI_0_100" not in eiri.columns:
        return

    g = eiri.loc[eiri["GEO"] == country, ["YEAR", "EIRI_0_100"]].copy()
    g["YEAR"] = pd.to_numeric(g["YEAR"], errors="coerce")
    g["EIRI_0_100"] = pd.to_numeric(g["EIRI_0_100"], errors="coerce")
    g = g.dropna().sort_values("YEAR")
    if g.empty:
        return

    chart = (
        alt.Chart(g)
        .mark_line(point=True, color=CREAM, strokeWidth=2.4)
        .encode(
            x=alt.X("YEAR:Q", title="Year", axis=alt.Axis(format="d", labelColor=TEXT_MUTED, titleColor=TEXT_MUTED, grid=False)),
            y=alt.Y("EIRI_0_100:Q", title="EIRI (0–100)", axis=alt.Axis(labelColor=TEXT_MUTED, titleColor=TEXT_MUTED, gridColor="#62658F", gridOpacity=.25, domain=False)),
            tooltip=[alt.Tooltip("YEAR:Q", format="d"), alt.Tooltip("EIRI_0_100:Q", format=".2f")],
        )
        .properties(height=300)
    )
    st.altair_chart(chart_base_config(chart), use_container_width=True)


def render_outlook(country):
    outlook = forecast_data.get("outlook")
    if outlook is None or outlook.empty:
        return

    g = outlook.loc[outlook["GEO"] == country].copy()
    if g.empty:
        return

    plot_rows = []
    observed = g.loc[g["scenario"] == "Observed", ["YEAR", "NEETRATE"]]
    for _, r in observed.iterrows():
        plot_rows.append({"YEAR": int(r["YEAR"]), "NEETRATE": float(r["NEETRATE"]), "Serie": "Osservato"})

    validated = g.loc[g["scenario"] == "Validated forecast", ["YEAR", "NEETRATE"]]
    for _, r in validated.iterrows():
        plot_rows.append({"YEAR": int(r["YEAR"]), "NEETRATE": float(r["NEETRATE"]), "Serie": "Previsione 2024"})

    anchor = float(validated["NEETRATE"].iloc[0]) if not validated.empty else None

    labels = {"Improvement": "Miglioramento", "Baseline": "Centrale", "Adverse": "Peggioramento"}
    for scenario in ["Improvement", "Baseline", "Adverse"]:
        sc = g.loc[g["scenario"] == scenario, ["YEAR", "NEETRATE"]]
        if sc.empty:
            continue
        if anchor is not None:
            plot_rows.append({"YEAR": 2024, "NEETRATE": anchor, "Serie": labels[scenario]})
        for _, r in sc.iterrows():
            plot_rows.append({"YEAR": int(r["YEAR"]), "NEETRATE": float(r["NEETRATE"]), "Serie": labels[scenario]})

    df = pd.DataFrame(plot_rows)
    if df.empty:
        return

    domain = ["Osservato", "Previsione 2024", "Miglioramento", "Centrale", "Peggioramento"]
    range_ = [TEXT, CYAN_SOFT, GREEN, CREAM, CORAL]

    chart = (
        alt.Chart(df)
        .mark_line(point=True, strokeWidth=2.2)
        .encode(
            x=alt.X("YEAR:Q", title="Anno", scale=alt.Scale(domain=[2023, 2030]), axis=alt.Axis(values=list(range(2023,2031)), format="d", grid=False, labelColor=TEXT_MUTED, titleColor=TEXT_MUTED)),
            y=alt.Y("NEETRATE:Q", title="Tasso NEET (%)", axis=alt.Axis(labelColor=TEXT_MUTED, titleColor=TEXT_MUTED, gridColor="#62658F", gridOpacity=.25, domain=False)),
            color=alt.Color("Serie:N", scale=alt.Scale(domain=domain, range=range_), legend=alt.Legend(title=None, labelColor=TEXT_MUTED, orient="bottom")),
            tooltip=[alt.Tooltip("Serie:N"), alt.Tooltip("YEAR:Q", format="d", title="Anno"), alt.Tooltip("NEETRATE:Q", format=".2f", title="Tasso NEET (%)")],
        )
        .properties(height=320)
    )
    st.altair_chart(chart_base_config(chart), use_container_width=True)
    st.markdown('<div class="visual-caption">Il 2024 rappresenta la previsione a breve termine validata; dal 2025 al 2030 sono riportati scenari costruiti sulle variazioni storiche, non previsioni puntuali.</div>', unsafe_allow_html=True)


def render_local_visual(spec, country, year, context):
    chart = (spec or {}).get("chart")
    if chart == "shap":
        render_shap_chart(context)
    elif chart == "outlook":
        render_outlook(country)
    elif chart == "neet_distribution":
        render_neet_distribution(year)
    elif chart == "eiri_distribution":
        render_eiri_distribution(context, year)
    elif chart == "neet_trend":
        render_neet_trend(country)
    elif chart == "eiri_trend":
        render_eiri_trend(country)
    elif chart == "observed_vs_model":
        render_observed_vs_model(context)


def deterministic_visual_answer(spec, country, year, context):
    """
    Risposte sintetiche calcolate esclusivamente da output validati.
    Serve per richieste che eccedono il fact layer country-year di Qwen
    (serie storiche, distribuzioni europee, Outlook 2030, Tableau).
    """
    visual_type = (spec or {}).get("type")
    chart = (spec or {}).get("chart")

    if visual_type == "tableau":
        view_key = (spec or {}).get("view")
        meta = TABLEAU_VIEWS.get(view_key, {})
        title = meta.get("title", "Tableau")
        return (
            f"Ti mostro **{title}**. La dashboard Tableau resta interattiva "
            "ed è ridimensionata automaticamente per entrare nella chat."
        )

    if chart == "neet_trend":
        g = cases.loc[cases["country"] == country, ["target_year", "observed_target_neetrate"]].copy()
        g["target_year"] = pd.to_numeric(g["target_year"], errors="coerce")
        g["observed_target_neetrate"] = pd.to_numeric(g["observed_target_neetrate"], errors="coerce")
        g = g.dropna().sort_values("target_year")
        if g.empty:
            return f"Non ho una serie NEET osservata disponibile per {display_country(country)}."
        first = g.iloc[0]
        last = g.iloc[-1]
        delta = float(last["observed_target_neetrate"] - first["observed_target_neetrate"])
        return (
            f"La serie osservata disponibile per {display_country(country)} va dal {int(first['target_year'])} "
            f"al {int(last['target_year'])}. Il NEET rate passa da "
            f"{float(first['observed_target_neetrate']):.2f}% a "
            f"{float(last['observed_target_neetrate']):.2f}% "
            f"({delta:+.2f} punti percentuali). Il grafico sotto usa esclusivamente valori osservati."
        )

    if chart == "neet_distribution":
        g = cases.loc[cases["target_year"] == int(year), ["country", "observed_target_neetrate"]].copy()
        g["observed_target_neetrate"] = pd.to_numeric(g["observed_target_neetrate"], errors="coerce")
        g = g.dropna()
        if g.empty:
            return f"Non ho una distribuzione NEET disponibile per il {int(year)}."
        median = float(g["observed_target_neetrate"].median())
        return (
            f"Nel {int(year)} la distribuzione mostrata comprende {len(g)} paesi con dato osservato. "
            f"La mediana del NEET rate nel campione disponibile è {median:.2f}%."
        )

    if chart == "eiri_distribution":
        eiri = get_eiri_df()
        if eiri is None or "EIRI_0_100" not in eiri.columns:
            return "Non ho dati EIRI sufficienti per costruire questa distribuzione."
        if year is not None:
            display_year = int(year)
        else:
            display_year = int(pd.to_numeric(eiri["YEAR"], errors="coerce").dropna().max())
        g = eiri.loc[eiri["YEAR"] == display_year, ["GEO", "EIRI_0_100"]].copy()
        g["EIRI_0_100"] = pd.to_numeric(g["EIRI_0_100"], errors="coerce")
        g = g.dropna()
        if g.empty:
            return f"Non ho una distribuzione EIRI disponibile per il {display_year}."
        median = float(g["EIRI_0_100"].median())
        country_scores = g.loc[g["GEO"] == country, "EIRI_0_100"]
        score = float(country_scores.iloc[0]) if len(country_scores) == 1 else None
        score_txt = f" Il valore di {display_country(country)} è {score:.2f}/100." if country and score is not None else ""
        return (
            f"Per il {display_year}, la distribuzione EIRI comprende {len(g)} paesi con dato disponibile; "
            f"la mediana è {median:.2f}/100.{score_txt}"
        )

    if chart == "eiri_trend":
        eiri = get_eiri_df()
        if eiri is None or "EIRI_0_100" not in eiri.columns:
            return f"Non ho una serie EIRI disponibile per {display_country(country)}."
        g = eiri.loc[eiri["GEO"] == country, ["YEAR", "EIRI_0_100"]].copy()
        g["YEAR"] = pd.to_numeric(g["YEAR"], errors="coerce")
        g["EIRI_0_100"] = pd.to_numeric(g["EIRI_0_100"], errors="coerce")
        g = g.dropna().sort_values("YEAR")
        if g.empty:
            return f"Non ho una serie EIRI disponibile per {display_country(country)}."
        first = g.iloc[0]
        last = g.iloc[-1]
        delta = float(last["EIRI_0_100"] - first["EIRI_0_100"])
        return (
            f"La serie EIRI disponibile per {display_country(country)} va dal {int(first['YEAR'])} al {int(last['YEAR'])}: "
            f"da {float(first['EIRI_0_100']):.2f}/100 a {float(last['EIRI_0_100']):.2f}/100 "
            f"({delta:+.2f} punti indice)."
        )

    if chart == "outlook":
        summary = forecast_data.get("summary_2030")
        short = forecast_data.get("short_term")
        if summary is None or summary.empty or short is None or short.empty:
            return "Gli output Outlook 2030 non sono disponibili."
        s = summary.loc[summary["GEO"] == country]
        q = short.loc[short["GEO"] == country]
        if s.empty or q.empty:
            return f"Non trovo un Outlook 2030 disponibile per {display_country(country)}."
        sr = s.iloc[0]
        qr = q.iloc[0]
        return (
            f"Per {display_country(country)}, il forecast validato 2024 è {float(qr['forecast_2024']):.2f}%. "
            f"Gli endpoint 2030 sono {float(sr['Improvement']):.2f}% nello scenario Improvement, "
            f"{float(sr['Baseline']):.2f}% nel Baseline e {float(sr['Adverse']):.2f}% nell'Adverse. "
            "Gli scenari 2025–2030 non sono point forecast: sono traiettorie empiriche what-if."
        )

    return None


# ============================================================
# 7. TABLEAU RENDERING
# ============================================================

def render_tableau_inline(view_key=None):
    """
    Embed una dashboard Tableau Public autorizzata e la scala proporzionalmente
    alla larghezza disponibile. Evita la scrollbar orizzontale anche quando la
    dashboard pubblicata ha dimensioni fisse.
    """
    meta = TABLEAU_VIEWS.get(view_key)

    if not meta:
        st.info("Vista Tableau non configurata per questa richiesta.")
        return

    import streamlit.components.v1 as components

    embed_url = meta["embed_url"]
    public_url = meta["public_url"]
    title = meta["title"]
    native_width = int(meta["native_width"])
    native_height = int(meta["native_height"])

    max_chat_width = 940
    estimated_scale = min(1.0, max_chat_width / native_width)
    component_height = int(native_height * estimated_scale) + 30

    embed_html = f"""
    <style>
      html, body {{
        margin: 0;
        padding: 0;
        background: transparent;
        overflow: hidden;
      }}
      #tableau-fit-shell {{
        width: 100%;
        overflow: hidden;
        position: relative;
        background: #2F3054;
        border-radius: 12px;
      }}
      #tableau-fit-stage {{
        position: absolute;
        top: 0;
        left: 0;
        transform-origin: top left;
      }}
      tableau-viz {{ display: block; }}
    </style>

    <div id="tableau-fit-shell">
      <div id="tableau-fit-stage">
        <script type="module"
          src="https://public.tableau.com/javascripts/api/tableau.embedding.3.latest.min.js">
        </script>
        <tableau-viz
          id="scott-tableau-viz"
          src="{html.escape(embed_url, quote=True)}"
          width="{native_width}px"
          height="{native_height}px"
          device="desktop"
          toolbar="hidden"
          hide-tabs>
        </tableau-viz>
      </div>
    </div>

    <script>
      (() => {{
        const shell = document.getElementById('tableau-fit-shell');
        const stage = document.getElementById('tableau-fit-stage');
        const viz = document.getElementById('scott-tableau-viz');
        const nativeWidth = {native_width};
        const nativeHeight = {native_height};

        function fitTableau() {{
          const available = shell.clientWidth || nativeWidth;
          const scale = Math.min(1, available / nativeWidth);
          stage.style.width = nativeWidth + 'px';
          stage.style.height = nativeHeight + 'px';
          stage.style.transform = 'scale(' + scale + ')';
          shell.style.height = Math.ceil(nativeHeight * scale) + 'px';
          if (viz && typeof viz.resize === 'function') {{
            try {{ viz.resize(); }} catch (e) {{}}
          }}
        }}

        new ResizeObserver(fitTableau).observe(shell);
        window.addEventListener('resize', fitTableau);
        customElements.whenDefined('tableau-viz').then(fitTableau);
        fitTableau();
      }})();
    </script>
    """

    components.html(embed_html, height=component_height, scrolling=False)

    button_html = (
        '<div class="tableau-link-wrap">'
        '<a class="tableau-link-button" '
        f'href="{html.escape(public_url, quote=True)}" '
        'target="_blank" rel="noopener noreferrer">'
        f'Apri &ldquo;{html.escape(title)}&rdquo; su Tableau Public ↗'
        '</a></div>'
    )
    st.markdown(button_html, unsafe_allow_html=True)



# ============================================================
# 8. SIDEBAR — AUDIO / HISTORY / SESSION
# ============================================================

st.sidebar.markdown(
    """
    <div class="side-brand">S.C.O.T.T.</div>
    <div class="side-sub"></div>
    """,
    unsafe_allow_html=True,
)

if AUDIO_FILE.exists():
    audio_enabled = st.sidebar.toggle(
        "♫",
        value=False,
        help="Il browser può richiedere una prima interazione prima di consentire la riproduzione.",
    )
    if audio_enabled:
        render_background_audio(AUDIO_FILE)
else:
    st.sidebar.caption("Aggiungi scott_theme.mp3 nella cartella app per attivare l'audio.")

history = load_conversation_history()

with st.sidebar.expander("Cronologia conversazioni", expanded=False):
    if history:
        history_map = {item["id"]: item for item in history if item.get("id")}
        history_ids = list(history_map.keys())

        selected_history_id = st.selectbox(
            "Conversazione",
            history_ids,
            format_func=lambda cid: (
                f'{history_map[cid].get("title", "Conversazione")} · '
                f'{history_map[cid].get("updated_at", "")[:16]}'
            ),
            label_visibility="collapsed",
            key="scott_history_select",
        )

        if st.button(
            "Apri conversazione",
            use_container_width=True,
            key="scott_load_history",
        ):
            persist_current_conversation()
            if load_conversation_from_history(selected_history_id):
                st.rerun()
    else:
        st.caption("Nessuna conversazione salvata.")

    if st.button(
        "Svuota cronologia",
        use_container_width=True,
        key="scott_clear_history",
        disabled=not bool(history),
    ):
        clear_conversation_history()
        st.rerun()

if st.sidebar.button("Nuova conversazione", use_container_width=True):
    start_new_conversation()
    st.rerun()

sidebar_tableau_button = (
    '<div class="sidebar-tableau-link">'
    '<a class="tableau-link-button" '
    f'href="{TABLEAU_PROFILE_URL}" '
    'target="_blank" rel="noopener noreferrer">'
    'Tableau Public · Stefano D’Ottavi ↗'
    '</a></div>'
)
st.sidebar.markdown(sidebar_tableau_button, unsafe_allow_html=True)


# ============================================================
# 9. HEADER / SESSION
# ============================================================

# Reset only when the UI schema changes, so old v6.1 messages cannot create
# duplicated/normalized prompts after a hot reload.
SCOTT_UI_SESSION_VERSION = "6.18"
if st.session_state.get("scott_ui_session_version") != SCOTT_UI_SESSION_VERSION:
    st.session_state.scott_messages = []
    st.session_state.scott_active_country = None
    st.session_state.scott_active_year = None
    st.session_state.scott_conversation_id = uuid.uuid4().hex
    st.session_state.scott_ui_session_version = SCOTT_UI_SESSION_VERSION

render_header()

if "scott_active_country" not in st.session_state:
    st.session_state.scott_active_country = None
if "scott_active_year" not in st.session_state:
    st.session_state.scott_active_year = None

SCOTT_AVATAR = str(LOGO_FILE) if LOGO_FILE.exists() else None
USER_AVATAR = str(USER_AVATAR_FILE) if USER_AVATAR_FILE.exists() else "👤"

if "scott_messages" not in st.session_state:
    st.session_state.scott_messages = []

if "scott_conversation_id" not in st.session_state:
    st.session_state.scott_conversation_id = uuid.uuid4().hex

# ============================================================
# 10. CHAT-FIRST UI — FRAGMENT
# ============================================================

# Streamlit fragments rerun independently from the rest of the app.
# This prevents the full previous page from remaining visible as a
# faded "stale" duplicate while the local LLM is working.
_FRAGMENT = getattr(st, "fragment", None)
if _FRAGMENT is None:
    _FRAGMENT = getattr(st, "experimental_fragment", None)

if _FRAGMENT is None:
    def _FRAGMENT(func):
        return func


def _rerun_chat_only():
    try:
        st.rerun(scope="fragment")
    except (TypeError, ValueError):
        # Compatibility fallback for older Streamlit releases.
        st.rerun()


@_FRAGMENT
def render_scott_chat():
    active_country = st.session_state.scott_active_country
    active_year = st.session_state.scott_active_year

    context_label = (
        f"{html.escape(display_country(active_country))} · {int(active_year)}"
        if active_country and active_year
        else "context from chat"
    )


    chat_panel = st.container(border=True)

    with chat_panel:
        if not st.session_state.scott_messages:
            with st.chat_message("assistant", avatar=SCOTT_AVATAR):
                st.write(
                    "Ciao, sono S.C.O.T.T.! Stefano mi ha programmato per illustrare il suo lavoro di tesi. Fammi pure una domanda!"
                )

        # Persisted conversation.
        for message in st.session_state.scott_messages:
            role = message.get("role", "assistant")

            if role == "user":
                render_user_message(message.get("content", ""))
                continue

            with st.chat_message("assistant", avatar=SCOTT_AVATAR):
                st.write(message.get("content", ""))

                effective_country = message.get("country")
                effective_year = message.get("year")
                visual = message.get("visual") or {"type": "none"}

                context = (
                    lookup_context_safe(effective_country, effective_year)
                    if effective_country and effective_year
                    else None
                )

                if visual.get("type") == "local":
                    render_local_visual(
                        visual,
                        effective_country,
                        effective_year,
                        context,
                    )
                elif visual.get("type") == "tableau":
                    render_tableau_inline(visual.get("view"))

        # Composer belongs to the fragment. Submitting it reruns ONLY
        # this fragment, not header/sidebar/Tableau/footer.
        composer_slot = st.empty()

        with composer_slot.container():
            with st.form(
                "scott_chat_form_fragment",
                clear_on_submit=True,
                border=False,
            ):
                composer_text, composer_send = st.columns(
                    [0.94, 0.06],
                    gap="small",
                )

                with composer_text:
                    typed_prompt = st.text_input(
                        "Chiedi a SCOTT",
                        placeholder="Chiedi a SCOTT…",
                        label_visibility="collapsed",
                        key="scott_text_input_fragment",
                    )

                with composer_send:
                    submitted = st.form_submit_button(
                        "➤",
                        use_container_width=True,
                    )

        if not (submitted and typed_prompt and typed_prompt.strip()):
            return

        cleaned_prompt = typed_prompt.strip()

        # The fragment is already the only part rerunning.
        # Remove the composer while the synchronous Qwen call is running.
        composer_slot.empty()

        st.session_state.scott_messages.append({
            "role": "user",
            "content": cleaned_prompt,
        })

        scope_answer, selected_view = scope_and_menu(cleaned_prompt, st.session_state.scott_messages)
        if scope_answer is not None:
            st.session_state.scott_messages.append({
                "role": "assistant", "content": scope_answer,
                "audit": {"source": "Deterministic Tableau menu" if selected_view == "menu" else "Deterministic scope guard"},
                "visual": {"type": "none"}, "country": None, "year": None,
            })
            persist_current_conversation()
            st.rerun()
            return
        visual = ({"type": "tableau", "view": selected_view} if selected_view else route_visual_request(cleaned_prompt))

        fallback_country = st.session_state.scott_active_country
        fallback_year = st.session_state.scott_active_year

        explicit_country = prompt_explicit_country(cleaned_prompt)
        explicit_year = prompt_explicit_year(cleaned_prompt)

        effective_country, effective_year = resolve_effective_case(
            cleaned_prompt,
            fallback_country,
            fallback_year,
        )

        chart_kind = visual.get("chart")

        country_optional = chart_kind in {
            "neet_distribution",
            "eiri_distribution",
        }

        # These visuals use their own validated datasets and do not need a
        # country-year fact-layer record for the requested display year.
        context_optional_visuals = {
            "neet_trend",
            "eiri_trend",
            "neet_distribution",
            "eiri_distribution",
            "outlook",
        }

        # A point-in-time analysis of a newly named country requires an
        # explicit year. Visuals such as trends/outlook can resolve their
        # own temporal coverage without a fact-layer target year.
        missing_year_for_new_country = (
            explicit_country is not None
            and explicit_country != fallback_country
            and effective_year is None
            and chart_kind not in context_optional_visuals
            and visual.get("type") != "tableau"
        )

        effective_context = (
            lookup_context_safe(effective_country, effective_year)
            if effective_country and effective_year is not None
            else None
        )

        needs_fact_context = (
            visual.get("type") != "tableau"
            and chart_kind not in context_optional_visuals
        )

        # Live state in the same fragment: user bubble + typing indicator.
        render_user_message(cleaned_prompt)

        typing_slot = st.empty()
        with typing_slot.container():
            render_typing_indicator()

        basic = backend.basic_conversation_answer(cleaned_prompt)
        direct = backend.direct_answer(cleaned_prompt, effective_country, explicit_year if backend.is_eiri_question(cleaned_prompt) or backend.is_outlook(cleaned_prompt) else effective_year)
        if basic is not None:
            answer = basic
            audit = {"source": "Deterministic basic conversation"}
            visual = {"type": "none"}
        elif direct is not None and (visual.get("type") != "tableau" or not backend.is_explore(cleaned_prompt)):
            answer = direct
            audit = {"source": "Deterministic conversational route"}
            if chart_kind != "outlook" or not effective_country:
                visual = {"type": "none"}
        elif (
            effective_country is None
            and not country_optional
            and visual.get("type") != "tableau"
        ):
            answer = (
                "Indicami il paese nella domanda, per esempio "
                "**“Analizza l'Italia nel 2023”**. Dopo il primo caso, "
                "SCOTT manterrà quel contesto per le domande successive."
            )
            audit = {"source": "Deterministic UI validation"}
            visual = {"type": "none"}

        elif missing_year_for_new_country:
            answer = (
                f"Per quale anno vuoi analizzare {display_country_with_article(effective_country)}? "
                "Preferisco non scegliere automaticamente l'ultimo anno disponibile."
            )
            audit = {"source": "Deterministic UI validation"}
            visual = {"type": "none"}

        elif (
            needs_fact_context
            and effective_country is not None
            and effective_context is None
        ):
            if effective_year is None:
                answer = (
                    f"Indicami l'anno target per {display_country(effective_country)}."
                )
            else:
                answer = (
                    f"Non trovo un contesto SCOTT validato per "
                    f"{display_country(effective_country)} · {effective_year}. "
                    "Non sostituisco automaticamente l'anno richiesto con un altro anno disponibile."
                )
            audit = {"source": "Deterministic UI validation"}
            visual = {"type": "none"}

        else:
            deterministic_charts = {
                "neet_trend",
                "neet_distribution",
                "eiri_distribution",
                "eiri_trend",
                "outlook",
            }

            use_deterministic_visual_layer = (
                visual.get("type") == "tableau"
                or visual.get("chart") in deterministic_charts
            )

            if use_deterministic_visual_layer:
                answer = deterministic_visual_answer(
                    visual,
                    effective_country,
                    effective_year,
                    effective_context,
                ) or "Visualizzazione disponibile dai dati validati."

                audit = {
                    "source": "Deterministic visual layer",
                    "numeric_validation": None,
                    "semantic_validation": None,
                }

            else:
                backend_prompt = build_backend_prompt(
                    cleaned_prompt,
                    effective_country,
                    effective_year,
                )
                answer = backend.answer_question(backend_prompt)
                audit = read_last_response_audit()
                if explicit_year is None and (fallback_year is None or explicit_country != fallback_country) and effective_year is not None:
                    answer = f"Considero il {effective_year}, ultimo anno disponibile per l’analisi del modello in questo paese.\n\n" + answer

        typing_slot.empty()

        if basic is None and effective_country is not None:
            if effective_context is not None:
                # Only a validated country-year record may become the conversational case.
                st.session_state.scott_active_country = effective_country
                st.session_state.scott_active_year = int(effective_year)
            elif chart_kind in context_optional_visuals and visual.get("type") == "local":
                # A visual request such as Outlook 2030 may update the country, but its
                # display year must not become the fact-layer year for later questions.
                st.session_state.scott_active_country = effective_country
                valid_latest = latest_year_for_country(effective_country)
                if valid_latest is not None:
                    st.session_state.scott_active_year = int(valid_latest)

        st.session_state.scott_messages.append({
            "role": "assistant",
            "content": answer,
            "audit": audit,
            "visual": visual,
            "country": effective_country,
            "year": int(effective_year) if effective_year is not None else None,
        })

        # Persist the complete exchange. The final app rerun is fast because
        # the expensive Qwen call has already finished.
        persist_current_conversation()
        st.rerun()


render_scott_chat()


# ============================================================
# 11. TABLEAU CTA / FOOTER
# ============================================================
st.markdown(
    """
    <div class="scott-footer">
        Stefano D'Ottavi · Progetto di Tesi · Master di II Livello in Scienza dei dati per il processo decisionale pubblico · Università degli Studi di Roma "Tor Vergata"
    </div>
    """,
    unsafe_allow_html=True,
)
