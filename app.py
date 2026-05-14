# ============================================================
# JURIS-IA MAROC — Interface Web Streamlit
# Lance : streamlit run app.py
# ============================================================

import os
import base64
# afficher l’image du logo sans fichier externe.
import streamlit as st

from juris_rag_engine import (
    JurisRAGEngine,
    SearchConfig,
    GROQ_MODEL_NAME,
    GROQ_MODEL_LLAMA,
    GROQ_MODEL_QWEN,
    DENSE_MODEL_NAME,
    RERANKER_MODEL_NAME,
    DB_PATH,
    COLLECTION_NAME,
    CHUNKS_FILE,
    DEVICE,
)

# ── Clé API Groq (hardcodée) ─────────────────────────────────
GROQ_API_KEY = "votre cle"

# ── Configuration page ───────────────────────────────────────
st.set_page_config(
    page_title="Juris-IA Maroc | Assistant Juridique",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ── CSS professionnel ────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Noto+Sans+Arabic:wght@400;500;600;700&family=Playfair+Display:wght@700&display=swap');

/* ── Variables globales ─────────────────────────────────── */
:root {
    --couleur-primaire   : #1a237e;
    --couleur-secondaire : #283593;
    --couleur-accent     : #c8a951;
    --couleur-fond       : #f5f5f0;
    --couleur-texte      : #1a1a1a;
    --couleur-gris       : #6b6b6b;
    --couleur-bordure    : #d4c89a;
}

/* ── Conteneur principal RTL ────────────────────────────── */
.main .block-container {
    direction        : rtl;
    font-family      : 'Noto Sans Arabic', sans-serif;
    font-size        : 17px;
    color            : var(--couleur-texte);
    background-color : var(--couleur-fond);
    max-width        : 1100px;
    padding-top      : 1rem;
}

.stApp {
    background-color: var(--couleur-fond);
}

/* ── Inputs texte ───────────────────────────────────────── */
.stTextInput input,
.stTextArea textarea {
    direction   : rtl;
    text-align  : right;
    font-size   : 17px;
    font-family : 'Noto Sans Arabic', sans-serif;
}

/* ── En-tête principal ──────────────────────────────────── */
.entete-principal {
    text-align    : center;
    padding       : 24px 0 16px;
    border-bottom : 2px solid var(--couleur-bordure);
    margin-bottom : 24px;
}

.entete-titre {
    font-family    : 'Playfair Display', serif;
    font-size      : 36px;
    color          : var(--couleur-primaire);
    margin         : 0;
    letter-spacing : 1px;
}

.entete-sous-titre {
    font-size   : 17px;
    color       : var(--couleur-gris);
    margin-top  : 6px;
    font-family : 'Noto Sans Arabic', sans-serif;
}

.entete-ligne-or {
    width            : 80px;
    height           : 3px;
    background-color : var(--couleur-accent);
    margin           : 12px auto;
    border-radius    : 2px;
}

/* ── Bulle question ─────────────────────────────────────── */
.bulle-question {
    background    : #ffffff;
    border        : 1.5px solid var(--couleur-bordure);
    border-right  : 4px solid var(--couleur-primaire);
    border-radius : 12px 12px 0 12px;
    padding       : 16px 20px;
    margin        : 14px 0;
    direction     : rtl;
    text-align    : right;
    font-size     : 17px;
    font-family   : 'Noto Sans Arabic', sans-serif;
    color         : var(--couleur-texte);
    box-shadow    : 0 2px 8px rgba(26,35,126,0.08);
}

.bulle-question-label {
    font-size     : 12px;
    color         : var(--couleur-primaire);
    font-weight   : 600;
    margin-bottom : 6px;
    letter-spacing: 0.5px;
}

/* ── Bulle réponse ──────────────────────────────────────── */
.bulle-reponse {
    background    : #ffffff;
    border        : 1.5px solid var(--couleur-bordure);
    border-right  : 4px solid var(--couleur-accent);
    border-radius : 12px 12px 12px 0;
    padding       : 18px 22px;
    margin        : 14px 0;
    direction     : rtl;
    text-align    : right;
    font-size     : 17px;
    font-family   : 'Noto Sans Arabic', sans-serif;
    line-height   : 2.0;
    color         : var(--couleur-texte);
    box-shadow    : 0 2px 8px rgba(200,169,81,0.12);
}

.bulle-reponse-label {
    font-size     : 12px;
    color         : var(--couleur-accent);
    font-weight   : 600;
    margin-bottom : 6px;
    letter-spacing: 0.5px;
}

/* ── Carte article ──────────────────────────────────────── */
.carte-article {
    background    : #ffffff;
    border        : 1px solid #e0d9c0;
    border-top    : 3px solid var(--couleur-primaire);
    border-radius : 8px;
    padding       : 16px 18px;
    margin        : 10px 0;
    direction     : rtl;
    font-size     : 16px;
    font-family   : 'Noto Sans Arabic', sans-serif;
    line-height   : 1.9;
    color         : var(--couleur-texte);
}

.carte-article-header {
    font-size    : 15px;
    font-weight  : 700;
    color        : var(--couleur-primaire);
    margin-bottom: 6px;
}

.carte-article-bab {
    font-size    : 13px;
    color        : var(--couleur-gris);
    margin-bottom: 10px;
    font-style   : italic;
}

.carte-article-contenu {
    font-size   : 16px;
    line-height : 1.9;
    color       : var(--couleur-texte);
    border-top  : 1px solid #e8e0cc;
    padding-top : 10px;
    margin-top  : 4px;
}

/* ── Badges pertinence ──────────────────────────────────── */
.badge-score-haut   { color:#1b5e20; font-weight:700; font-size:13px; }
.badge-score-moyen  { color:#e65100; font-weight:700; font-size:13px; }
.badge-score-faible { color:#b71c1c; font-weight:700; font-size:13px; }

/* ── Spinner ────────────────────────────────────────────── */
.stSpinner {
    direction: rtl;
}

/* ── Expander header ────────────────────────────────────── */
.streamlit-expanderHeader {
    font-size   : 15px !important;
    font-family : 'Noto Sans Arabic', sans-serif !important;
    font-weight : 600 !important;
    color       : var(--couleur-primaire) !important;
    direction   : rtl !important;
}

/* ── Séparateur ─────────────────────────────────────────── */
hr {
    border-color: var(--couleur-bordure);
}

/* ── Zone de saisie chat ────────────────────────────────── */
.stChatInput textarea {
    direction   : rtl !important;
    text-align  : right !important;
    font-size   : 17px !important;
    font-family : 'Noto Sans Arabic', sans-serif !important;
    color       : black !important;
}

.stChatInput textarea::placeholder {
    color: #555 !important;
}

[data-testid="stChatInput"] {
    background-color: var(--couleur-fond) !important;
    padding         : 10px !important;
}

[data-testid="stChatInput"] textarea {
    background-color : white !important;
    color            : black !important;
    border           : 2px solid var(--couleur-accent) !important;
    border-radius    : 20px !important;
    padding          : 12px !important;
    font-size        : 16px !important;
}

[data-testid="stChatInput"] textarea::placeholder {
    color: #777 !important;
}

[data-testid="stChatInput"] button {
    background-color : var(--couleur-primaire) !important;
    color            : white !important;
    border-radius    : 50% !important;
}

/* ── Sidebar ────────────────────────────────────────────── */
[data-testid="stSidebar"] {
    background-color: var(--couleur-fond) !important;
}

[data-testid="stSidebar"] * {
    color: black !important;
}

[data-testid="stSidebar"] button {
    background-color : #e8eaf6 !important;
    color            : black !important;
    border-radius    : 12px !important;
    border           : 1px solid #ccc !important;
    transition       : 0.2s;
}

[data-testid="stSidebar"] button:hover {
    background-color : #c5cae9 !important;
    transform        : scale(1.03);
}
</style>
            
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════
# LOGO
# ══════════════════════════════════════════════════════════════
LOGO_PATH = "logo.png"

def afficher_logo():
    if os.path.exists(LOGO_PATH):
        with open(LOGO_PATH, "rb") as f:
            data = base64.b64encode(f.read()).decode()
        ext = LOGO_PATH.split(".")[-1]
        st.markdown(f"""
        <div style="text-align:center; margin-bottom:12px;">
            <img src="data:image/{ext};base64,{data}"
                 style="height:90px; width:auto; object-fit:contain;"
                 alt="Logo Juris-IA"/>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown("""
        <div style="text-align:center; margin-bottom:12px;">
            <svg width="70" height="70" viewBox="0 0 24 24"
                 fill="none" xmlns="http://www.w3.org/2000/svg">
                <path d="M12 3L4 7H20L12 3Z"
                      fill="#1a237e" stroke="#c8a951" stroke-width="0.5"/>
                <line x1="12" y1="3" x2="12" y2="21"
                      stroke="#1a237e" stroke-width="1.5"/>
                <line x1="3" y1="7" x2="21" y2="7"
                      stroke="#1a237e" stroke-width="1.5"/>
                <path d="M4 7L2 13C2 14.1 3 15 4.5 15S7 14.1 7 13L5 7"
                      stroke="#1a237e" stroke-width="1.5" fill="none"/>
                <path d="M20 7L18 13C18 14.1 19 15 20.5 15S23 14.1 23 13L21 7"
                      stroke="#1a237e" stroke-width="1.5" fill="none"/>
                <line x1="9" y1="21" x2="15" y2="21"
                      stroke="#c8a951" stroke-width="2"/>
            </svg>
        </div>
        """, unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════════════════════

with st.sidebar:

    st.markdown("### Questions fréquentes")

    exemples = [
        "ما هي عقوبة السرقة؟",
        "ما هي عقوبة القتل العمد؟",
        "ما هي أنواع العقوبات الجنائية؟",
        "ما هو تعريف الجريمة في القانون؟",
        "ما هي عقوبة الرشوة؟",
        "ما هي شروط الدفاع الشرعي؟",
        "ما هي عقوبة الاغتصاب؟",
        "ما هي حقوق المتهم؟",
        "ما هي عقوبة تزوير الوثائق؟",
        
    ]

    for ex in exemples:
        if st.button(ex):
            st.session_state["question_sidebar"] = ex

    st.divider()

    # Reset
    if st.button("🗑 Effacer la conversation"):
        st.session_state.historique_messages = []
        st.session_state.historique_llm = []
        st.rerun()
# ══════════════════════════════════════════════════════════════
# CHARGEMENT MOTEUR (UNE SEULE FOIS)
# ══════════════════════════════════════════════════════════════

# Cette fonction crée le moteur JurisRAGEngine.
# Le décorateur @st.cache_resource fait en sorte que le moteur ne soit chargé qu’une seule fois, 
# ce qui évite de tout reconstruire à chaque interaction.
@st.cache_resource(show_spinner=False)
def charger_moteur(model_name: str = GROQ_MODEL_QWEN):  # GROQ_MODEL_QWEN = llama-3.3-70b-versatile
    return JurisRAGEngine(
        chunks_file=CHUNKS_FILE,
        db_path=DB_PATH,
        collection_name=COLLECTION_NAME,
        dense_model_name=DENSE_MODEL_NAME,
        reranker_model_name=RERANKER_MODEL_NAME,
        groq_api_key=GROQ_API_KEY,
        groq_model_name=model_name,
        force_reindex=False,
        enable_generation=True,
    )

# Ce que fait JurisRAGEngine(...)
# charge les chunks
# prépare les articles
# charge l’embedder
# charge le reranker
# ouvre ChromaDB
# construit les index
# active la génération Groq
# ══════════════════════════════════════════════════════════════
# MÉMOIRE
# ══════════════════════════════════════════════════════════════

if "historique_messages" not in st.session_state:
    st.session_state.historique_messages = []

if "historique_llm" not in st.session_state:
    st.session_state.historique_llm = []

# historique_messages : pour afficher la conversation dans l’interface
# historique_llm : pour garder le contexte du LLM
# ══════════════════════════════════════════════════════════════
# EN-TÊTE
# ══════════════════════════════════════════════════════════════

afficher_logo()

st.markdown("""
<div class="entete-principal">
    <h1 class="entete-titre">Juris-IA Maroc</h1>
    <div class="entete-ligne-or"></div>
    <p class="entete-sous-titre">
        Assistant Intelligent de Droit Pénal Marocain
        &nbsp;·&nbsp;
        مساعد ذكي للقانون الجنائي المغربي
    </p>
    <p style="font-size:14px; color:#888; margin-top:6px; font-family:'Noto Sans Arabic', sans-serif;">
        Basé sur la technologie RAG — Réponses fondées uniquement sur les textes légaux officiels
    </p>
</div>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════
# PARAMÈTRES (expander sous le titre)
# ══════════════════════════════════════════════════════════════

# Nombre d'articles fixé à 3 — pas de UI exposée
NB_ARTICLES_FIXE = 3


# ══════════════════════════════════════════════════════════════
# FONCTION : AFFICHER LES ARTICLES
# ══════════════════════════════════════════════════════════════

def _afficher_articles(articles: list):
    for art in articles:
        score = art.get("final_score") or art.get("initial_hybrid_score") or 0.0

        if score >= 0.70:
            badge_class = "badge-score-haut"
            badge_texte = f"Pertinence : {score:.2f} — Très pertinent"
        elif score >= 0.50:
            badge_class = "badge-score-moyen"
            badge_texte = f"Pertinence : {score:.2f} — Pertinent"
        else:
            badge_class = "badge-score-faible"
            badge_texte = f"Pertinence : {score:.2f} — Faiblement pertinent"

        livre   = art.get("livre", "") or ""
        partie  = art.get("partie", "") or ""
        porte   = art.get("porte", "") or ""

        hier = [x for x in [livre, partie, porte] if x and x != "غير محدد"]
        hier_texte = " &rsaquo; ".join(hier) if hier else ""

        st.markdown(f"""
        <div class="carte-article">
            <div class="carte-article-header">
                الفصل {art.get('article_num', '')}
                &nbsp;&nbsp;—&nbsp;&nbsp;
                Page {art.get('page', '—')}
                &nbsp;&nbsp;
                <span class="{badge_class}">{badge_texte}</span>
            </div>
            {"<div class='carte-article-bab'>" + hier_texte + "</div>" if hier_texte else ""}
            <div class="carte-article-contenu">
                {art.get('article_text', '')}
            </div>
        </div>
        """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════
# HISTORIQUE AFFICHÉ
# ══════════════════════════════════════════════════════════════

for message in st.session_state.historique_messages:
    if message["role"] == "user":
        st.markdown(f"""
        <div class="bulle-question">
            <div class="bulle-question-label">VOTRE QUESTION</div>
            {message["content"]}
        </div>
        """, unsafe_allow_html=True)

    elif message["role"] == "assistant":
        st.markdown(f"""
        <div class="bulle-reponse">
            <div class="bulle-reponse-label">RÉPONSE JURIDIQUE — Juris-IA Maroc</div>
            {message["content"]}
        </div>
        """, unsafe_allow_html=True)

    elif message["role"] == "articles":
        nb = len(message["articles"])
        with st.expander(f"Articles juridiques utilisés ({nb} فصول)", expanded=False):
            _afficher_articles(message["articles"])


# ══════════════════════════════════════════════════════════════
# TRAITEMENT DE LA QUESTION
# ══════════════════════════════════════════════════════════════

question = st.chat_input("Posez votre question juridique ici... / اطرح سؤالك القانوني هنا")
if "question_sidebar" in st.session_state:
    question = st.session_state.pop("question_sidebar")
if question and question.strip():

    # Afficher la question
    st.markdown(f"""
    <div class="bulle-question">
        <div class="bulle-question-label">VOTRE QUESTION</div>
        {question}
    </div>
    """, unsafe_allow_html=True)

    st.session_state.historique_messages.append({"role": "user", "content": question})

    try:
        with st.spinner("Initialisation du moteur RAG..."):
            moteur = charger_moteur(GROQ_MODEL_QWEN)  # Llama 3.3 70B Versatile

        with st.spinner("Recherche en cours dans le Code Pénal Marocain..."):
            config = SearchConfig(final_top_k=NB_ARTICLES_FIXE)
            articles_trouves, _ = moteur.search_penal_code(question, config=config)

        with st.spinner("Génération de la réponse par Llama 3.3 70B..."):
            reponse = moteur.generator.answer(question, articles_trouves)

        st.markdown(f"""
        <div class="bulle-reponse">
            <div class="bulle-reponse-label">RÉPONSE JURIDIQUE — Juris-IA Maroc 🦙 Llama 3.3 70B</div>
            {reponse}
        </div>
        """, unsafe_allow_html=True)

        if articles_trouves:
            with st.expander(f"Articles juridiques utilisés ({len(articles_trouves)} فصول)", expanded=False):
                _afficher_articles(articles_trouves)

        st.session_state.historique_messages.append({"role": "assistant", "content": reponse})
        if articles_trouves:
            st.session_state.historique_messages.append({"role": "articles", "articles": articles_trouves})

    except Exception as e:
        st.error(f"Erreur : {str(e)}")

    st.session_state.historique_llm.append({"role": "user", "content": question})
    if len(st.session_state.historique_llm) > 20:
        st.session_state.historique_llm = st.session_state.historique_llm[-20:]


# ══════════════════════════════════════════════════════════════
# PIED DE PAGE
# ══════════════════════════════════════════════════════════════

st.divider()