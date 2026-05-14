# ⚖️ Juris-IA Maroc — مساعد ذكي للقانون الجنائي المغربي

> Assistant intelligent de droit pénal marocain basé sur la technologie RAG (Retrieval-Augmented Generation)

---

## 📌 Présentation

**Juris-IA Maroc** est une application web interactive permettant de poser des questions juridiques en **arabe ou en français** sur le **Code Pénal Marocain**, et d'obtenir des réponses précises fondées **exclusivement sur les textes légaux officiels**.

L'interface bilingue (français / عربي) est conçue avec une direction RTL et un design professionnel adapté au contexte juridique marocain.

---

## 🚀 Fonctionnalités

- 💬 **Chat juridique interactif** avec historique de conversation en session
- 📌 **Sidebar avec questions fréquentes** cliquables (vol, meurtre, corruption, défense légitime…)
- 🗑️ **Réinitialisation de la conversation** en un clic
- 🔍 **Recherche hybride** : combinaison de recherche sémantique dense (E5 multilingual) et lexicale (BM25) avec fusion RRF
- 🤖 **Génération de réponses** via **Llama 3.3 70B** (Groq API), fondées uniquement sur le contexte légal fourni
- 📚 **Reranking cross-encoder** (BGE-reranker-v2-m3) pour maximiser la pertinence des articles retournés
- 🕌 **Normalisation arabe avancée** : gestion des diacritiques, hamza, tatweel, préfixes arabes
- 🔗 **Expansion de requêtes** par synonymes juridiques marocains (ex : `الحدث` ↔ `القاصر`)
- 📄 **Affichage structuré** des articles avec hiérarchie (كتاب / جزء / باب / فرع) et badge de pertinence coloré
- 🎨 **Design RTL professionnel** avec polices arabes (Noto Sans Arabic + Playfair Display)

---

## 🗂️ Structure du projet

```
juris-ia-maroc/
│
├── app.py                    # Interface Streamlit (UI principale + sidebar + chat)
├── juris_rag_engine.py       # Moteur RAG complet (embeddings, BM25, reranker, Groq)
├── traitement.py             # Pipeline d'extraction et de chunking du PDF
│
├── loi.pdf                   # Code Pénal Marocain (source officielle)
├── articles.json             # Articles extraits du PDF
├── penal_chunks_fixed.json   # Chunks vectorisables (prêts pour l'indexation)
├── gold_dataset.json         # Dataset d'évaluation (questions/réponses de référence)
├── logo.png                  # Logo de l'application (optionnel — SVG de secours intégré)
│
└── chroma_penal_e5_v3/       # Base vectorielle persistante (ChromaDB)
```

---

## 🧠 Architecture technique

```
Question utilisateur (chat input ou bouton sidebar)
                    │
                    ▼
┌───────────────────────┐     ┌──────────────────────────┐
│   Recherche dense      │     │   Recherche lexicale      │
│  (E5 multilingual)     │     │  (BM25 + expansion        │
│   via ChromaDB         │     │   synonymes arabes)       │
└──────────┬────────────┘     └──────────┬────────────────┘
           │                             │
           └──────────────┬──────────────┘
                          ▼
             Fusion RRF (α=0.7 dense, β=0.3 lexical)
                          │
                          ▼
          Reconstruction des articles complets
                          │
                          ▼
          Reranking cross-encoder (BGE-reranker-v2-m3)
                          │
                          ▼
            Top-3 articles les plus pertinents
                          │
                          ▼
          Génération Groq — Llama 3.3 70B Versatile
                          │
                          ▼
          Réponse juridique affichée + articles dépliables
```

---

## ⚙️ Installation

### Prérequis

- Python 3.10+
- GPU recommandé (CPU supporté mais plus lent pour l'embedding/reranking)

### 1. Cloner le dépôt

```bash
git clone https://github.com/<votre-username>/juris-ia-maroc.git
cd juris-ia-maroc
```

### 2. Installer les dépendances

```bash
pip install -r requirements.txt
```

<details>
<summary>Dépendances principales</summary>

```
streamlit
torch
transformers
chromadb
rank-bm25
groq
pypdf
numpy
tqdm
```

</details>

### 3. Configurer la clé API Groq

Dans `app.py`, remplacez la valeur codée en dur par une variable d'environnement :

```python
# app.py
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
```

Puis exportez votre clé dans le terminal avant de lancer :

```bash
export GROQ_API_KEY="votre_clé_groq_ici"
```

> ⚠️ **Ne commitez jamais votre clé API dans le dépôt.** Ajoutez un fichier `.env` à votre `.gitignore`.

### 4. Lancer l'application

```bash
streamlit run app.py
```

L'application sera accessible sur `http://localhost:8501`

---

## 📊 Pipeline de traitement du PDF

Pour re-générer les chunks à partir du PDF source :

```bash
python traitement.py
```

Ce script effectue :
1. Extraction du texte page par page depuis `loi.pdf` (avec skip des pages de préambule)
2. Nettoyage : suppression des headers répétés, notes de bas de page, exposants, diacritiques
3. Détection des articles (`الفصل N`) et extraction de la hiérarchie (كتاب / جزء / باب / فرع)
4. Chunking des articles longs
5. Export vers `articles.json` et `penal_chunks_fixed.json`

