# ============================================================
# JURIS-IA MAROC — Phase 1 (version finale corrigée)
# Lance : python pipeline_final.py
# ============================================================

import re
import json
import csv
import pypdf

# ── CONFIGURATION ──
# ⚠️  Mets ici le chemin vers ton PDF et les fichiers de sortie
PDF_PATH    = "loi.pdf"       # ← ton fichier PDF
JSON_OUTPUT = "articles.json"
CSV_OUTPUT  = "articles.csv"
SKIP_PAGES  = 13   # ignorer les pages de préambule (couverture + sommaire)


# ============================================================
# LES PATTERNS REGEX
# ============================================================

# Header répété sur chaque page :  "14\nوحدة الدراسات والتوثيق\n"
# FIX : le pattern capture aussi les headers en FIN d'article (sans \n final)
PATTERN_HEADER = re.compile(
    r'\n+\s*\d{1,3}\s*\n\s*وحدة\s+الدراسات[^\n]*',
    re.MULTILINE
)

# FIX PAGE : lire le numéro IMPRIMÉ dans le header de chaque page
# Ex: "127\nوحدة الدراسات\n" → page réelle = 127
# Bien plus fiable que l'index PDF qui a un offset variable (+2 ici)
PATTERN_PAGE_IMPRIMEE = re.compile(
    r'^\s*(\d{1,3})\s*\n\s*وحدة\s+الدراسات',
    re.MULTILINE
)

# Notes de bas de page : ligne de séparation = 20+ espaces consécutifs
# On supprime tout ce qui suit (notes occupent la fin de la page)
PATTERN_SEPARATEUR_NOTE = re.compile(
    r'\s{20,}.*',
    re.DOTALL
)

# Notes courtes numérotées : "8 غير وتمم..." / "11 تمم بالمادة..."
PATTERN_NOTE_COURTE = re.compile(
    r'^\s*\d{1,3}\s+(?:غير|تمم|أضيف|انظر|أنظر|وردت|تنص).+',
    re.MULTILINE
)

# Chiffres exposants collés après الفصل
# Ex: "الفصل 40 12" → "الفصل 40"  (12 = numéro de note)
PATTERN_EXPOSANT_COLLE = re.compile(
    r'(الفصل\s+\d+)\s+\d{1,3}(?=\s|\n|$)'
)

# Détecter un VRAI titre d'article — doit être SEUL sur sa ligne
# ✅ "\nالفصل 428 \n"       → vrai titre
# ❌ "في الفصل 40 وبالمنع"  → référence au milieu d'une phrase
# \s* au lieu de \s+ car certains PDFs encodent "الفصل14" sans espace
PATTERN_ARTICLE = re.compile(
    r'(?:^|\n)\s*(الفصل\s*(\d+(?:[.\-]\d+)*))\s*(?:\d{1,3}\s*)?(?=\n|$)',
    re.UNICODE | re.MULTILINE
)

# Hiérarchie (utilisé en fallback uniquement)
PATTERN_LIVRE    = re.compile(r'الكتاب\s+\S+', re.UNICODE)
PATTERN_CHAPITRE = re.compile(r'الباب\s+\S+',  re.UNICODE)
PATTERN_SECTION  = re.compile(r'الفرع\s+\S+',  re.UNICODE)

# Marqueurs de page insérés par le pipeline
PATTERN_MARQUEUR = re.compile(r'\[PAGE:(\d+)\]')

# Intervalles d'articles : "(الفصول 36 – 48)"
PATTERN_INTERVALLE = re.compile(
    r'\((?:الفصول|الفصلان)\s+(\d+)\s*[–\-]\s*(\d+)\s*\)'
)


# ============================================================
# ÉTAPE 0 : EXTRACTION DE LA HIÉRARCHIE (كتاب / جزء / باب)
# ============================================================

def extraire_hierarchie(pdf_path, skip):
    """
    Parcourt le PDF et construit une table de structures hiérarchiques.
    Chaque structure a : type (كتاب/جزء/باب), titre, debut, fin (numéros d'articles).

    Stratégie : chaque titre est suivi de "(الفصول X – Y)" → on extrait ces bornes
    puis on assigne chaque article par containment numérique (beaucoup plus fiable
    que la recherche par proximité textuelle).
    """
    reader = pypdf.PdfReader(pdf_path)
    structures = []

    for i in range(skip, len(reader.pages)):
        text = reader.pages[i].extract_text()
        if not text:
            continue
        lines = text.split('\n')

        for j, line in enumerate(lines):
            stripped = line.strip()

            # Titre de الكتاب : "الكتاب الأول: في..."
            if re.match(r'^الكتاب\s+\S+', stripped) and ':' in stripped:
                debut, fin = None, None
                for k in range(j+1, min(j+5, len(lines))):
                    m = PATTERN_INTERVALLE.search(lines[k])
                    if m:
                        debut, fin = int(m.group(1)), int(m.group(2))
                        break
                structures.append({"type": "كتاب", "titre": stripped, "debut": debut, "fin": fin})

            # Titre de الجزء ou الباب
            elif re.match(
                r'^(الجزء|الباب)\s+(الأول|الثاني|الثالث|الرابع|الخامس|'
                r'السادس|السابع|الثامن|التاسع|العاشر|الحادي|الثاني\s+عشر)',
                stripped
            ):
                type_titre = "جزء" if stripped.startswith("الجزء") else "باب"
                debut, fin = None, None
                for k in range(j+1, min(j+4, len(lines))):
                    m = PATTERN_INTERVALLE.search(lines[k])
                    if m:
                        debut, fin = int(m.group(1)), int(m.group(2))
                        break
                structures.append({"type": type_titre, "titre": stripped, "debut": debut, "fin": fin})

    print(f"  → {len(structures)} structures hiérarchiques extraites")
    return structures


def trouver_hierarchie(numero_str, structures):
    """
    Pour un numéro d'article, retourne (كتاب, جزء, باب).
    On prend la structure dont l'intervalle est le plus PETIT contenant ce numéro
    (= le plus spécifique / précis).
    """
    try:
        n = int(numero_str.split('-')[0].split('.')[0])
    except:
        return "غير محدد", "غير محدد", "غير محدد"

    kitab, juz, bab = "غير محدد", "غير محدد", "غير محدد"
    kitab_range = juz_range = bab_range = 99999

    for s in structures:
        if s['debut'] is None or s['fin'] is None:
            continue
        if s['debut'] <= n <= s['fin']:
            rang = s['fin'] - s['debut']
            if s['type'] == 'كتاب' and rang < kitab_range:
                kitab_range = rang
                kitab = s['titre']
            elif s['type'] == 'جزء' and rang < juz_range:
                juz_range = rang
                juz = s['titre']
            elif s['type'] == 'باب' and rang < bab_range:
                bab_range = rang
                bab = s['titre']

    return kitab, juz, bab


# ============================================================
# ÉTAPE A : EXTRACTION DU PDF
# ============================================================

def etape_A(pdf_path, skip):
    print("\n[ÉTAPE A] Extraction du PDF...")
    reader = pypdf.PdfReader(pdf_path)
    total  = len(reader.pages)
    print(f"  → {total} pages trouvées dans le PDF")

    pages = []
    for i in range(skip, total):
        texte = reader.pages[i].extract_text()
        if texte and texte.strip():

            # FIX PAGE : lire le numéro imprimé dans le document
            # Le PDF a un offset de +2 (pages de couverture), mais lire
            # directement depuis le texte est immunisé contre tout offset.
            m = PATTERN_PAGE_IMPRIMEE.search(texte)
            page_reelle = int(m.group(1)) if m else (i + 1 - 2)  # fallback

            pages.append({
                "numero_page": page_reelle,
                "texte_brut" : texte
            })

    print(f"  → {len(pages)} pages extraites avec du contenu")
    return pages


# ============================================================
# ÉTAPE B : NETTOYAGE PAGE PAR PAGE
# ============================================================

def nettoyer_une_page(texte_brut):
    """
    Nettoie le texte d'UNE page dans cet ordre :
    1. Notes de bas de page (séparateur 20+ espaces → tout ce qui suit)
    2. Notes courtes numérotées résiduelles
    3. Header (numéro page + وحدة الدراسات)
    4. Exposants collés après الفصل
    5. Normalisation des espaces et sauts de ligne
    """
    texte = texte_brut
    texte = PATTERN_SEPARATEUR_NOTE.sub('', texte)
    texte = PATTERN_NOTE_COURTE.sub('', texte)
    texte = PATTERN_HEADER.sub('', texte)
    texte = PATTERN_EXPOSANT_COLLE.sub(r'\1', texte)
    texte = re.sub(r'[ \t]{2,}', ' ', texte)
    texte = re.sub(r'\n{3,}', '\n\n', texte)
    return texte.strip()


def etape_B(pages_extraites):
    print("\n[ÉTAPE B] Nettoyage du texte...")
    pages_propres = []
    for page in pages_extraites:
        texte_propre = nettoyer_une_page(page['texte_brut'])
        if texte_propre:
            pages_propres.append({
                "numero_page" : page['numero_page'],
                "texte_propre": texte_propre
            })
    print(f"  → {len(pages_propres)} pages après nettoyage")
    return pages_propres


# ============================================================
# ÉTAPE C : SEGMENTATION PAR ARTICLE
# ============================================================

def etape_C(pages_propres, structures=None):
    """
    Concatène toutes les pages en un seul texte avec des marqueurs [PAGE:X],
    puis segmente par article. Cette approche gère automatiquement les articles
    qui s'étendent sur plusieurs pages.
    """
    print("\n[ÉTAPE C] Segmentation par article...")

    # 1) Grand texte avec marqueurs de page
    texte_complet = ""
    for page in pages_propres:
        texte_complet += f"\n[PAGE:{page['numero_page']}]\n"
        texte_complet += page['texte_propre'] + "\n"

    # 2) Trouver tous les débuts d'articles
    tous_les_matches = list(PATTERN_ARTICLE.finditer(texte_complet))
    print(f"  → {len(tous_les_matches)} occurrences de 'الفصل' trouvées")

    # 3) Pré-calculer les marqueurs de page
    tous_marqueurs = list(PATTERN_MARQUEUR.finditer(texte_complet))

    articles = []

    for i, match in enumerate(tous_les_matches):
        numero_article = match.group(2)   # ex: "428", "218-5"
        debut          = match.start()

        # Fin = début de l'article suivant (ou fin du texte)
        fin = tous_les_matches[i + 1].start() if i + 1 < len(tous_les_matches) else len(texte_complet)

        chunk = texte_complet[debut:fin]

        # ── Page réelle (déjà corrigée dans étape_A) ──
        marqueurs_avant = [m for m in tous_marqueurs if m.start() < debut]
        numero_page = int(marqueurs_avant[-1].group(1)) if marqueurs_avant else -1

        # ── Hiérarchie par intervalle (méthode précise) ──
        if structures:
            kitab, juz, bab = trouver_hierarchie(numero_article, structures)
        else:
            # Fallback : proximité textuelle (moins fiable)
            zone = texte_complet[max(0, debut - 1000) : debut]
            livres_m    = list(PATTERN_LIVRE.finditer(zone))
            chapitres_m = list(PATTERN_CHAPITRE.finditer(zone))
            kitab = livres_m[-1].group(0).strip()    if livres_m    else "غير محدد"
            bab   = chapitres_m[-1].group(0).strip() if chapitres_m else "غير محدد"
            juz   = "غير محدد"

        # ── Section (الفرع) : par proximité texte ──
        zone = texte_complet[max(0, debut - 800) : debut]
        sections_m = list(PATTERN_SECTION.finditer(zone))
        section_courante = sections_m[-1].group(0).strip() if sections_m else "غير محدد"

        # ── Nettoyer le contenu ──
        contenu = re.sub(r'\[PAGE:\d+\]', '', chunk)
        # FIX HEADER : supprimer les résidus de header dans les articles multi-pages
        contenu = re.sub(
            r'\n+\s*\d{1,3}\s*\n\s*وحدة\s+الدراسات[^\n]*',
            '',
            contenu
        )
        contenu = contenu.strip()

        articles.append({
            "id"                  : f"fasl_{numero_article}",
            "numero_article"      : numero_article,
            "kitab"               : kitab,
            "juz"                 : juz,
            "bab"                 : bab,
            "section"             : section_courante,
            "page"                : numero_page,
            "contenu"             : contenu,
            # Champ pour les embeddings Phase 2 (RAG)
            "texte_pour_embedding": f"الفصل {numero_article} | {kitab} | {juz} | {bab}\n{contenu}"
        })

    print(f"  → {len(articles)} articles segmentés")
    return articles


# ============================================================
# EXPORT JSON + CSV
# ============================================================

def exporter(articles, json_path, csv_path):
    print("\n[EXPORT] Sauvegarde des fichiers...")

    # JSON — format pour le RAG (Phase 2)
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(articles, f, ensure_ascii=False, indent=2)
    print(f"  ✓ {json_path}")

    # CSV — pour vérification dans Excel
    colonnes = ["id", "numero_article", "kitab", "juz", "bab", "section", "page", "contenu"]
    with open(csv_path, 'w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=colonnes, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(articles)
    print(f"  ✓ {csv_path}")


# ============================================================
# VÉRIFICATION QUALITÉ
# ============================================================

def verifier(articles):
    print("\n[VÉRIFICATION]")

    # Pages inconnues
    sans_page = [a for a in articles if a['page'] == -1]
    print(f"  Articles avec page=-1       : {len(sans_page)}")

    # Articles trop courts (suspects)
    courts = [a for a in articles if len(a['contenu']) < 50]
    print(f"  Articles < 50 chars         : {len(courts)}")
    for a in courts[:5]:
        print(f"    الفصل {a['numero_article']:>6} → {repr(a['contenu'][:60])}")

    # Test الفصل 429 → doit être page 140
    print("\n  ── Test page (الفصل 429 attendu: p.140) ──")
    for a in articles:
        if a['numero_article'] == '429':
            status = "✅" if a['page'] == 140 else f"❌ (attendu 140, obtenu {a['page']})"
            print(f"  Page : {a['page']}  {status}")
            break

    # Test header résiduel → doit être 0
    contamines = [a for a in articles if "وحدة الدراسات" in a.get('contenu', '')]
    status = "✅" if not contamines else "❌"
    print(f"\n  Header résiduel في المحتوى  : {len(contamines)} articles  {status}")
    for a in contamines[:3]:
        print(f"    → الفصل {a['numero_article']}")

    # Statistiques générales
    print(f"\n  ── Statistiques ──")
    print(f"  Total articles              : {len(articles)}")
    longueurs = [len(a['contenu']) for a in articles]
    print(f"  Longueur moyenne            : {int(sum(longueurs)/len(longueurs))} chars")
    print(f"  Min / Max                   : {min(longueurs)} / {max(longueurs)} chars")
    livres = set(a['kitab'] for a in articles)
    print(f"  Livres (كتاب) détectés      : {len(livres)}")
    for l in sorted(livres):
        print(f"    • {l[:60]}")


# ============================================================
# LANCEMENT DU PIPELINE
# ============================================================

print("=" * 55)
print("  JURIS-IA MAROC — Phase 1 (version finale)")
print("=" * 55)

# ÉTAPE 0 : hiérarchie
print("\n[ÉTAPE 0] Extraction de la hiérarchie (كتاب / جزء / باب)...")
structures = extraire_hierarchie(PDF_PATH, SKIP_PAGES)

# ÉTAPES A → C
pages_extraites = etape_A(PDF_PATH, SKIP_PAGES)
pages_propres   = etape_B(pages_extraites)
articles        = etape_C(pages_propres, structures)

# Export + vérification
exporter(articles, JSON_OUTPUT, CSV_OUTPUT)
verifier(articles)

print("\n" + "=" * 55)
print(f"  ✅ TERMINÉ — {len(articles)} articles extraits")
print(f"  📄 {JSON_OUTPUT}  → pour la Phase 2 (RAG)")
print(f"  📊 {CSV_OUTPUT}   → pour vérification Excel")
print("=" * 55)