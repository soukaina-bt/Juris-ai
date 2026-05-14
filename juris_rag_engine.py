# ============================================================
# JURIS-IA MAROC — Interface Web Streamlit
# Lance : streamlit run app.py
# ============================================================

import os
import re
import json
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from collections import defaultdict
from typing import List, Dict, Any, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from rank_bm25 import BM25Okapi
from tqdm.auto import tqdm
from transformers import (
    AutoModel,
    AutoModelForSequenceClassification,
    AutoTokenizer,
)
import chromadb
from groq import Groq


# ============================================================
# CHEMINS LOCAUX WINDOWS
# ============================================================

BASE_DIR = r'C:\Users\HP\Desktop\juris-ia-maroc-groq'

DENSE_MODEL_NAME      = os.getenv('DENSE_MODEL_NAME',      'intfloat/multilingual-e5-base')
RERANKER_MODEL_NAME   = os.getenv('RERANKER_MODEL_NAME',   'BAAI/bge-reranker-v2-m3')
GROQ_API_KEY          = os.getenv('GROQ_API_KEY', '')
GROQ_MODEL_NAME       = os.getenv('GROQ_MODEL_NAME', 'llama-3.3-70b-versatile')
GROQ_MODEL_LLAMA      = 'llama-3.1-8b-instant'
GROQ_MODEL_QWEN       = 'llama-3.3-70b-versatile'
COLLECTION_NAME       = os.getenv('COLLECTION_NAME',       'penal_code_e5_v3')
DB_PATH               = os.getenv('DB_PATH',    os.path.join(BASE_DIR, 'chroma_penal_e5_v3'))
CHUNKS_FILE           = os.getenv('CHUNKS_FILE', os.path.join(BASE_DIR, 'penal_chunks_fixed.json'))

EMBED_BATCH_SIZE  = int(os.getenv('EMBED_BATCH_SIZE', '16'))
MAX_LENGTH        = int(os.getenv('MAX_LENGTH', '512'))
POOL_SIZE         = int(os.getenv('POOL_SIZE', '20'))#40
FINAL_TOP_K       = int(os.getenv('FINAL_TOP_K', '5'))
ARTICLE_POOL_SIZE = int(os.getenv('ARTICLE_POOL_SIZE', '10'))#40
ALPHA             = float(os.getenv('ALPHA', '0.7'))
BETA              = float(os.getenv('BETA', '0.3'))
RRF_K             = int(os.getenv('RRF_K', '30'))#60
DEVICE            = 'cuda' if torch.cuda.is_available() else 'cpu'


# ============================================================
# NORMALISATION ARABE
# ============================================================
ARABIC_DIACRITICS_RE = re.compile(r'[\u064B-\u065F\u0670\u06D6-\u06ED]')
PUNCT_CHARS = '،؛؟!"#$%&\'()*+,\\-./:;<=>?@[\\\\]^_`{|}~'
PUNCT_TRANSLATION = str.maketrans({ch: ' ' for ch in PUNCT_CHARS})
MULTISPACE_RE = re.compile(r'\s+')
TATWEEL_RE = re.compile(r'ـ+')
PREFIXES = ('ال', 'و', 'ف', 'ب', 'ك', 'ل')

LEGAL_SYNONYMS = {
    # ── Minorité / capacité pénale ────────────────────────────────
    # القاصر et الحدث sont de vrais synonymes en droit marocain
    'القاصر':             ['الحدث', 'الأحداث', 'قاصر', 'صغير السن', 'صغر السن'],
    'الحدث':              ['القاصر', 'الأحداث', 'صغير السن', 'صغر السن'],
    'الأحداث':            ['الحدث', 'القاصر', 'صغير السن'],
    'المسؤولية الجنائية': ['غير مسؤول جنائيا', 'مسؤولية ناقصة', 'صغر السن', 'سن الرشد'],

    # ── Responsabilité / poursuite ────────────────────────────────
    # محاسبة et مؤاخذة sont de vrais synonymes (Q003 échouait à cause de ça)
    # FIX doublon : une seule clé مؤاخذة (l'ancienne était écrasée silencieusement)
    'محاسبة':  ['مؤاخذة', 'المساءلة', 'المتابعة الجنائية', 'العقاب', 'مواخذة'],
    'مؤاخذة':  ['محاسبة', 'المساءلة', 'المتابعة الجنائية', 'العقاب', 'مواخذه'],

    # ── Incrimination ─────────────────────────────────────────────
    'معاقب عليه':  ['يعد جريمة', 'منصوص عليه', 'مجرم', 'بصريح القانون'],
    'غير معاقب عليه': ['لا يعد جريمة', 'غير مجرم', 'لا عقوبة عليه', 'لا عقاب'],

    # ── Infractions — NE PAS mélanger les catégories (faux amis) ─
    # جناية / جنحة / مخالفة sont trois catégories DISTINCTES en droit marocain :
    #   جناية  = crime      (la plus grave)
    #   جنحة   = délit      (intermédiaire)
    #   مخالفة = contravention (la moins grave)
    # → On n'ajoute que les variantes morphologiques du même mot, pas les catégories voisines
    'جناية':    ['الجنايات', 'جنائي', 'الجناية'],
    'جنحة':     ['الجنح', 'الجنحة'],
    'مخالفة':   ['المخالفات', 'المخالفة'],

    # ── Violence / contrainte ─────────────────────────────────────
    'عنف':      ['الإكراه', 'الضرب', 'استعمال العنف', 'التهديد'],
    'إكراه':    ['العنف', 'التهديد', 'الإجبار'],

    # ── Vol ───────────────────────────────────────────────────────
    'سرقة':     ['السرقة', 'سارق', 'أخذ مال الغير'],
    # اختلاس = détournement de fonds (infraction différente du vol simple) → retiré

    # ── Exemption / irresponsabilité ──────────────────────────────
    'إعفاء':    ['الإعفاء', 'سقوط العقوبة', 'انعدام المسؤولية'],

    # ── Permission / licéité ─────────────────────────────────────
    'يجوز':     ['يسوغ', 'مسموح', 'مباح'],
}


def normalize_spaces(text: str) -> str:
    text = str(text or '').replace('\u00a0', ' ')
    text = MULTISPACE_RE.sub(' ', text)
    return text.strip()


def normalize_arabic(text: str, lexical: bool = False) -> str:
    text = normalize_spaces(text)
    text = unicodedata.normalize('NFKC', text)
    text = TATWEEL_RE.sub('', text)
    text = ARABIC_DIACRITICS_RE.sub('', text)
    replacements = {
        'أ': 'ا', 'إ': 'ا', 'آ': 'ا',
        'ؤ': 'و', 'ئ': 'ي',
        'ى': 'ي',
    }
    for src, dst in replacements.items():
        text = text.replace(src, dst)
    if lexical:
        text = text.replace('ة', 'ه')
    return normalize_spaces(text)


def strip_punctuation(text: str) -> str:
    text = text.translate(PUNCT_TRANSLATION)
    text = re.sub(r'[^\w\s\u0600-\u06FF]', ' ', text)
    return normalize_spaces(text)


def decompose_light_prefixes(token: str) -> List[str]:
    forms = {token}
    for prefix in PREFIXES:
        if token.startswith(prefix) and len(token) > len(prefix) + 2:
            forms.add(token[len(prefix):])
    if token.startswith('لل') and len(token) > 4:
        forms.add(token[1:])
        forms.add(token[2:])
    return [f for f in forms if len(f) > 1]


def tokenize_arabic(text: str) -> List[str]:
    text = normalize_arabic(text, lexical=True)
    text = strip_punctuation(text)
    tokens: List[str] = []
    for tok in text.split():
        if len(tok) <= 1:
            continue
        tokens.extend(decompose_light_prefixes(tok))
    return tokens


# ============================================================
# CORRECTION 1 : expand_legal_query
#
# Problème A (ancien) : deux boucles → doublons de synonymes
# Problème B : matching ratait pour محاسبة car
#   normalize_arabic(lexical=False) ne convertit pas ة→ه,
#   donc la clé 'محاسبة' ne matchait pas toujours la requête.
#
# Solution : comparer clé ET question après normalisation LEXICALE
#   (ة→ه, hamza unifiée) pour un matching robuste.
# ============================================================
def expand_legal_query(query: str) -> str:
    # Normalisation lexicale de la requête : ة→ه, hamza unifiée, sans diacritiques
    q_lex = normalize_arabic(query, lexical=True)

    expanded = [query]
    matched_keys: set = set()

    for key, values in LEGAL_SYNONYMS.items():
        # Normaliser la clé de la même façon pour comparer
        key_lex = normalize_arabic(key, lexical=True)

        # Matching : clé normalisée présente dans la requête normalisée ?
        # On teste aussi token par token pour les clés multi-mots
        key_in_query = (
            key_lex in q_lex
            or any(tok in q_lex.split() for tok in key_lex.split() if len(tok) > 2)
        )

        if key_in_query and key_lex not in matched_keys:
            matched_keys.add(key_lex)
            expanded.extend(values)

    # Déduplication — conserver l'ordre, supprimer les doublons exacts
    seen: set = set()
    final_terms: List[str] = []
    for item in expanded:
        item = normalize_spaces(item)
        if item and item not in seen:
            seen.add(item)
            final_terms.append(item)

    return ' '.join(final_terms)


def safe_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except Exception:
        return default


# ============================================================
# PREPARATION DES CHUNKS
# ============================================================

CANDIDATE_CHUNK_FILES = [
    CHUNKS_FILE,
    os.path.join(BASE_DIR, 'penal_chunks_fixed.json'),
    os.path.join(BASE_DIR, 'penal_chunks.json'),
    'penal_chunks_fixed.json',
    'penal_chunks.json',
]


def resolve_first_existing(paths: List[str]) -> str:
    for p in paths:
        if p and os.path.exists(p):
            return p
    raise FileNotFoundError(
        f'Impossible de trouver le fichier de chunks.\n'
        f'Place penal_chunks_fixed.json dans : {BASE_DIR}\n'
        f'Chemins testés : {paths}'
    )


def sanitize_metadata(md: Dict[str, Any]) -> Dict[str, Any]:
    clean = {}
    for k, v in md.items():
        if v is None:
            continue
        if isinstance(v, (str, int, float, bool)):
            clean[k] = v
        else:
            clean[k] = str(v)
    return clean


def build_search_text(chunk: Dict[str, Any]) -> str:
    article_num = chunk.get('article_num') or chunk.get('num') or 'غير محدد'
    livre   = chunk.get('livre')   or 'غير محدد'
    partie  = chunk.get('partie')  or 'غير محدد'
    porte   = chunk.get('porte')   or 'غير محدد'
    branche = chunk.get('branche') or 'غير محدد'
    page    = chunk.get('page')    or 'غير محدد'
    text    = chunk.get('text')    or chunk.get('contenu') or ''
    return (
        f'رقم الفصل: {article_num} | '
        f'الكتاب: {livre} | '
        f'الجزء: {partie} | '
        f'الباب: {porte} | '
        f'الفرع: {branche} | '
        f'الصفحة: {page} | '
        f'النص: {text}'
    )


def prepare_chunks(raw_chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    prepared = []
    for c in raw_chunks:
        item = dict(c)
        item['article_num'] = item.get('article_num') or item.get('num') or 'غير محدد'
        item['text'] = normalize_spaces(item.get('text') or item.get('contenu') or '')
        item['chunk_index'] = safe_int(item.get('chunk_index', 1), 1)
        item['chunk_count_in_article'] = safe_int(item.get('chunk_count_in_article', 1), 1)
        item['search_text'] = item.get('search_text') or build_search_text(item)
        item['bm25_text'] = ' '.join([
            str(item['article_num']),
            str(item.get('livre') or ''),
            str(item.get('partie') or ''),
            str(item.get('porte') or ''),
            str(item.get('branche') or ''),
            item['text'],
        ]).strip()
        item['norm_text'] = normalize_arabic(item['text'], lexical=False)
        item['norm_bm25_text'] = normalize_arabic(item['bm25_text'], lexical=True)
        item['chunk_id'] = item.get('chunk_id') or f"{item['article_num']}__chunk_{item['chunk_index']:03d}"
        prepared.append(item)
    return prepared


def load_chunks(chunks_file: Optional[str] = None) -> Tuple[str, List[Dict[str, Any]]]:
    path = chunks_file or resolve_first_existing(CANDIDATE_CHUNK_FILES)
    with open(path, 'r', encoding='utf-8') as f:
        raw_chunks = json.load(f)
    return path, prepare_chunks(raw_chunks)


def build_article_map(chunks: List[Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
    article_map: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for chunk in chunks:
        article_map[str(chunk['article_num'])].append(chunk)
    for article_num in article_map:
        article_map[article_num] = sorted(
            article_map[article_num],
            key=lambda x: safe_int(x.get('chunk_index', 1), 1),
        )
    return dict(article_map)


def rebuild_full_article(article_num: str, article_map: Dict[str, List[Dict[str, Any]]]) -> Dict[str, Any]:
    parts = article_map.get(str(article_num), [])
    if not parts:
        return {
            'article_num': str(article_num),
            'article_text': '',
            'article_search': '',
            'supporting_chunks': [],
            'page': None,
            'livre': None,
            'partie': None,
            'porte': None,
            'branche': None,
            'chunk_count': 0,
        }
    ordered_parts = sorted(parts, key=lambda x: safe_int(x.get('chunk_index', 1), 1))
    article_text   = '\n'.join(p.get('text', '') for p in ordered_parts if p.get('text'))
    article_search = '\n'.join(p.get('search_text') or build_search_text(p) for p in ordered_parts if p.get('text'))
    pages = [safe_int(p.get('page'), 10**9) for p in ordered_parts if p.get('page') is not None]
    first = ordered_parts[0]
    return {
        'article_num': str(article_num),
        'page': min(pages) if pages else first.get('page'),
        'livre': first.get('livre'),
        'partie': first.get('partie'),
        'porte': first.get('porte'),
        'branche': first.get('branche'),
        'article_text': article_text,
        'article_search': article_search,
        'supporting_chunks': ordered_parts,
        'chunk_count': len(ordered_parts),
    }


# ============================================================
# MODELES
# ============================================================
class E5Embedder:
    def __init__(self, model_name: str = DENSE_MODEL_NAME, max_length: int = MAX_LENGTH, device: str = DEVICE):
        self.model_name = model_name
        self.max_length = max_length
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name)
        self.model.to(self.device)
        self.model.eval()

    @staticmethod
    def mean_pooling(last_hidden_state, attention_mask):
        mask = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
        return torch.sum(last_hidden_state * mask, 1) / torch.clamp(mask.sum(1), min=1e-9)

    def _encode(self, texts: List[str], batch_size: int = EMBED_BATCH_SIZE):
        batches = []
        with torch.no_grad():
            for i in tqdm(range(0, len(texts), batch_size), desc='Encoding', leave=False):
                batch = texts[i:i + batch_size]
                inputs = self.tokenizer(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors='pt',
                )
                inputs = {k: v.to(self.device) for k, v in inputs.items()}
                outputs = self.model(**inputs)
                pooled = self.mean_pooling(outputs.last_hidden_state, inputs['attention_mask'])
                normed = F.normalize(pooled, p=2, dim=1)
                batches.append(normed.cpu().numpy())
        return np.vstack(batches)

    def encode_passages(self, texts: List[str]):
        return self._encode([f'passage: {normalize_spaces(t)}' for t in texts])

    def encode_query(self, query: str):
        return self._encode([f'query: {normalize_spaces(query)}'])[0]


class CrossEncoderReranker:
    def __init__(self, model_name: str = RERANKER_MODEL_NAME, device: str = DEVICE, max_length: int = 512):
        self.model_name = model_name
        self.device = device
        self.max_length = max_length
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
        self.model.to(self.device)
        self.model.eval()

    def score(self, query: str, docs: List[str], batch_size: int = 8) -> List[float]:
        scores = []
        with torch.no_grad():
            for i in tqdm(range(0, len(docs), batch_size), desc='Reranking', leave=False):
                batch_docs = docs[i:i + batch_size]
                pairs = [[query, d] for d in batch_docs]
                inputs = self.tokenizer(
                    pairs,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors='pt',
                )
                inputs = {k: v.to(self.device) for k, v in inputs.items()}
                logits = self.model(**inputs).logits
                if logits.ndim == 2 and logits.shape[1] == 1:
                    batch_scores = logits.squeeze(-1)
                else:
                    batch_scores = logits[:, 0]
                scores.extend(batch_scores.detach().cpu().float().tolist())
        return scores


# ============================================================
# GROQ GENERATOR
# ============================================================
class GroqGenerator:
    """Génère une réponse via l'API Groq — aucun modèle téléchargé en local."""

    def __init__(self, api_key: str = GROQ_API_KEY, model_name: str = GROQ_MODEL_NAME):
        if not api_key:
            raise ValueError(
                "Clé API Groq manquante. "
                "Définissez la variable d'environnement GROQ_API_KEY ou entrez-la dans la sidebar."
            )
        self.client = Groq(api_key=api_key)
        self.model_name = model_name

    def answer(self, query: str, articles: List[Dict[str, Any]], max_new_tokens: int = 1200) -> str:
        if not articles:
            return 'لم يتم العثور على مواد قانونية كافية للإجابة.'

        context_blocks = []
        for art in articles[:4]:
            context_blocks.append(
                f"الفصل {art['article_num']}:\n{art['article_text']}"
            )
        context = '\n\n'.join(context_blocks)

        prompt = (
    'أنت مساعد قانوني مغربي متخصص في القانون الجنائي المغربي.\n\n'
    'قواعد الإجابة الصارمة:\n'
    '- اعتمد فقط على النصوص القانونية المرفقة، لا تخترع أي معلومة.\n'
    '- لا تنسخ النصوص القانونية حرفيا، بل لخّصها وفسّرها بأسلوبك.\n'
    '- كن موجزا ومنظما: جواب كامل في 150 إلى 250 كلمة فقط.\n'
    '- اذكر أرقام الفصول بين قوسين عند الإشارة إليها، مثال: (ف. 507).\n'
    '- أنهِ بجملة تنبيه قصيرة بأن الجواب لا يغني عن استشارة محامٍ.\n\n'
    f'السؤال: {query}\n\n'
    f'النصوص القانونية:\n{context}\n\n'
    'الجواب:'
)

        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=[
                {'role': 'system', 'content': 'أنت مساعد قانوني مغربي دقيق. تجيب بإيجاز وتحليل، ولا تنسخ النصوص حرفيا.'},
                {'role': 'user', 'content': prompt},
            ],
            max_tokens=max_new_tokens,
            temperature=0.1,
        )
        return response.choices[0].message.content.strip()


# ============================================================
# INDEXATION / RECHERCHE
# ============================================================
def get_chroma_client(db_path: str):
    Path(db_path).mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=db_path)


def get_or_create_collection(client, name: str):
    try:
        return client.get_collection(name)
    except Exception:
        return client.create_collection(name=name, metadata={'hnsw:space': 'cosine'})


def build_or_refresh_chroma(collection, chunks: List[Dict[str, Any]], embedder: E5Embedder, force_reindex: bool = False):
    if force_reindex:
        try:
            collection.delete(where={})
        except Exception:
            pass
    else:
        current_count = collection.count()
        if current_count == len(chunks):
            print(f'✅ Chroma déjà prêt : {current_count} documents')
            return

    ids   = [c['chunk_id']     for c in chunks]
    docs  = [c['search_text']  for c in chunks]
    metas = [sanitize_metadata({
        'article_num': c.get('article_num'),
        'page': c.get('page'),
        'livre': c.get('livre'),
        'partie': c.get('partie'),
        'porte': c.get('porte'),
        'branche': c.get('branche'),
        'chunk_index': c.get('chunk_index'),
        'chunk_count_in_article': c.get('chunk_count_in_article'),
        'text': c.get('text'),
        'search_text': c.get('search_text'),
    }) for c in chunks]

    embeddings = embedder.encode_passages(docs)

    for i in tqdm(range(0, len(chunks), 128), desc='Upsert Chroma'):
        collection.upsert(
            ids=ids[i:i+128],
            documents=docs[i:i+128],
            metadatas=metas[i:i+128],
            embeddings=embeddings[i:i+128].tolist(),
        )
    print(f'✅ Indexation terminée : {collection.count()} documents')


def build_bm25_index(chunks: List[Dict[str, Any]]):
    tokenized = [tokenize_arabic(c['norm_bm25_text']) for c in chunks]
    return BM25Okapi(tokenized)


@dataclass
class SearchConfig:
    pool_size:         int   = POOL_SIZE
    final_top_k:       int   = FINAL_TOP_K
    article_pool_size: int   = ARTICLE_POOL_SIZE
    alpha:             float = ALPHA
    beta:              float = BETA
    rrf_k:             int   = RRF_K


class JurisRAGEngine:
    def __init__(
        self,
        chunks_file: Optional[str] = None,
        db_path: str = DB_PATH,
        collection_name: str = COLLECTION_NAME,
        dense_model_name: str = DENSE_MODEL_NAME,
        reranker_model_name: str = RERANKER_MODEL_NAME,
        groq_api_key: str = GROQ_API_KEY,
        groq_model_name: str = GROQ_MODEL_NAME,
        force_reindex: bool = False,
        enable_generation: bool = False,
    ):
        self.chunks_file, self.chunks = load_chunks(chunks_file)
        self.article_map = build_article_map(self.chunks)
        self.embedder  = E5Embedder(model_name=dense_model_name)
        self.reranker  = CrossEncoderReranker(model_name=reranker_model_name)
        self.generator = GroqGenerator(api_key=groq_api_key, model_name=groq_model_name) if enable_generation else None
        self.client     = get_chroma_client(db_path)
        self.collection = get_or_create_collection(self.client, collection_name)
        build_or_refresh_chroma(self.collection, self.chunks, self.embedder, force_reindex=force_reindex)
        self.bm25_index = build_bm25_index(self.chunks)

    @staticmethod
    def make_row(chunk: Dict[str, Any], dist: Optional[float] = None, bm25_score: Optional[float] = None):
        return {
            'id': chunk['chunk_id'],
            'article_num': str(chunk.get('article_num')),
            'page': chunk.get('page'),
            'livre': chunk.get('livre'),
            'partie': chunk.get('partie'),
            'porte': chunk.get('porte'),
            'branche': chunk.get('branche'),
            'chunk_index': safe_int(chunk.get('chunk_index', 1), 1),
            'chunk_count_in_article': safe_int(chunk.get('chunk_count_in_article', 1), 1),
            'text': chunk.get('text'),
            'search_text': chunk.get('search_text'),
            'distance': dist,
            'semantic_score': None if dist is None else 1.0 - float(dist),
            'bm25_score': bm25_score,
        }

    def semantic_search(self, query: str, pool_size: int = POOL_SIZE):
        q_emb = self.embedder.encode_query(query).tolist()
        raw = self.collection.query(
            query_embeddings=[q_emb],
            n_results=pool_size,
            include=['documents', 'metadatas', 'distances'],
        )
        results = []
        documents = raw.get('documents', [[]])[0]
        for idx, doc, meta, dist in zip(raw['ids'][0], documents, raw['metadatas'][0], raw['distances'][0]):
            chunk = {
                'chunk_id': idx,
                'article_num': meta.get('article_num'),
                'page': meta.get('page'),
                'livre': meta.get('livre'),
                'partie': meta.get('partie'),
                'porte': meta.get('porte'),
                'branche': meta.get('branche'),
                'chunk_index': meta.get('chunk_index'),
                'chunk_count_in_article': meta.get('chunk_count_in_article'),
                'text': meta.get('text'),
                'search_text': meta.get('search_text') or doc,
            }
            results.append(self.make_row(chunk, dist=dist))
        return results

    def lexical_search(self, query: str, pool_size: int = POOL_SIZE):
        expanded_query = expand_legal_query(query)
        query_tokens   = tokenize_arabic(expanded_query)
        scores         = self.bm25_index.get_scores(query_tokens)
        top_idx        = np.argsort(scores)[::-1][:pool_size]
        return [self.make_row(self.chunks[i], bm25_score=float(scores[i])) for i in top_idx]

    @staticmethod
    def weighted_rrf(semantic_results, lexical_results, alpha=ALPHA, beta=BETA, k=RRF_K, top_k=POOL_SIZE):
        scores = defaultdict(float)
        meta   = {}
        for rank, row in enumerate(semantic_results, start=1):
            scores[row['id']] += alpha * (1.0 / (k + rank))
            meta[row['id']] = dict(row)
        for rank, row in enumerate(lexical_results, start=1):
            scores[row['id']] += beta * (1.0 / (k + rank))
            if row['id'] not in meta:
                meta[row['id']] = dict(row)
            else:
                meta[row['id']]['bm25_score'] = row.get('bm25_score')
                if not meta[row['id']].get('text'):
                    meta[row['id']]['text'] = row.get('text')
        ranked_ids = sorted(scores.keys(), key=lambda x: scores[x], reverse=True)
        fused = []
        for doc_id in ranked_ids[:top_k]:
            row = dict(meta[doc_id])
            row['hybrid_score'] = scores[doc_id]
            fused.append(row)
        return fused

    def build_article_candidate(self, article_num: str, matched_rows: List[Dict[str, Any]]) -> Dict[str, Any]:
        article      = rebuild_full_article(article_num, self.article_map)
        best_hybrid  = max((row.get('hybrid_score', 0.0) for row in matched_rows), default=0.0)
        best_semantic = max((row.get('semantic_score', float('-inf')) for row in matched_rows if row.get('semantic_score') is not None), default=None)
        best_bm25    = max((row.get('bm25_score', float('-inf')) for row in matched_rows if row.get('bm25_score') is not None), default=None)
        matched_chunks = sorted(matched_rows, key=lambda r: (-(r.get('hybrid_score') or 0.0), safe_int(r.get('chunk_index', 1), 1)))
        article['matched_chunks']        = matched_chunks
        article['best_chunk_text']       = matched_chunks[0].get('text') if matched_chunks else ''
        article['initial_hybrid_score']  = float(best_hybrid)
        article['best_semantic_score']   = None if best_semantic is None else float(best_semantic)
        article['best_bm25_score']       = None if best_bm25 is None else float(best_bm25)
        return article

    def collect_article_candidates(self, fused_rows: List[Dict[str, Any]], article_pool_size: int = ARTICLE_POOL_SIZE):
        grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for row in fused_rows:
            grouped[str(row.get('article_num'))].append(row)
        candidates = [self.build_article_candidate(article_num, rows) for article_num, rows in grouped.items()]
        candidates.sort(key=lambda x: x.get('initial_hybrid_score', 0.0), reverse=True)
        return candidates[:article_pool_size]

    def rerank_articles(self, query: str, article_candidates: List[Dict[str, Any]], final_top_k: int = FINAL_TOP_K):
        docs = [a['article_search'] or a['article_text'] for a in article_candidates]
        rerank_scores = self.reranker.score(query, docs) if docs else []
        for article, score in zip(article_candidates, rerank_scores):
            article['rerank_score'] = float(score)
            article['final_score']  = float(score) + 0.20 * article.get('initial_hybrid_score', 0.0)
        article_candidates.sort(key=lambda x: x.get('final_score', x.get('initial_hybrid_score', 0.0)), reverse=True)
        return article_candidates[:final_top_k]

    # ============================================================
    # CORRECTION 2 : search_penal_code
   
    # Après : rerank_articles(query, ...)   — le reranker reçoit la
    #         question originale propre ; l'expansion reste uniquement
    #         dans lexical_search() via expand_legal_query()
    # ============================================================
    def search_penal_code(self, query: str, config: Optional[SearchConfig] = None, verbose: bool = False):
        config = config or SearchConfig()

        # E5 : requête originale (le modèle comprend la sémantique)
        sem = self.semantic_search(query, pool_size=config.pool_size)

        # BM25 : expansion en interne via lexical_search → expand_legal_query()
        lex = self.lexical_search(query, pool_size=config.pool_size)

        fused = self.weighted_rrf(
            sem, lex,
            alpha=config.alpha, beta=config.beta,
            k=config.rrf_k, top_k=config.pool_size,
        )
        article_candidates = self.collect_article_candidates(
            fused, article_pool_size=config.article_pool_size
        )

        # ✅ Le reranker reçoit la question originale, pas les synonymes
        reranked = self.rerank_articles(query, article_candidates, final_top_k=config.final_top_k)

        debug = {
            'semantic': sem,
            'lexical': lex,
            'fused_chunks': fused,
            'article_candidates': article_candidates,
            'expanded_query': expand_legal_query(query),  # conservé pour debug/affichage uniquement
        }
        return reranked, debug

    def answer_query(self, query: str, config: Optional[SearchConfig] = None) -> Dict[str, Any]:
        articles, debug = self.search_penal_code(query, config=config, verbose=False)
        answer_text = None
        if self.generator is not None:
            answer_text = self.generator.answer(query, articles)
        return {
            'query': query,
            'answer': answer_text,
            'articles': articles,
            'debug': debug,
        }