"""
retrieval.py
============
Arama ve yanıt üretimi mantığı. Streamlit'ten bağımsızdır; hem `app.py`
(arayüz) hem `ask.py` (komut satırı) bu modülü kullanır.

Temel ilke: asistan YALNIZCA mevzuat metinlerinden yanıt verir.
    * Yanıt, bulunan maddenin kendi cümlelerinden alıntılanır (varsayılan) ya da
      yerel LLM'e yalnızca bulunan maddeler verilip her cümlede madde atfı istenir.
    * Soru mevzuatta karşılık bulmazsa (bkz. is_in_scope) en yakın madde yanıt
      diye sunulmaz; "mevzuatta bulamadım" denir ve LLM hiç çağrılmaz.
    * LLM yanıtı geçerli bir kaynak numarası içermiyorsa reddedilir, alıntıya dönülür.

Akış:
    1. Soru, yerel embedding modeliyle vektörleştirilir; FAISS'te pasaj araması yapılır.
    2. Kök tabanlı BM25 ile kelimesi geçen maddeler de aday havuzuna eklenir.
    3. Hibrit skor: %70 semantik + %30 anahtar kelime (BM25 + başlık eşleşmesi).
    4. Kapsam kontrolü, ardından yanıt: alıntı (varsayılan) ya da Ollama ile yerel LLM.
"""

from __future__ import annotations

import json
import math
import os
import re
import urllib.error
import urllib.request
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from data_processor import tr_title

# ==============================================================================
# Ayarlar
# ==============================================================================

TOP_K_PASSAGES = 150    # FAISS'ten çekilecek pasaj sayısı
TOP_K_CANDIDATES = 40   # semantik aramadan gelen madde adayı
LEXICAL_CANDIDATES = 20 # BM25'ten eklenen madde adayı
TOP_N_RESULTS = 5       # Kullanıcıya gösterilecek en fazla kaynak
SEMANTIC_WEIGHT = 0.7
UNNUMBERED_PENALTY = 0.9  # madde numarası olmayan parçaların skor çarpanı
INTENT_WEIGHT = 0.05      # soru türü ipuçlarının ("ne zaman" -> yarıyıl, tatil...) küçük katkısı
KEYWORD_WEIGHT = 0.3
# --- "Yalnızca mevzuattan yanıt" eşikleri ---------------------------------
# Soru, en iyi madde şu iki koşuldan birini sağlarsa kapsam içi sayılır:
#   * semantik benzerlik >= STRONG_SEMANTIC, ya da
#   * sorunun anahtar kelimelerinin (IDF ağırlıklı) en az MIN_COVERAGE kadarı
#     maddede geçiyor VE semantik benzerlik >= MIN_SEMANTIC.
# Aksi halde en yakın madde yanıt diye sunulmaz, "bulamadım" denir. Değerleri `python ask.py --eval` çıktısına bakarak ayarlayın.
MIN_COVERAGE = float(os.environ.get("MEVZUAT_MIN_COVERAGE", "0.5"))
MIN_SEMANTIC = float(os.environ.get("MEVZUAT_MIN_SEMANTIC", "0.35"))
STRONG_SEMANTIC = float(os.environ.get("MEVZUAT_STRONG_SEMANTIC", "0.6"))

NOT_FOUND_MESSAGE = (
    "Bu sorunun yanıtını yüklü mevzuat metinlerinde bulamadım. "
    "Asistan yalnızca İstanbul Gedik Üniversitesi yönetmelik ve yönergelerindeki "
    "maddelere dayanarak yanıt verir; genel bilgi ya da tahminle yanıt üretmez."
)

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "qwen2.5:3b")

TURKISH_STOPWORDS = {
    "ve", "veya", "ile", "bir", "bu", "şu", "o", "de", "da", "mi", "mı", "mu", "mü",
    "için", "gibi", "ne", "nasıl", "kaç", "hangi", "nedir", "midir", "mıdır", "olan", "olarak",
    "ben", "sen", "biz", "siz", "onlar", "acaba", "lütfen", "hakkında", "konusunda",
    "var", "yok", "kadar", "göre", "diye", "eğer", "ama", "fakat", "çünkü", "ise",
    "neler", "nelerdir", "nereye", "nerede", "kim", "kimdir", "kimler", "zaman", "ne zaman",
    "olur", "olmalı", "gerekir", "gerekiyor", "yapılır", "edilir", "mümkün", "müdür", "midir",
    "alabilir", "alabilirler", "yapabilir", "girebilir", "verilir", "olabilir", "istiyorum",
    "neresi", "neresidir", "nedir", "bugün", "yarın", "şimdi",
    "yapar", "yaparlar", "yapılır", "yapmak", "yapması", "yapmalı", "olur", "eder", "sürer",
}

# Neredeyse her dökümanda geçtiği için ayırt edici olmayan kökler
STOP_STEMS = {"univer", "gedik", "istanb", "ogrenc", "madde", "yonerg", "yoneti", "hakkin", "gerekl", "egitim", "egiti"}

# Kullanıcının günlük ifadelerini, dökümanlarda geçen terimlerle eşleştiren
# genişletme sözlüğü. Anahtarlar normalize edilmiş köklerdir.
DOMAIN_SYNONYMS: Dict[str, List[str]] = {
    "mühendis": ["mühendislik"],
    "mimar": ["mimarlık", "tasarım"],
    "staj": ["staj", "işletmede"],
    "burs": ["burs", "bursluluk", "indirim"],
    "disiplin": ["disiplin", "ceza", "soruşturma"],
    "sınav": ["sınav", "final", "bütünleme", "ara sınav", "mazeret"],
    "bütünleme": ["bütünleme", "sınav"],
    "kayıt": ["kayıt", "kayıt yenileme", "kayıt dondurma"],
    "engelli": ["engelli", "engelsiz"],
    "yatay": ["yatay geçiş"],
    "çift": ["çift ana dal", "yan dal"],
    "yandal": ["yan dal"],
    "yaz": ["yaz", "öğretimi"],
    "izin": ["izin", "yıllık izin", "mazeret izni"],
    "tez": ["tez", "lisansüstü", "yüksek lisans", "doktora"],
    "yüksek lisans": ["lisansüstü", "yüksek lisans"],
    "doktora": ["lisansüstü", "doktora"],
    "diploma": ["diploma", "mezuniyet"],
    "mezun": ["mezuniyet", "diploma"],
    "kulüp": ["öğrenci kulüpleri", "kulüp"],
    "kütüphane": ["kütüphane", "ödünç"],
    "hazırlık": ["yabancı dil", "hazırlık"],
    "ingilizce": ["yabancı", "hazırlık"],
}


# Sık kullanılan kısaltmalar: soru içinde açılımlarıyla değiştirilir
ABBREVIATIONS = {
    "müh": "mühendislik", "muh": "mühendislik", "myo": "meslek yüksekokulu",
    "fak": "fakülte", "böl": "bölüm", "ydyo": "yabancı diller yüksekokulu",
    "gno": "genel not ortalaması", "ytü": "", "çap": "çift ana dal",
}

# Soru türü -> yanıt cümlesinde aranacak ipuçları. Bu kökler soru kelimesi
# gibi davranmaz (kapsama hesabına girmez); yalnızca sıralamaya ve yanıt
# cümlesinin seçimine küçük bir katkı verir. Örn. "ne zaman" sorusunda
# "yarıyıl tatili", "güz ve bahar" geçen cümle öne çıkar.
QUESTION_INTENTS = [
    (r"\bne zaman\b|\bhangi (?:dönem|tarih|ay|yarıyıl)|\bzamanı\b",
     ["dönem", "yarıyıl", "tatil", "tarih", "güz", "bahar", "sonra", "önce", "itibaren", "zaman", "dışında"]),
    (r"\bkaç\b|\bne kadar\b|\bsüre(?:si)?\b|\ben az\b|\ben fazla\b",
     ["gün", "hafta", "ay", "yıl", "süre", "kredi", "fazla", "az"]),
    (r"\bnasıl\b|\bnereye\b|\bbaşvur",
     ["başvur", "dilekçe", "form", "teslim", "onay"]),
]


def expand_abbreviations(query: str) -> str:
    def repl(m: re.Match) -> str:
        return ABBREVIATIONS.get(m.group(0).lower(), m.group(0)) or m.group(0)
    return re.sub(r"[a-zA-ZçğıöşüÇĞİÖŞÜ]+", repl, query)


def intent_stems(query: str) -> List[str]:
    q = query.lower()
    out: List[str] = []
    for pattern, words in QUESTION_INTENTS:
        if re.search(pattern, q):
            out.extend(stem(w) for w in words)
    return out


# ==============================================================================
# Metin yardımcıları
# ==============================================================================

_TR_MAP = str.maketrans("çğıöşüâîûÇĞİIÖŞÜÂÎÛ", "cgiosuaiuCGIIOSUAIU")


def normalize_tr(text: str) -> str:
    """Türkçe harf/büyük-küçük farklarını sadeleştirir (ı→i, ş→s, ...)."""
    return text.translate(_TR_MAP).lower()


def stem(token: str) -> str:
    """
    Çok basit kök bulma. Türkçe sondan eklemeli olduğu için kelimenin
    başını kök kabul ederiz: son 2 harf atılır, kök 4-6 harf arasında tutulur.
        "stajın" -> "staj", "süresi" -> "sure", "kütüphaneden" -> "kutuph"
    """
    t = normalize_tr(token)
    return t[: min(6, max(4, len(t) - 2))]


def tokenize(text: str) -> List[str]:
    return re.findall(r"[a-zA-ZçğıöşüÇĞİÖŞÜâîû]+", text)


def extract_keywords(query: str) -> List[List[str]]:
    """
    Sorudaki anlamlı kelimeleri kök gruplarına çevirir. Her grup, bir soru
    kelimesini ve DOMAIN_SYNONYMS'teki karşılıklarını içerir; gruptaki
    köklerden biri geçerse o kelime "eşleşti" sayılır. Böylece eş anlamlı
    genişletme, skoru seyreltmeden eşleşme ihtimalini artırır.
    """
    query = expand_abbreviations(re.sub(r"['’][a-zA-ZçğıöşüÇĞİÖŞÜ]+", "", query))  # "Türkiye'nin" -> "Türkiye"
    words = [w for w in tokenize(query.lower()) if w not in TURKISH_STOPWORDS and len(w) > 2]
    groups: Dict[str, List[str]] = {}
    for w in words:
        s = stem(w)
        if s not in STOP_STEMS:
            groups.setdefault(s, [s])
    for key, expansions in DOMAIN_SYNONYMS.items():
        key_stems = [stem(t) for t in tokenize(key)]
        for g, members in groups.items():
            if g in key_stems:
                for e in expansions:
                    for t in tokenize(e):
                        st_ = stem(t)
                        if len(t) > 2 and st_ not in members:
                            members.append(st_)
    return list(groups.values())


def keyword_labels(keywords: Sequence[Sequence[str]]) -> List[str]:
    """Arayüzde göstermek için her grubun ilk (asıl) kökü."""
    return [g[0] for g in keywords]


def _contains_stem(haystack_norm: str, kw_stem: str) -> bool:
    return re.search(rf"(?<![a-z]){re.escape(kw_stem)}", haystack_norm) is not None


def _group_hit(haystack_norm: str, group: Sequence[str]) -> bool:
    return any(_contains_stem(haystack_norm, k) for k in group)


# ==============================================================================
# Embedding için metin hazırlama (pasajlar)
# ==============================================================================

# paraphrase-multilingual-MiniLM-L12-v2 en fazla 128 token okur; daha uzun
# metinlerin geri kalanı sessizce kesilir. Bu yüzden her madde, embedding için
# ~PASSAGE_CHARS karakterlik pasajlara bölünür ve her pasajın başına kısa
# döküman adı + madde başlığı eklenir. Arama pasajlar üzerinde yapılır, sonuç
# maddeye (chunk) geri bağlanır: maddenin skoru = en iyi pasajının skoru.
PASSAGE_CHARS = 320

_TITLE_NOISE = re.compile(r"^(?:T\.?\s?C\.?\s+)?(?:İSTANBUL\s+)?GEDİK\s+ÜNİVERSİTESİ\s*", re.IGNORECASE)


def tr_lower(text: str) -> str:
    """Türkçeye uygun küçük harfe çevirme (I -> ı, İ -> i)."""
    return text.replace("I", "ı").replace("İ", "i").lower()


def short_title(chunk: Dict[str, Any]) -> str:
    """'İSTANBUL GEDİK ÜNİVERSİTESİ PSİKOLOJİ BÖLÜMÜ STAJ YÖNERGESİ' -> 'psikoloji bölümü staj yönergesi'"""
    title = _TITLE_NOISE.sub("", chunk.get("document_title") or "").strip()
    return tr_lower(title) if title.isupper() else title


def display_title(chunk: Dict[str, Any]) -> str:
    """Okunur döküman adı: 'Mühendislik Fakültesi Staj Yönergesi'"""
    title = _TITLE_NOISE.sub("", chunk.get("document_title") or "").strip() or chunk.get("source_file", "")
    return tr_title(title) if title.isupper() else title


def display_madde_title(chunk: Dict[str, Any]) -> str:
    mt = (chunk.get("madde_title") or "").strip()
    return tr_title(mt) if mt.isupper() else mt


def citation(chunk: Dict[str, Any]) -> Dict[str, str]:
    """Arayüz ve LLM bağlamı için kaynak bilgisinin parçaları."""
    return {
        "document": display_title(chunk),
        "part": chunk.get("part") or "",
        "madde": chunk.get("madde_no") or "Genel hükümler",
        "madde_title": display_madde_title(chunk),
        "section": chunk.get("section") or "",
    }


def build_passages(chunks: Sequence[Dict[str, Any]], max_chars: int = PASSAGE_CHARS):
    """
    Her chunk'ı embedding'e uygun pasajlara böler.
    Dönüş: (pasaj metinleri, her pasajın ait olduğu chunk indeksi)
    """
    texts: List[str] = []
    owners: List[int] = []
    for i, c in enumerate(chunks):
        head = ". ".join(p for p in (short_title(c), c.get("part") or "", c.get("madde_title") or "") if p)
        sentences = split_sentences(c["text"]) or [c["text"]]
        current = ""
        for sent in sentences:
            if current and len(current) + len(sent) + 1 > max_chars:
                texts.append(f"{head}: {current}" if head else current)
                owners.append(i)
                current = sent
            else:
                current = f"{current} {sent}".strip()
        if current:
            texts.append(f"{head}: {current}" if head else current)
            owners.append(i)
    return texts, owners


def embed_text_for(chunk: Dict[str, Any]) -> str:
    """Geriye dönük uyumluluk: chunk'ın tek parça embedding metni."""
    parts = [short_title(chunk), chunk.get("madde_title") or "", chunk.get("text") or ""]
    return "\n".join(p for p in parts if p)


# ==============================================================================
# Anahtar kelime tarafı: BM25 + başlık eşleşmesi
# ==============================================================================

class LexicalIndex:
    """
    Kök (stem) tabanlı küçük bir BM25 index'i. Düz kelime sayımından farkı,
    nadir kelimelere (ör. "psikoloji") sık kelimelerden (ör. "staj") daha fazla
    ağırlık vermesidir; benzer yönergeler arasında doğru birimi bu ayırır.
    """

    def __init__(self, chunks: Sequence[Dict[str, Any]], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.docs: List[Counter] = []
        self.titles: List[set] = []
        df: Counter = Counter()
        for c in chunks:
            body = f"{c.get('document_title', '')} {c.get('part') or ''} {c.get('madde_title') or ''} {c.get('text', '')}"
            tf = Counter(stem(t) for t in tokenize(body) if len(t) > 2)
            self.docs.append(tf)
            self.titles.append({stem(t) for t in tokenize(f"{c.get('document_title', '')} {c.get('part') or ''} {c.get('madde_title') or ''}") if len(t) > 2})
            df.update(tf.keys())
        # Bir yönergenin ana metni, eklerinde düzenlenen tüm bölümler için geçerlidir
        # (ör. Mühendislik Fakültesi Staj Yönergesi'nin 2.3 maddesi Yazılım
        # Mühendisliği için de geçerli). Bu yüzden ana metindeki maddeler, aynı
        # dökümanın ek başlıklarındaki kelimelerle de eşleşmiş sayılır.
        part_titles: Dict[str, set] = {}
        for c in chunks:
            if c.get("part"):
                part_titles.setdefault(c.get("source_file"), set()).update(
                    stem(t) for t in tokenize(c["part"]) if len(t) > 2)
        for i, c in enumerate(chunks):
            if not c.get("part") and c.get("source_file") in part_titles:
                self.titles[i] |= part_titles[c.get("source_file")]
        self.n = len(chunks)
        self.lengths = np.array([sum(d.values()) for d in self.docs], dtype="float32")
        self.avgdl = float(self.lengths.mean()) if self.n else 1.0
        self.idf = {t: math.log(1 + (self.n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def term_idf(self, term: str) -> float:
        return self.idf.get(term, 0.0)

    def weight(self, term: str) -> float:
        """
        Kapsama/başlık hesabında terimin ağırlığı. Hiçbir maddede geçmeyen bir
        kelime (ör. "yemekhane") en yüksek ağırlığı alır: sorunun mevzuatta
        karşılığı olmadığının güçlü bir işaretidir.
        """
        return self.idf.get(term, math.log(1 + (self.n + 0.5) / 0.5))

    def scores(self, groups: Sequence[Sequence[str]], extra_terms: Sequence[str] = (), extra_weight: float = 0.25) -> np.ndarray:
        """
        Her chunk için BM25 skoru. Grubun ilk kökü 1.0, eş anlamlıları 0.5
        ağırlıklı. extra_terms (soru türü ipuçları) küçük bir ağırlıkla eklenir.
        """
        out = np.zeros(self.n, dtype="float32")
        norm = self.k1 * (1 - self.b + self.b * self.lengths / self.avgdl)
        for term in set(extra_terms):
            idf = self.term_idf(term)
            if idf:
                tf = np.array([d.get(term, 0) for d in self.docs], dtype="float32")
                out += extra_weight * idf * tf * (self.k1 + 1) / (tf + norm)
        for group in groups:
            for j, term in enumerate(group):
                idf = self.term_idf(term)
                if idf == 0.0:
                    continue
                w = 1.0 if j == 0 else 0.5
                tf = np.array([d.get(term, 0) for d in self.docs], dtype="float32")
                out += w * idf * tf * (self.k1 + 1) / (tf + norm)
        return out

    def coverage(self, groups: Sequence[Sequence[str]], idx: int) -> float:
        """Sorudaki kelime gruplarının bu maddede (başlık + metin) geçme oranı, IDF ağırlıklı."""
        if not groups:
            return 0.0
        total = hit = 0.0
        terms = set(self.docs[idx]) | self.titles[idx]
        for g in groups:
            w = max((self.weight(t) for t in g), default=1.0)
            total += w
            if any(t in terms for t in g):
                hit += w
        return hit / total if total else 0.0

    def title_score(self, groups: Sequence[Sequence[str]], idx: int) -> float:
        """Sorudaki kelime gruplarının döküman/madde başlığında geçme oranı (IDF ağırlıklı)."""
        if not groups:
            return 0.0
        total = hit = 0.0
        for g in groups:
            w = max((self.weight(t) for t in g), default=1.0)
            total += w
            if any(t in self.titles[idx] for t in g):
                hit += w
        return hit / total if total else 0.0


_LEXICAL_CACHE: Dict[int, LexicalIndex] = {}


def get_lexical_index(chunks: Sequence[Dict[str, Any]]) -> LexicalIndex:
    key = id(chunks)
    if key not in _LEXICAL_CACHE:
        _LEXICAL_CACHE.clear()
        _LEXICAL_CACHE[key] = LexicalIndex(chunks)
    return _LEXICAL_CACHE[key]


def keyword_boost_score(keywords: Sequence[Sequence[str]], candidate: Dict[str, Any]) -> float:
    """
    Basit örtüşme skoru (0-1): başlık ve metin eşit ağırlıkta. Sıralamada BM25
    kullanılır; bu fonksiyon cümle seçiminde ve testlerde kullanılır.
    """
    if not keywords:
        return 0.0
    title = normalize_tr(f"{candidate.get('document_title', '')} {candidate.get('madde_title') or ''}")
    body = normalize_tr(candidate.get("text", ""))
    title_hits = sum(_group_hit(title, g) for g in keywords)
    body_hits = sum(_group_hit(body, g) for g in keywords)
    return 0.5 * (title_hits / len(keywords)) + 0.5 * (body_hits / len(keywords))


@dataclass
class SearchResult:
    query: str
    keywords: List[List[str]]
    results: List[Dict[str, Any]]
    answer: str = ""
    answer_mode: str = "alıntı"
    evidence: List[Dict[str, Any]] = field(default_factory=list)
    not_found: bool = False   # True: soru mevzuatta karşılık bulmadı, yanıt verilmedi
    intents: List[str] = field(default_factory=list)


def search(
    query: str,
    model,
    index,
    metadata: List[Dict[str, Any]],
    passage_owners: Optional[Sequence[int]] = None,
    top_n: int = TOP_N_RESULTS,
) -> SearchResult:
    """
    1) Soru vektörü ile FAISS'te pasaj araması yapılır; her maddenin semantik
       skoru en iyi pasajının skorudur.
    2) BM25 ile en iyi LEXICAL_CANDIDATES madde de aday havuzuna eklenir
       (embedding'in kaçırdığı, kelimesi birebir geçen maddeler için).
    3) Hibrit skor = 0.7 × semantik + 0.3 × (0.5 × BM25 + 0.5 × başlık eşleşmesi)
    """
    owners = list(passage_owners) if passage_owners is not None else list(range(index.ntotal))
    q_vec = model.encode([query], convert_to_numpy=True, normalize_embeddings=True).astype("float32")

    k = min(TOP_K_PASSAGES, index.ntotal)
    scores, indices = index.search(q_vec, k)
    semantic: Dict[int, float] = {}
    for score, pidx in zip(scores[0], indices[0]):
        if pidx == -1:
            continue
        ci = owners[pidx]
        semantic[ci] = max(semantic.get(ci, -1.0), float(score))

    keywords = extract_keywords(query)
    lex = get_lexical_index(metadata)
    intents = intent_stems(query)
    bm25 = lex.scores(keywords, intents) if keywords else np.zeros(len(metadata), dtype="float32")

    candidate_ids = set(sorted(semantic, key=semantic.get, reverse=True)[:TOP_K_CANDIDATES])
    if keywords and bm25.max() > 0:
        candidate_ids.update(int(i) for i in np.argsort(-bm25)[:LEXICAL_CANDIDATES] if bm25[i] > 0)

    # BM25 ile gelen ama FAISS ilk k'da olmayan adayların semantik skorunu hesapla
    missing = [ci for ci in candidate_ids if ci not in semantic]
    if missing:
        owned: Dict[int, List[int]] = {}
        for pidx, ci in enumerate(owners):
            if ci in missing:
                owned.setdefault(ci, []).append(pidx)
        for ci, pids in owned.items():
            vecs = np.vstack([index.reconstruct(int(p)) for p in pids])
            semantic[ci] = float((vecs @ q_vec[0]).max())

    max_bm25 = max((float(bm25[ci]) for ci in candidate_ids), default=0.0) or 1.0
    candidates = []
    for ci in candidate_ids:
        chunk = dict(metadata[ci])
        chunk["semantic_score"] = semantic.get(ci, 0.0)
        chunk["bm25_score"] = float(bm25[ci]) / max_bm25
        chunk["title_score"] = lex.title_score(keywords, ci)
        chunk["coverage"] = lex.coverage(keywords, ci)
        chunk["intent_score"] = min(1.0, len(set(intents) & set(lex.docs[ci])) / 3.0) if intents else 0.0
        chunk["keyword_boost"] = 0.5 * chunk["bm25_score"] + 0.5 * chunk["title_score"]
        chunk["hybrid_score"] = (SEMANTIC_WEIGHT * chunk["semantic_score"] + KEYWORD_WEIGHT * chunk["keyword_boost"]
                                 + INTENT_WEIGHT * chunk["intent_score"])
        if not chunk.get("madde_no"):
            # Madde numarası olmayan parçalar (giriş, form şablonları, ekler)
            # kaynak gösterilecek bir hüküm değildir; numaralı maddeler öne alınır.
            chunk["hybrid_score"] *= UNNUMBERED_PENALTY
        candidates.append(chunk)
    candidates.sort(key=lambda x: x["hybrid_score"], reverse=True)

    # Aynı maddenin alt parçaları (MADDE_6_1, MADDE_6_2) listeyi doldurmasın
    seen, results = set(), []
    for c in candidates:
        key = (c["source_file"], c.get("madde_no") or c["id"])
        if key in seen:
            continue
        seen.add(key)
        results.append(c)
        if len(results) >= top_n:
            break
    res = SearchResult(query=query, keywords=keywords, results=results, intents=intents)
    res.not_found = not is_in_scope(res)
    return res


def is_in_scope(res: SearchResult) -> bool:
    """
    Sorunun mevzuatta karşılığı var mı? En iyi madde, sorunun anahtar
    kelimelerini yeterince içermeli ya da anlamca çok yakın olmalı.
    """
    if not res.results:
        return False
    top = res.results[0]
    if top["semantic_score"] >= STRONG_SEMANTIC:
        return True
    return (bool(res.keywords) and top.get("coverage", 0.0) >= MIN_COVERAGE
            and top["semantic_score"] >= MIN_SEMANTIC)


# ==============================================================================
# Yanıt üretimi 1: çıkarımsal (LLM'siz)
# ==============================================================================

_LEADING_NUMBER = re.compile(
    r"^\s*(?:(?:GEÇİCİ\s+|EK\s+)?MADDE\s*-?\s*\d+\s*[-–—.:]*|\d{1,2}(?:\.\d{1,2})+\.?\s*[-–—]?)\s*", re.IGNORECASE)


def split_sentences(text: str) -> List[str]:
    """
    Madde metnini okunur cümlelere ayırır: fıkra işaretleri "(1)", numaralı
    bentler "2.3.", madde işaretleri "•" ve satır sonları da ayraç sayılır.
    Baştaki "MADDE 6 –" / "2.3." numarası cümleden çıkarılır (kaynak satırında zaten var).
    """
    text = _LEADING_NUMBER.sub("", text)
    pieces = re.split(
        r"(?<=[.;:])\s+(?=\(\d+\)|[A-ZÇĞİÖŞÜ(]|\d{1,2}\.\d)|\n+|\s*•\s*|\s+(?=\(\d+\)\s)", text)
    out = []
    for p in pieces:
        p = re.sub(r"\s+", " ", p).strip(" -–")
        if len(p) >= 25:
            out.append(p)
    return out


def source_label(chunk: Dict[str, Any]) -> str:
    """Tek satırlık kaynak: 'Mühendislik Fakültesi Staj Yönergesi › Ek 8: … · Madde 2.3 (Staj Süresi)'"""
    c = citation(chunk)
    head = c["document"] + (f" › {c['part']}" if c["part"] else "")
    return f"{head} · {c['madde']}" + (f" ({c['madde_title']})" if c["madde_title"] else "")


ANSWER_MAX_CHARS = 320


def full_madde(chunk: Dict[str, Any], metadata: Sequence[Dict[str, Any]]) -> str:
    """Uzun maddeler birden çok parçaya bölünmüş olabilir; maddenin tamamını birleştirir."""
    key = (chunk["source_file"], chunk.get("part"), chunk.get("madde_no"))
    if not chunk.get("madde_no"):
        return chunk["text"]
    pieces = [c["text"] for c in metadata
              if (c["source_file"], c.get("part"), c.get("madde_no")) == key]
    if len(pieces) <= 1:
        return chunk["text"]
    # Parçalar ~150 karakter örtüşür; örtüşen başlangıcı atarak birleştir
    merged = pieces[0]
    for p in pieces[1:]:
        overlap = next((k for k in range(min(len(p), 400), 20, -1) if merged.endswith(p[:k])), 0)
        merged += ("" if overlap else " ") + p[overlap:]
    return merged


def extractive_answer(res: SearchResult, model, max_sentences: int = 2) -> SearchResult:
    """
    Sıralamada BİRİNCİ gelen maddenin cümlelerinden soruya en yakın olanları
    seçer: en fazla 2 cümle ve ~ANSWER_MAX_CHARS karakter, böylece yanıt bir
    bakışta okunur. Maddenin tamamı arayüzde ayrıca gösterilir. Metin
    değiştirilmez; yanıtın kaynağı her zaman listedeki ilk kaynaktır.
    """
    if res.not_found or not res.results:
        res.answer = NOT_FOUND_MESSAGE
        res.answer_mode = "kapsam dışı"
        res.evidence = []
        return res

    best_chunk = res.results[0]
    sentences = split_sentences(best_chunk["text"]) or [best_chunk["text"][:400]]
    sent_vecs = model.encode(sentences, convert_to_numpy=True, normalize_embeddings=True)
    q_vec = model.encode([res.query], convert_to_numpy=True, normalize_embeddings=True)[0]
    sims = sent_vecs @ q_vec

    intent_set = set(res.intents)
    scored = []
    for i, (sent, sim) in enumerate(zip(sentences, sims)):
        kw = keyword_boost_score(res.keywords, {"text": sent}) * 2  # yalnızca metin kısmı
        sent_stems = {stem(t) for t in tokenize(sent)}
        intent = (len(intent_set & sent_stems) / 3.0) if intent_set else 0.0
        if intent_set and re.search(r"\d", sent) and any(t in intent_set for t in ("gun", "haft", "sure")):
            intent += 0.3  # "kaç gün" sorusunda sayı içeren cümle
        length_penalty = 0.1 if len(sent) > ANSWER_MAX_CHARS * 1.5 else 0.0
        scored.append((0.55 * float(sim) + 0.30 * kw + 0.15 * min(intent, 1.0) - length_penalty, i, sent))
    ranked = sorted(scored, reverse=True)

    chosen = [ranked[0]]
    for cand in ranked[1:max_sentences]:
        if len(chosen[0][2]) + len(cand[2]) <= ANSWER_MAX_CHARS and cand[0] >= ranked[0][0] * 0.85:
            chosen.append(cand)
    chosen.sort(key=lambda x: x[1])  # belgedeki sırayla göster

    res.evidence = [best_chunk]
    # Fıkra numaraları "(1)" yanıtta gereksiz; kaynak satırı maddeyi zaten gösteriyor
    res.answer = " ".join(re.sub(r"^\(\d+\)\s*", "", sent) for _, _, sent in chosen)
    res.answer_mode = "alıntı"
    return res


# ==============================================================================
# Yanıt üretimi 2: isteğe bağlı yerel LLM (Ollama)
# ==============================================================================

def ollama_available(timeout: float = 1.5) -> bool:
    try:
        with urllib.request.urlopen(f"{OLLAMA_URL}/api/tags", timeout=timeout) as r:
            return r.status == 200
    except (urllib.error.URLError, OSError, ValueError):
        return False


LLM_REFUSAL = "Bu bilgi verilen mevzuat maddelerinde yer almıyor."

PROMPT_TEMPLATE = """Sen İstanbul Gedik Üniversitesi mevzuatı için bir asistansın. Kurallar:
1. YALNIZCA aşağıdaki KAYNAKLAR'da yazanları kullan. Kendi genel bilgini, başka üniversitelerin ya da YÖK'ün kurallarını, tahmin veya yorum EKLEME.
2. Yazdığın her cümlenin sonuna dayandığı kaynağın numarasını köşeli parantezle koy, örn. [1]. Kaynağı olmayan cümle yazma.
3. Kaynaklarda sorunun yanıtı yoksa ya da yalnızca kısmen varsa, eksik kısım için tam olarak şunu yaz: "{refusal}"
4. Türkçe, kısa ve net yaz.

KAYNAKLAR:
{context}

SORU: {question}
YANIT:"""


def build_context(results: Sequence[Dict[str, Any]], max_chars: int = 1500) -> str:
    blocks = []
    for i, c in enumerate(results, start=1):
        blocks.append(f"[{i}] {source_label(c)}\n{c['text'][:max_chars]}")
    return "\n\n".join(blocks)


def llm_answer(res: SearchResult, model_name: str = OLLAMA_MODEL, timeout: float = 120.0) -> SearchResult:
    """Ollama ile kaynaklı yanıt üretir. Hata olursa ValueError fırlatır."""
    top = res.results[:4]
    payload = {
        "model": model_name,
        "prompt": PROMPT_TEMPLATE.format(context=build_context(top), question=res.query, refusal=LLM_REFUSAL),
        "stream": False,
        "options": {"temperature": 0.1},
    }
    req = urllib.request.Request(
        f"{OLLAMA_URL}/api/generate",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            body = json.loads(r.read().decode("utf-8"))
    except (urllib.error.URLError, OSError, ValueError) as exc:
        raise ValueError(f"Ollama yanıt vermedi: {exc}") from exc

    text = (body.get("response") or "").strip()
    if not text:
        raise ValueError("Ollama boş yanıt döndürdü.")
    if text.startswith(LLM_REFUSAL[:30]):
        res.not_found = True
        res.answer, res.answer_mode, res.evidence = NOT_FOUND_MESSAGE, "kapsam dışı", []
        return res
    # Kaynak göstermeyen ya da olmayan kaynağa atıf yapan yanıt kabul edilmez
    cited = {int(n) for n in re.findall(r"\[(\d+)\]", text)}
    if not cited or not cited <= set(range(1, len(top) + 1)):
        raise ValueError("LLM yanıtı geçerli kaynak numarası içermiyor.")
    res.answer = text
    res.answer_mode = f"LLM ({model_name})"
    res.evidence = [top[i - 1] for i in sorted(cited)]
    return res


def answer(query: str, model, index, metadata, passage_owners=None, use_llm: bool = False) -> SearchResult:
    """
    Tek çağrıda arama + yanıt. Soru mevzuat kapsamı dışındaysa LLM hiç
    çağrılmaz. LLM başarısız olursa ya da kaynak göstermezse alıntı yanıta düşer.
    """
    res = search(query, model, index, metadata, passage_owners)
    if use_llm and res.results and not res.not_found:
        try:
            return llm_answer(res)
        except ValueError:
            pass
    return extractive_answer(res, model)
