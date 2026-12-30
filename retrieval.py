"""
retrieval.py
============
Arama ve yanıt üretimi mantığı. Arayüzden bağımsızdır; hem `server.py`
(web arayüzü) hem `ask.py` (komut satırı) bu modülü kullanır.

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
POOL_SIZE = 12          # Yanıt cümlesi seçilirken bakılan madde sayısı
SEMANTIC_WEIGHT = 0.7
UNNUMBERED_PENALTY = 0.9  # madde numarası olmayan parçaların skor çarpanı
INTENT_WEIGHT = 0.05       # soru türü ipuçlarının ("ne zaman" -> yarıyıl, tatil...) küçük katkısı
PART_MATCH_BONUS = 0.08   # soruda adı geçen bölümün ekindeki maddelere eklenen skor
OTHER_PART_FACTOR = 0.85  # aynı yönergenin BAŞKA bölümlerine ait eklerin skor çarpanı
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
MIN_SEMANTIC_FULL_MATCH = float(os.environ.get("MEVZUAT_MIN_SEMANTIC_FULL_MATCH", "0.25"))

NOT_FOUND_MESSAGE = (
    "Bunu yönetmelik ve yönergelerde bulamadım. Ben yalnızca İstanbul Gedik "
    "Üniversitesi mevzuatına bakarak cevap veriyorum, tahmin yürütmüyorum."
)

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
# Gemma 3 4B: 140+ dili (Türkçe dahil) destekler, ~3,4 GB; sıradan bir dizüstünde çalışır.
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "gemma3:4b")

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
     ["dönem", "yarıyıl", "tatil", "tarih", "güz", "bahar", "sonra", "önce", "itibaren", "zaman", "dışında",
      "sınıf", "tamamladıktan"]),
    (r"\bkaç\b|\bne kadar\b|\bsüre(?:si)?\b|\ben az\b|\ben fazla\b",
     ["gün", "hafta", "ay", "yıl", "süre", "kredi", "fazla", "az"]),
    (r"\bnasıl\b|\bnereye\b|\bbaşvur",
     ["başvur", "dilekçe", "form", "teslim", "onay"]),
]


def expand_abbreviations(query: str) -> str:
    def repl(m: re.Match) -> str:
        return ABBREVIATIONS.get(m.group(0).lower(), m.group(0)) or m.group(0)
    return re.sub(r"[a-zA-ZçğıöşüÇĞİÖŞÜ]+", repl, query)


def intent_hits(intents: Sequence[str], stems) -> int:
    """
    Soru türü ipuçlarından kaçı metinde geçiyor? Kök bulma kaba olduğu için
    ("dönem" -> "done", "dönemde" -> "donem") 4+ harfli ipuçları önek olarak eşlenir.
    """
    stems = set(stems)
    hits = 0
    for i in set(intents):
        if i in stems or (len(i) >= 4 and any(s.startswith(i) for s in stems)):
            hits += 1
    return hits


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


def _mostly_upper(text: str) -> bool:
    letters = [ch for ch in text if ch.isalpha()]
    return bool(letters) and sum(ch.isupper() for ch in letters) / len(letters) >= 0.7


def display_madde_title(chunk: Dict[str, Any]) -> str:
    """'TANIM, KONU ve SÜRESİ' -> 'Tanım, Konu ve Süresi'"""
    mt = (chunk.get("madde_title") or "").strip()
    return tr_title(mt) if _mostly_upper(mt) else mt


def _madde_display(madde_no: Optional[str]) -> str:
    """'MADDE 4' -> 'Madde 4', 'GEÇİCİ MADDE 1' -> 'Geçici Madde 1'"""
    if not madde_no:
        return ""
    return re.sub(r"^(GEÇİCİ\s+|EK\s+)?MADDE", lambda m: (tr_title(m.group(1).strip()) + " " if m.group(1) else "") + "Madde", madde_no)


def citation(chunk: Dict[str, Any]) -> Dict[str, str]:
    """Arayüz ve LLM bağlamı için kaynak bilgisinin parçaları."""
    return {
        "document": display_title(chunk),
        "part": chunk.get("part") or "",
        "madde": _madde_display(chunk.get("madde_no")) or "Genel hükümler",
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
        # Ek başlıkları ayrı ayrı: {döküman: {ek adı: kökler}}
        self.parts: Dict[str, Dict[str, set]] = {}
        for c in chunks:
            if c.get("part"):
                self.parts.setdefault(c.get("source_file"), {}).setdefault(
                    c["part"], {stem(t) for t in tokenize(c["part"]) if len(t) > 2})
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

    def part_focus(self, groups: Sequence[Sequence[str]], source_file: str) -> Optional[str]:
        """
        Soru, bir yönergenin eklerinden yalnızca birini adıyla anıyorsa o ekin
        adı döner. Örn. "yazılım müh öğrencisi ne zaman staj yapar" ->
        Mühendislik Fakültesi Staj Yönergesi'nin "Ek 8: Yazılım Mühendisliği
        Bölümü..." eki. Tüm eklerde ortak kelimeler ("mühendislik", "staj")
        ayırt edici sayılmaz.
        """
        parts = self.parts.get(source_file)
        if not parts or len(parts) < 2 or not groups:
            return None
        hits = {name: {i for i, g in enumerate(groups) if any(t in st for t in g)} for name, st in parts.items()}
        common = set.intersection(*hits.values()) if hits else set()
        distinct = {name: len(h - common) for name, h in hits.items()}
        best = max(distinct.values())
        if best == 0:
            return None
        winners = [n for n, v in distinct.items() if v == best]
        return winners[0] if len(winners) == 1 else None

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
    pool: List[Dict[str, Any]] = field(default_factory=list)  # yanıt cümleleri için daha geniş aday listesi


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

    # Soru bir yönergenin belirli bir bölüm ekini anıyorsa (ör. Yazılım
    # Mühendisliği), o yönergenin ana metnindeki soru türüne uyan genel kurallar
    # da (ör. "staj ders ve sınav dönemleri dışında yapılır") aday olur.
    focus: Dict[str, Optional[str]] = {}
    for ci in list(candidate_ids):
        src = metadata[ci].get("source_file")
        if src not in focus:
            focus[src] = lex.part_focus(keywords, src)
    general_rules: List[int] = []
    if intents:
        focused = {src for src, part in focus.items() if part}
        for ci, c in enumerate(metadata):
            if (c.get("source_file") in focused and not c.get("part") and c.get("madde_no")
                    and intent_hits(intents, lex.docs[ci]) >= 2):
                general_rules.append(ci)
                candidate_ids.add(ci)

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
        chunk["intent_score"] = min(1.0, intent_hits(intents, lex.docs[ci]) / 3.0) if intents else 0.0
        chunk["keyword_boost"] = 0.5 * chunk["bm25_score"] + 0.5 * chunk["title_score"]
        chunk["hybrid_score"] = (SEMANTIC_WEIGHT * chunk["semantic_score"] + KEYWORD_WEIGHT * chunk["keyword_boost"]
                                 + INTENT_WEIGHT * chunk["intent_score"])
        target = focus.get(chunk.get("source_file"))
        chunk["part_match"] = bool(target and chunk.get("part") == target)
        if target and chunk.get("part"):
            # Soru belirli bir bölümü anıyorsa o bölümün eki öne, diğer
            # bölümlerin ekleri geriye alınır; ana metin (genel kurallar) olduğu gibi kalır.
            if chunk["part_match"]:
                chunk["hybrid_score"] += PART_MATCH_BONUS
            else:
                chunk["hybrid_score"] *= OTHER_PART_FACTOR
        if not chunk.get("madde_no"):
            # Madde numarası olmayan parçalar (giriş, form şablonları, ekler)
            # kaynak gösterilecek bir hüküm değildir; numaralı maddeler öne alınır.
            chunk["hybrid_score"] *= UNNUMBERED_PENALTY
        candidates.append(chunk)
    candidates.sort(key=lambda x: x["hybrid_score"], reverse=True)

    # Aynı maddenin alt parçaları (MADDE_6_1, MADDE_6_2) listeyi doldurmasın
    seen, deduped = set(), []
    for c in candidates:
        key = (c["source_file"], c.get("part"), c.get("madde_no") or c["id"])
        if key in seen:
            continue
        seen.add(key)
        deduped.append(c)
        if len(deduped) >= POOL_SIZE:
            break
    pool = list(deduped)
    for c in candidates:  # genel kurallar havuzun dışında kaldıysa sona ekle
        if any(c["id"] == metadata[ci]["id"] for ci in general_rules[:3]) and all(c["id"] != x["id"] for x in pool):
            pool.append(c)
    res = SearchResult(query=query, keywords=keywords, results=deduped[:top_n], intents=intents, pool=pool)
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
    # Sorunun bütün kelimeleri hem maddede hem başlıkta geçiyorsa (ör. "yazılım
    # müh öğrencisi ne zaman staj yapar" -> Mühendislik Fakültesi Staj
    # Yönergesi, Yazılım Mühendisliği eki) semantik skor biraz düşük olsa da kabul.
    if top.get("coverage", 0.0) >= 0.9 and top.get("title_score", 0.0) >= 0.5 and top["semantic_score"] >= MIN_SEMANTIC_FULL_MATCH:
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
    # PDF'ten gelen metinlerde satır sonu cümle ortasında olabilir ("yaz\nöğretiminde").
    # Noktalama ile bitmeyen satır, yeni bir fıkra/bent/madde işaretiyle başlamıyorsa birleştirilir.
    text = re.sub(r"(?<![.;:])[ \t]*\n+[ \t]*(?!\(\d+\)|[a-zçğıöşü]\)\s|•|\d{1,2}\.\d)", " ", text)
    pieces = re.split(
        r"(?<=[.;:])\s+(?=\(\d+\)|[A-ZÇĞİÖŞÜ(]|\d{1,2}\.\d|[a-zçğıöşü]\)\s)|\n+|\s*•\s*|\s+(?=\(\d+\)\s)", text)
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


TIMING_STEMS = {stem(w) for w in QUESTION_INTENTS[0][1]}
# "aşağıdaki şartları sağlamak gerekir:" gibi giriş cümleleri tek başına yanıt değildir
_LEAD_IN = re.compile(r"aşağıda(?:ki)?\b|şunlardır|belirtilmiştir\s*:?\s*$|:\s*$", re.IGNORECASE)
_NUMBER_WORDS = re.compile(r"\b(?:bir|iki|üç|dört|beş|altı|yedi|sekiz|dokuz|on|yirmi|otuz|kırk|elli|altmış|yüz)\b", re.IGNORECASE)
ANSWER_MAX_CHARS_COMBINED = 420


def _sentence_candidates(res: SearchResult, max_chunks: int = POOL_SIZE):
    """(cümle, madde, sıra) üçlüleri: yanıt adayları en iyi maddelerin cümlelerinden gelir."""
    out = []
    for rank, chunk in enumerate(res.pool[:max_chunks] or res.results):
        for sent in split_sentences(chunk["text"]) or [chunk["text"][:400]]:
            out.append((sent, chunk, rank))
    return out


def extractive_answer(res: SearchResult, model, max_sentences: int = 2) -> SearchResult:
    """
    Dil modeli yokken yanıt: en iyi maddelerin cümleleri arasından soruyu en
    doğrudan karşılayan 1-2 cümle seçilir. Metin değiştirilmez.

    Puan = anlam yakınlığı + soru kelimeleri + soru türü + sıralama önceliği.
    "Ne zaman" sorularında zaman bildirmeyen cümle (ör. "mezun olabilmesi
    için...") birinci cümle olamaz. İkinci cümle başka bir maddeden gelebilir:
    örn. yönergenin genel zaman kuralı + bölüm ekindeki staj dönemleri.
    """
    if res.not_found or not res.results:
        res.answer = NOT_FOUND_MESSAGE
        res.answer_mode = "kapsam dışı"
        res.evidence = []
        return res

    cands = _sentence_candidates(res)
    sent_vecs = model.encode([c[0] for c in cands], convert_to_numpy=True, normalize_embeddings=True)
    q_vec = model.encode([res.query], convert_to_numpy=True, normalize_embeddings=True)[0]
    sims = sent_vecs @ q_vec

    intent_set = set(res.intents)
    timing_q = bool(intent_set & TIMING_STEMS) and bool(re.search(r"\bne zaman\b|\bhangi (?:dönem|tarih|ay|yarıyıl)|\bzamanı\b", res.query.lower()))
    count_q = bool(re.search(r"\bkaç\b|\bne kadar\b|\ben (?:az|fazla)\b", res.query.lower()))
    # Maddenin ilk fıkrası çoğunlukla ana kuralı söyler; sonrakiler istisna ve ayrıntı
    positions: Dict[int, float] = {}
    by_chunk: Dict[str, List[int]] = {}
    for i, (_, chunk, _) in enumerate(cands):
        by_chunk.setdefault(chunk.get("id", str(id(chunk))), []).append(i)
    for idxs in by_chunk.values():
        for j, i in enumerate(idxs):
            positions[i] = 1.0 - j / max(len(idxs), 1)
    scored = []
    for i, ((sent, chunk, rank), sim) in enumerate(zip(cands, sims)):
        kw = keyword_boost_score(res.keywords, {"text": sent}) * 2  # yalnızca metin kısmı
        sent_stems = {stem(t) for t in tokenize(sent)}
        n_hits = intent_hits(intent_set, sent_stems)
        intent = min(n_hits / 3.0, 1.0) if intent_set else 0.0
        if count_q and (re.search(r"\d", sent) or _NUMBER_WORDS.search(sent)):
            intent = min(intent + 0.5, 1.0)  # "kaç gün / en fazla kaç ders" sorusunda sayı içeren cümle
        prior = 1.0 / (1.0 + rank)  # yanıt öncelikle en iyi maddeden gelir
        w_sim, w_kw, w_int = (0.30, 0.20, 0.35) if timing_q else (0.40, 0.25, 0.20)
        score = (w_sim * float(sim) + w_kw * kw + w_int * intent + 0.25 * prior
                 + 0.04 * positions.get(i, 0.0)
                 - (0.12 if _LEAD_IN.search(sent) else 0.0)
                 - (0.15 if not re.search(r"[.;:)!?]\s*$", sent) else 0.0)  # parça sınırında yarım kalmış cümle
                 + (0.05 if chunk.get("part_match") else 0.0)
                 - (0.1 if len(sent) > ANSWER_MAX_CHARS * 1.5 else 0.0))
        scored.append({"score": score, "i": i, "sent": sent, "chunk": chunk,
                       "timing": intent_hits(TIMING_STEMS, sent_stems)})
    ranked = sorted(scored, key=lambda x: x["score"], reverse=True)
    if timing_q:
        # "Ne zaman" sorusunda birinci cümle zaman bildirmeli; birden çok zaman
        # ifadesi içeren cümle ("güz ve bahar yarıyılları ... dışında") varsa o öne geçer.
        best_timing = max((x["timing"] for x in ranked), default=0)
        primary_pool = [x for x in ranked if x["timing"] >= max(1, best_timing - 1)]
    else:
        primary_pool = ranked
    primary = (primary_pool or ranked)[0]

    chosen = [primary]
    if _LEAD_IN.search(primary["sent"]):
        # "aşağıdaki şartları sağlamak gerekir" -> ilk şart da yanıta eklenir
        nxt = next((x for x in scored if x["i"] == primary["i"] + 1 and x["chunk"] is primary["chunk"]), None)
        if nxt and len(primary["sent"]) + len(nxt["sent"]) <= ANSWER_MAX_CHARS_COMBINED:
            chosen.append(nxt)
    for cand in ranked:
        if len(chosen) >= max_sentences:
            break
        if any(cand is c or cand["sent"] == c["sent"] for c in chosen):
            continue
        same_chunk = cand["chunk"]["id"] == primary["chunk"]["id"]
        limit = ANSWER_MAX_CHARS if same_chunk else ANSWER_MAX_CHARS_COMBINED
        if len(primary["sent"]) + len(cand["sent"]) > limit or cand["score"] < primary["score"] * 0.85:
            continue
        # İkinci cümle de soru türüne uymalı: "ne zaman" sorusunda zaman, "kaç"
        # sorusunda sayı bildirmeli; yoksa (ör. "staj amiri mühendis olmalı") eklenmez.
        if timing_q and not cand["timing"]:
            continue
        if count_q and not (re.search(r"\d", cand["sent"]) or _NUMBER_WORDS.search(cand["sent"])):
            continue
        # Başka bir maddeden gelen ikinci cümle aynı yönergeden olmalı ve
        # soruya yeni bir şey katmalı (bölüm eki ya da soru kelimesi).
        if not same_chunk and (cand["chunk"]["source_file"] != primary["chunk"]["source_file"]
                               or not (cand["chunk"].get("part_match") or cand["score"] >= primary["score"] * 0.95)):
            continue
        chosen.append(cand)

    # Aynı maddeden gelen cümleler belgedeki sırayla; genel kural önce, bölüm eki sonra
    chosen.sort(key=lambda x: (bool(x["chunk"].get("part")), cands[x["i"]][2], x["i"]))
    evidence: List[Dict[str, Any]] = []
    for x in [primary] + [c for c in chosen if c is not primary]:
        if all(e["id"] != x["chunk"]["id"] for e in evidence):
            evidence.append(x["chunk"])
    res.evidence = evidence
    # Fıkra numaraları "(1)" yanıtta gereksiz; kaynak satırı maddeyi zaten gösteriyor
    res.answer = " ".join(re.sub(r"^(?:\(\d+\)|[a-zçğıöşü]\))\s*", "", x["sent"]) for x in chosen)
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


LLM_REFUSAL = "Bunu verilen mevzuat maddelerinde bulamadım."

PROMPT_TEMPLATE = """Sen İstanbul Gedik Üniversitesi öğrencilerine yönetmelik ve yönergeler konusunda yardım eden, samimi ve sıcak bir asistansın. Öğrenciyle "sen" diye, bir arkadaşına anlatır gibi konuş.

Kurallar:
1. YALNIZCA aşağıdaki KAYNAKLAR'da yazanları kullan. Genel bilgini, başka üniversitelerin ya da YÖK'ün kurallarını, tahmin veya yorum ekleme.
2. İlk cümlede sorunun cevabını doğrudan ver (ne zaman, kaç gün, kimler, evet/hayır...). Gerekirse en fazla iki kısa cümleyle önemli bir koşulu ekle. Toplam en fazla 3 cümle.
3. Soruda bir bölüm ya da fakülte geçiyorsa önce o bölüme özel kuralı söyle; yönergenin genel kuralı da geçerliyse onu da ekle.
4. Her cümlenin sonuna dayandığı kaynağın numarasını köşeli parantezle koy, örn. [1]. Kaynağı olmayan cümle yazma.
5. Madde numarası, yönerge adı, "kaynağa göre" gibi ifadeler yazma; kaynakları arayüz ayrıca gösteriyor. Selamlaşma ve kapanış cümlesi yazma.
6. Kaynaklarda sorunun cevabı yoksa yalnızca şunu yaz: "{refusal}"

KAYNAKLAR:
{context}

SORU: {question}
CEVAP:"""


def build_context(results: Sequence[Dict[str, Any]], metadata: Optional[Sequence[Dict[str, Any]]] = None,
                  max_chars: int = 1500) -> str:
    blocks = []
    for i, c in enumerate(results, start=1):
        text = full_madde(c, metadata) if metadata is not None else c["text"]
        blocks.append(f"[{i}] {source_label(c)}\n{text[:max_chars]}")
    return "\n\n".join(blocks)


def llm_context_chunks(res: SearchResult, k: int = 5) -> List[Dict[str, Any]]:
    """
    Dil modeline verilecek maddeler: sıralamadaki ilk maddeler + (soruda bir
    bölüm geçiyorsa) yönergenin zaman/süre bildiren genel kuralları kaçmasın
    diye alıntı yanıtın seçtiği maddeler.
    """
    chosen: List[Dict[str, Any]] = []
    for c in list(res.evidence) + list(res.pool or res.results):
        if all(c.get("id", id(c)) != x.get("id", id(x)) for x in chosen):
            chosen.append(c)
        if len(chosen) >= k:
            break
    return chosen


_CITE = re.compile(r"\s*\[(\d+(?:\s*,\s*\d+)*)\]")


def strip_citations(text: str) -> str:
    """'... yapılır [1]. Ayrıca ... [2, 3].' -> '... yapılır. Ayrıca ....'"""
    return re.sub(r"\s+([.,;:!?])", r"\1", _CITE.sub("", text)).strip()


def llm_answer(res: SearchResult, metadata: Optional[Sequence[Dict[str, Any]]] = None,
               model_name: str = OLLAMA_MODEL, timeout: float = 120.0) -> SearchResult:
    """Ollama ile kaynaklı, kısa ve samimi yanıt üretir. Hata olursa ValueError fırlatır."""
    top = llm_context_chunks(res)
    payload = {
        "model": model_name,
        "prompt": PROMPT_TEMPLATE.format(context=build_context(top, metadata), question=res.query, refusal=LLM_REFUSAL),
        "stream": False,
        "options": {"temperature": 0.2},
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
    if text.startswith(LLM_REFUSAL[:25]):
        res.not_found = True
        res.answer, res.answer_mode, res.evidence = NOT_FOUND_MESSAGE, "kapsam dışı", []
        return res
    # Kaynak göstermeyen ya da olmayan kaynağa atıf yapan yanıt kabul edilmez
    cited: List[int] = []
    for group in _CITE.findall(text):
        for n in re.findall(r"\d+", group):
            if int(n) not in cited:
                cited.append(int(n))
    if not cited or not set(cited) <= set(range(1, len(top) + 1)):
        raise ValueError("LLM yanıtı geçerli kaynak numarası içermiyor.")
    res.answer = strip_citations(text)
    res.answer_mode = f"LLM ({model_name})"
    res.evidence = [top[i - 1] for i in cited]
    return res


def answer(query: str, model, index, metadata, passage_owners=None, use_llm: bool = False) -> SearchResult:
    """
    Tek çağrıda arama + yanıt. Soru mevzuat kapsamı dışındaysa LLM hiç
    çağrılmaz. LLM başarısız olursa ya da kaynak göstermezse alıntı yanıta düşer.
    """
    res = search(query, model, index, metadata, passage_owners)
    res = extractive_answer(res, model)  # yedek yanıt + dil modeline verilecek maddeler
    if use_llm and res.results and not res.not_found:
        fallback = (res.answer, res.answer_mode, list(res.evidence))
        try:
            return llm_answer(res, metadata)
        except ValueError:
            res.answer, res.answer_mode, res.evidence = fallback
            res.not_found = False
    return res
