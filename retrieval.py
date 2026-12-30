"""
retrieval.py
============
Arama ve yanıt üretimi mantığı. Streamlit'ten bağımsızdır; hem `app.py`
(arayüz) hem `ask.py` (komut satırı) bu modülü kullanır.

Akış:
    1. Soru, yerel embedding modeliyle vektörleştirilir.
    2. FAISS'ten geniş bir aday havuzu çekilir (TOP_K_CANDIDATES).
    3. Adaylar hibrit skorla yeniden sıralanır:
           %70 semantik benzerlik + %30 anahtar kelime örtüşmesi
       Anahtar kelime örtüşmesi döküman/madde başlığında ayrıca ödüllendirilir;
       böylece "mühendislik fakültesi stajı" sorusunda Mimarlık Fakültesi'nin
       staj yönergesi öne çıkmaz.
    4. Yanıt:
         * varsayılan: en iyi maddelerden soruya en yakın cümleler seçilir
           (çıkarımsal / extractive yanıt — LLM gerekmez, uydurma riski yok)
         * isteğe bağlı: bilgisayarda Ollama çalışıyorsa, bulunan maddeler
           bağlam olarak verilip yerel bir LLM'e kaynaklı yanıt yazdırılır.
"""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

# ==============================================================================
# Ayarlar
# ==============================================================================

TOP_K_CANDIDATES = 40   # FAISS'ten çekilecek geniş aday havuzu
TOP_N_RESULTS = 5       # Kullanıcıya gösterilecek en fazla kaynak
SEMANTIC_WEIGHT = 0.7
KEYWORD_WEIGHT = 0.3
LOW_CONFIDENCE = 0.45   # en iyi hibrit skor bunun altındaysa "emin değilim" denir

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
}

# Neredeyse her dökümanda geçtiği için ayırt edici olmayan kökler
STOP_STEMS = {"univer", "gedik", "istanb", "ogrenc", "madde", "yonerg", "yoneti", "hakkin", "gerekl", "egitim", "egiti"}

# Kullanıcının günlük ifadelerini, dökümanlarda geçen terimlerle eşleştiren
# genişletme sözlüğü. Anahtarlar normalize edilmiş köklerdir.
DOMAIN_SYNONYMS: Dict[str, List[str]] = {
    "yazılım": ["yazılım", "bilgisayar", "mühendislik"],
    "bilgisayar": ["bilgisayar", "mühendislik"],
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
# Hibrit sıralama
# ==============================================================================

def keyword_boost_score(keywords: Sequence[Sequence[str]], candidate: Dict[str, Any]) -> float:
    """
    0-1 arası örtüşme skoru. Başlıktaki eşleşme (doküman adı + madde başlığı)
    ile metindeki eşleşme eşit ağırlıkla birleştirilir.
    """
    if not keywords:
        return 0.0
    title = normalize_tr(f"{candidate.get('document_title', '')} {candidate.get('madde_title') or ''}")
    body = normalize_tr(candidate.get("text", ""))
    title_hits = sum(_group_hit(title, g) for g in keywords)
    body_hits = sum(_group_hit(body, g) for g in keywords)
    return 0.5 * (title_hits / len(keywords)) + 0.5 * (body_hits / len(keywords))


def rerank(keywords: Sequence[Sequence[str]], candidates: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    for c in candidates:
        c["keyword_boost"] = keyword_boost_score(keywords, c)
        c["hybrid_score"] = SEMANTIC_WEIGHT * c["semantic_score"] + KEYWORD_WEIGHT * c["keyword_boost"]
    candidates.sort(key=lambda x: x["hybrid_score"], reverse=True)
    return candidates


def embed_text_for(chunk: Dict[str, Any]) -> str:
    """Bir chunk'ın vektörleştirilecek metni: döküman başlığı + madde başlığı + metin."""
    parts = [chunk.get("document_title") or "", chunk.get("madde_title") or "", chunk.get("text") or ""]
    return "\n".join(p for p in parts if p)


@dataclass
class SearchResult:
    query: str
    keywords: List[List[str]]
    results: List[Dict[str, Any]]
    answer: str = ""
    answer_mode: str = "alıntı"
    evidence: List[Dict[str, Any]] = field(default_factory=list)
    low_confidence: bool = False


def search(query: str, model, index, metadata: List[Dict[str, Any]], top_n: int = TOP_N_RESULTS) -> SearchResult:
    """Soruyu vektörleştirir, FAISS'te arar ve hibrit olarak yeniden sıralar."""
    query_vec = model.encode([query], convert_to_numpy=True, normalize_embeddings=True).astype("float32")
    k = min(TOP_K_CANDIDATES, index.ntotal)
    scores, indices = index.search(query_vec, k)

    candidates = []
    for score, idx in zip(scores[0], indices[0]):
        if idx == -1:
            continue
        chunk = dict(metadata[idx])
        chunk["semantic_score"] = float(score)
        candidates.append(chunk)

    keywords = extract_keywords(query)
    ranked = rerank(keywords, candidates)

    # Aynı maddenin alt parçaları (MADDE_6_1, MADDE_6_2) listeyi doldurmasın
    seen, results = set(), []
    for c in ranked:
        key = (c["source_file"], c.get("madde_no") or c["id"])
        if key in seen:
            continue
        seen.add(key)
        results.append(c)
        if len(results) >= top_n:
            break
    return SearchResult(query=query, keywords=keywords, results=results)


# ==============================================================================
# Yanıt üretimi 1: çıkarımsal (LLM'siz)
# ==============================================================================

def split_sentences(text: str) -> List[str]:
    """Madde metnini fıkra ve cümlelere ayırır."""
    text = re.sub(r"^\s*(?:GEÇİCİ\s+|EK\s+)?MADDE\s*-?\s*\d+\s*[-–—.:]*\s*", "", text, flags=re.IGNORECASE)
    pieces = re.split(r"(?<=[.;:])\s+(?=\(\d+\)|[A-ZÇĞİÖŞÜ(])|\n+", text)
    out = []
    for p in pieces:
        p = p.strip()
        if len(p) >= 25:
            out.append(p)
    return out


def source_label(chunk: Dict[str, Any]) -> str:
    title = chunk.get("document_title") or chunk.get("source_file")
    madde = chunk.get("madde_no") or "genel bölüm"
    mt = chunk.get("madde_title")
    return f"{title}, {madde}" + (f" ({mt})" if mt else "")


def extractive_answer(res: SearchResult, model, max_sentences: int = 3) -> SearchResult:
    """
    En iyi 3 kaynağın cümlelerinden soruya en yakın olanları seçer.
    Her cümle, geldiği maddeyle birlikte gösterilir; metin değiştirilmez.
    """
    if not res.results:
        res.answer = "Bu soruyla ilgili bir mevzuat maddesi bulamadım. Sorunuzu farklı kelimelerle deneyebilirsiniz."
        res.low_confidence = True
        return res

    pool = []
    for rank, chunk in enumerate(res.results[:3]):
        for s in split_sentences(chunk["text"]):
            pool.append((rank, s, chunk))
    if not pool:
        top = res.results[0]
        pool = [(0, top["text"][:400], top)]

    sent_vecs = model.encode([s for _, s, _ in pool], convert_to_numpy=True, normalize_embeddings=True)
    q_vec = model.encode([res.query], convert_to_numpy=True, normalize_embeddings=True)[0]
    sims = sent_vecs @ q_vec

    scored = []
    for (rank, s, chunk), sim in zip(pool, sims):
        kw = keyword_boost_score(res.keywords, {"text": s}) * 2  # yalnızca metin kısmı (0.5 ağırlıklı)
        # Üst sıradaki kaynağın cümlelerine hafif öncelik ver
        score = 0.6 * float(sim) + 0.3 * kw + 0.1 * chunk["hybrid_score"] - 0.03 * rank
        scored.append((score, s, chunk))
    scored.sort(key=lambda x: x[0], reverse=True)

    best_chunk = scored[0][2]
    chosen = [x for x in scored if x[2] is best_chunk][:max_sentences]
    # Belgedeki sırayla göster
    order = {s: i for i, s in enumerate(split_sentences(best_chunk["text"]))}
    chosen.sort(key=lambda x: order.get(x[1], 0))

    res.evidence = [best_chunk]
    res.low_confidence = res.results[0]["hybrid_score"] < LOW_CONFIDENCE
    quote = " ".join(s for _, s, _ in chosen)
    lead = "Emin olamadım ama en yakın hüküm şu" if res.low_confidence else "İlgili hüküm"
    res.answer = f"{lead}:\n\n> {quote}\n\n📌 **Kaynak:** {source_label(best_chunk)}"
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


PROMPT_TEMPLATE = """Sen bir üniversite mevzuat asistanısın. Yalnızca aşağıdaki KAYNAKLAR'daki bilgilere dayanarak Türkçe, kısa ve net yanıt ver.
Kaynaklarda yanıt yoksa "Bu bilgi verilen mevzuat maddelerinde yer almıyor." de; tahmin yürütme.
Yanıtında kullandığın her bilginin sonunda köşeli parantezle kaynak numarasını belirt, örn. [1].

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
        "prompt": PROMPT_TEMPLATE.format(context=build_context(top), question=res.query),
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
    refs = "\n".join(f"[{i}] {source_label(c)}" for i, c in enumerate(top, start=1))
    res.answer = f"{text}\n\n📌 **Kaynaklar:**\n{refs}"
    res.answer_mode = f"LLM ({model_name})"
    res.evidence = list(top)
    res.low_confidence = res.results[0]["hybrid_score"] < LOW_CONFIDENCE
    return res


def answer(query: str, model, index, metadata, use_llm: bool = False) -> SearchResult:
    """Tek çağrıda arama + yanıt. LLM başarısız olursa alıntı yanıta düşer."""
    res = search(query, model, index, metadata)
    if use_llm and res.results:
        try:
            return llm_answer(res)
        except ValueError:
            pass
    return extractive_answer(res, model)
