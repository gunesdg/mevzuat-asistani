"""
app.py
======
Mevzuat Asistanı - Streamlit arayüzü

Temel ilke: asistan YALNIZCA mevzuat metinlerinden yanıt verir. Mevzuatta
karşılığı olmayan sorulara "bulamadım" der; genel bilgiyle yanıt üretmez.

Arayüz ilkeleri:
    * Yanıt bir bakışta okunur: soruya doğrudan cevap veren 1-3 cümle.
    * Cevabın dayandığı madde, cevabın hemen altında bir madde etiketiyle
      gösterilir; etikete tıklayınca maddenin tam metni açılır.
    * Diğer ilgili maddeler ve teknik ayrıntılar isteyene açılır, kapalı gelir.
    * Renkler .streamlit/config.toml'daki açık/koyu temadan gelir; buradaki CSS
      yalnızca tipografi, boşluk ve madde etiketleri içindir.

Çalıştırma:
    streamlit run app.py
"""

from __future__ import annotations

import html
import os
from typing import Any, Dict, List

import streamlit as st
from sentence_transformers import SentenceTransformer

import retrieval
from bilesenler.soru_kutusu import kullanilabilir as soru_kutusu_hazir
from bilesenler.soru_kutusu import soru_kutusu
from vector_storage import EMBEDDING_MODEL_NAME, load_index_and_metadata

st.set_page_config(
    page_title="Mevzuat Asistanı",
    page_icon=":material/menu_book:",
    layout="centered",
    initial_sidebar_state="collapsed",
)

# Streamlit'in kendi paketlediği yazı tipleri (internet gerekmez, her işletim sisteminde aynı görünür)
SERIF = '"Source Serif", "Source Serif Pro", Georgia, serif'
MONO = '"Source Code Pro", ui-monospace, Consolas, monospace'

st.markdown(
    f"""
    <style>
    /* Sayfa: okuma sütunu, üstte boşluk az */
    .block-container {{ padding-top: 2.5rem; padding-bottom: 9rem; }}

    /* Üst satır: ürün adı */
    .ust-satir {{ display: flex; align-items: baseline; gap: 12px; margin-bottom: 56px; }}
    .ust-satir .ad {{ font-size: 15px; font-weight: 600; }}
    .ust-satir .kurum {{ font-size: 13px; opacity: 0.62; }}

    /* Boş durum */
    h1.baslik {{ font-family: {SERIF} !important; font-weight: 400 !important; font-size: 44px; padding: 0 !important; line-height: 1.08;
               letter-spacing: -0.02em; margin: 0 0 16px 0; max-width: 34rem; }}
    .alt-baslik {{ font-size: 17px; line-height: 1.6; opacity: 0.78; max-width: 34rem; margin: 0 0 40px 0; }}
    .etiket {{ font-size: 13px; opacity: 0.62; margin: 0 0 8px 0; }}
    .not {{ font-size: 13px; line-height: 1.5; opacity: 0.62; margin-top: 24px; max-width: 34rem; }}

    /* Örnek sorular: ince çizgiyle ayrılmış satırlar */
    .st-key-ornekler {{ gap: 0 !important; }}
    .st-key-ornekler button {{
        width: 100%; justify-content: flex-start; text-align: left;
        border: 0; border-top: 1px solid color-mix(in srgb, currentColor 10%, transparent);
        border-radius: 0; background: transparent; padding: 12px 4px; min-height: 48px;
        font-size: 16px; transition: background-color 150ms cubic-bezier(0.22, 1, 0.36, 1);
    }}
    .st-key-ornekler [data-testid="stElementContainer"]:last-child button {{
        border-bottom: 1px solid color-mix(in srgb, currentColor 10%, transparent); }}
    .st-key-ornekler button:hover {{ background: color-mix(in srgb, currentColor 4%, transparent); }}
    .st-key-ornekler button > div {{ justify-content: flex-start; width: 100%; gap: 10px; }}
    .st-key-ornekler button p {{ font-size: 16px; text-align: left; }}

    /* Soru: sağa yaslı sakin bir balon */
    .soru {{ display: flex; justify-content: flex-end; margin: 32px 0 20px 0; }}
    .soru span {{ max-width: 80%; padding: 10px 16px; border-radius: 16px 16px 4px 16px;
                  background: color-mix(in srgb, currentColor 6%, transparent); font-size: 16px; line-height: 1.5; }}

    /* Cevap */
    .cevap {{ font-family: {SERIF}; font-size: 20px; line-height: 1.6; margin: 0 0 12px 0; }}
    .cevap-alinti {{ font-family: {SERIF}; font-size: 19px; line-height: 1.6; margin: 0 0 12px 0;
                     padding-left: 16px; border-left: 2px solid color-mix(in srgb, currentColor 18%, transparent); }}
    .ust-not {{ font-size: 13px; opacity: 0.62; margin: 0 0 8px 0; }}
    .bulunamadi {{ font-family: {SERIF}; font-size: 19px; line-height: 1.6; opacity: 0.85; margin: 0 0 8px 0; }}

    /* Madde etiketi: cevabın kaynağı; tıklayınca madde açılır */
    [class*="st-key-kaynak_"] {{ flex-wrap: wrap; }}
    [class*="st-key-kaynak_"] button {{
        min-height: 32px; padding: 4px 10px; border-radius: 6px;
        background: transparent; border: 1px solid color-mix(in srgb, currentColor 16%, transparent);
        transition: border-color 150ms cubic-bezier(0.22, 1, 0.36, 1), background-color 150ms cubic-bezier(0.22, 1, 0.36, 1);
    }}
    [class*="st-key-kaynak_"] button:hover {{ border-color: var(--st-primary-color, #24466F); }}
    [class*="st-key-kaynak_"] button p {{ font-family: {MONO}; font-size: 13px; }}
    .kaynak-yer {{ font-size: 13px; opacity: 0.62; line-height: 1.5; margin: -8px 0 4px 0; }}

    /* Madde penceresi */
    .pencere-yer {{ font-size: 13px; opacity: 0.62; margin-bottom: 4px; }}
    .pencere-baslik {{ font-family: {MONO}; font-size: 14px; margin-bottom: 16px; }}
    .madde-metni {{ font-family: {SERIF}; font-size: 17px; line-height: 1.7; white-space: pre-line; }}

    .stExpander summary p {{ font-size: 14px; }}
    @media (max-width: 640px) {{
        .baslik {{ font-size: 34px; }}
        .ust-satir {{ margin-bottom: 32px; }}
        .cevap {{ font-size: 18px; }}
    }}
    @media (prefers-reduced-motion: reduce) {{ * {{ transition: none !important; animation: none !important; }} }}
    </style>
    """,
    unsafe_allow_html=True,
)

EXAMPLE_QUESTIONS = [
    "Yazılım mühendisliği öğrencisi ne zaman staj yapar?",
    "Meslek yüksekokulunda staj kaç iş günü?",
    "Bütünleme sınavından alınan not nasıl değerlendirilir?",
    "Kurum içi yatay geçiş için not ortalaması kaç olmalı?",
    "Yaz öğretiminde en fazla kaç ders alınabilir?",
]


# ==============================================================================
# Kaynaklar (model + index yalnızca bir kez yüklenir)
# ==============================================================================

@st.cache_resource(show_spinner="Model yükleniyor…")
def get_embedding_model() -> SentenceTransformer:
    return SentenceTransformer(EMBEDDING_MODEL_NAME)


@st.cache_resource(show_spinner="Mevzuat dizini yükleniyor…")
def get_index_and_metadata():
    return load_index_and_metadata()


@st.cache_data(ttl=30, show_spinner=False)
def check_ollama() -> bool:
    return retrieval.ollama_available()


try:
    embedding_model = get_embedding_model()
    faiss_index, chunk_metadata, passage_owners = get_index_and_metadata()
except FileNotFoundError as e:
    st.error(
        f"Mevzuat dizini bulunamadı: `{e}`\n\n"
        "Önce şu iki komutu çalıştırın:\n\n```bash\npython data_processor.py\npython vector_storage.py\n```",
        icon=":material/error:",
    )
    st.stop()

doc_count = len({c["source_file"] for c in chunk_metadata})
chunk_by_id = {c["id"]: c for c in chunk_metadata}
ollama_ok = check_ollama()

st.session_state.setdefault("messages", [])
st.session_state.setdefault("pending_query", None)


# ==============================================================================
# Görünüm yardımcıları
# ==============================================================================

def madde_label(chunk: Dict[str, Any]) -> str:
    """Madde etiketi: 'Madde 2.3 · Staj Süresi'"""
    c = retrieval.citation(chunk)
    return c["madde"] + (f" · {c['madde_title']}" if c["madde_title"] else "")


def where_label(chunk: Dict[str, Any]) -> str:
    c = retrieval.citation(chunk)
    return c["document"] + (f" › {c['part']}" if c["part"] else "")


@st.dialog("Madde", width="large")
def madde_penceresi(chunk_id: str) -> None:
    chunk = chunk_by_id.get(chunk_id)
    if not chunk:
        st.write("Bu madde bulunamadı.")
        return
    st.markdown(
        f"<div class='pencere-yer'>{html.escape(where_label(chunk))}</div>"
        f"<div class='pencere-baslik'>{html.escape(madde_label(chunk))}</div>"
        f"<div class='madde-metni'>{html.escape(retrieval.full_madde(chunk, chunk_metadata))}</div>",
        unsafe_allow_html=True,
    )


def render_sources(evidence: List[Dict[str, Any]], key: str) -> None:
    """Cevabın dayandığı maddeler: etiket (tıklanınca tam metin) + yönerge adı."""
    if not evidence:
        return
    with st.container(key=f"kaynak_{key}", horizontal=True, gap="small"):
        for n, chunk in enumerate(evidence[:3]):
            if st.button(madde_label(chunk), key=f"ac_{key}_{n}", help="Maddenin tam metnini aç"):
                madde_penceresi(chunk["id"])
    # Yönerge adı bir kez; ek(ler) varsa yanına
    places: Dict[str, List[str]] = {}
    for c in evidence[:3]:
        cit = retrieval.citation(c)
        parts = places.setdefault(cit["document"], [])
        if cit["part"] and cit["part"] not in parts:
            parts.append(cit["part"])
    line = " · ".join(doc + "".join(f" › {p}" for p in parts) for doc, parts in places.items())
    st.markdown(f"<div class='kaynak-yer'>{html.escape(line)}</div>", unsafe_allow_html=True)


def render_other_sources(sources: List[Dict[str, Any]], label: str, key: str) -> None:
    if not sources:
        return
    with st.expander(label):
        for n, src in enumerate(sources):
            preview = src["text"][:200].rsplit(" ", 1)[0] + "…" if len(src["text"]) > 200 else src["text"]
            if st.button(madde_label(src), key=f"diger_{key}_{n}", type="tertiary"):
                madde_penceresi(src["id"])
            st.caption(f"{where_label(src)}  \n{preview}")


def render_debug(entry: Dict[str, Any]) -> None:
    rows = [{
        "kaynak": retrieval.source_label(s)[:70],
        "hibrit": round(s.get("hybrid_score", 0), 2),
        "semantik": round(s.get("semantic_score", 0), 2),
        "bm25": round(s.get("bm25_score", 0), 2),
        "başlık": round(s.get("title_score", 0), 2),
        "kapsama": round(s.get("coverage", 0), 2),
    } for s in entry.get("sources", [])]
    with st.expander("Geliştirici ayrıntıları"):
        st.caption(f"Yanıt modu: {entry.get('mode')} · Anahtar kökler: {', '.join(entry.get('keywords', [])) or '-'}")
        if rows:
            st.dataframe(rows, hide_index=True, width="stretch")


def render_answer(entry: Dict[str, Any], key: str, show_debug: bool) -> None:
    if entry.get("not_found"):
        st.markdown(f"<p class='bulunamadi'>{html.escape(entry['content'])}</p>", unsafe_allow_html=True)
        st.caption("Bölümün ya da birimin adını ekleyerek tekrar sorabilirsin.")
        render_other_sources(entry.get("sources", [])[:3], "En yakın maddeler", key)
    else:
        evidence = entry.get("evidence") or []
        if entry.get("mode", "").startswith("LLM"):
            st.markdown(f"<p class='cevap'>{html.escape(entry['content'])}</p>", unsafe_allow_html=True)
        else:
            st.markdown("<div class='ust-not'>Yönergede şöyle yazıyor</div>"
                        f"<p class='cevap-alinti'>{html.escape(entry['content'])}</p>", unsafe_allow_html=True)
        render_sources(evidence, key)
        shown = {c["id"] for c in evidence}
        others = [s for s in entry.get("sources", []) if s["id"] not in shown][:4]
        render_other_sources(others, "Diğer ilgili maddeler", key)
    if show_debug:
        render_debug(entry)


def ask(question: str, use_llm: bool) -> Dict[str, Any]:
    res = retrieval.answer(question, embedding_model, faiss_index, chunk_metadata, passage_owners, use_llm=use_llm)
    return {
        "role": "assistant",
        "content": res.answer,
        "not_found": res.not_found,
        "evidence": res.evidence,
        "sources": res.results,
        "mode": res.answer_mode,
        "keywords": retrieval.keyword_labels(res.keywords),
    }


def queue_example(question: str) -> None:
    st.session_state["pending_query"] = question


# ==============================================================================
# Kenar çubuğu: ayarlar
# ==============================================================================

PLACEHOLDER = "Sorunu yaz, örn. yazılım mühendisliği öğrencisi ne zaman staj yapar?"
LLM_LABEL = "Anlatarak"
QUOTE_LABEL = "Alıntı"
# 21st.dev tarzı soru kutusu varsayılan; MEVZUAT_NATIVE_INPUT=1 ile ya da
# Streamlit eskiyse Streamlit'in kendi sohbet kutusu kullanılır.
use_custom_input = soru_kutusu_hazir() and os.environ.get("MEVZUAT_NATIVE_INPUT", "0") != "1"

with st.sidebar:
    st.subheader("Ayarlar")
    if use_custom_input:
        use_llm = False  # soru kutusundaki seçime göre aşağıda belirlenir
    else:
        mode = st.radio("Cevap biçimi", [LLM_LABEL, QUOTE_LABEL], index=0 if ollama_ok else 1,
                        disabled=not ollama_ok,
                        help="Anlatarak: bulunan maddelerden kısa bir cevap yazar. Alıntı: maddenin kendi cümleleri.")
        use_llm = ollama_ok and mode == LLM_LABEL
    if not ollama_ok:
        st.caption(f"Yerel dil modeli çalışmıyor; cevaplar yönergeden alıntı. "
                   f"Anlatarak cevap için Ollama ve {retrieval.OLLAMA_MODEL} gerekir (README).")
    show_debug = st.toggle("Geliştirici ayrıntıları", value=False,
                           help="Skorları ve anahtar kelimeleri her yanıtın altında gösterir.")
    st.divider()
    st.caption(f"{doc_count} yönetmelik ve yönerge · {len(chunk_metadata):,} madde parçası".replace(",", "."))
    st.caption(f"Arama modeli: {EMBEDDING_MODEL_NAME.split('/')[-1]} · tamamen yerel")
    if st.button("Sohbeti temizle", icon=":material/delete_sweep:", width="stretch"):
        st.session_state["messages"] = []
        st.rerun()

# ==============================================================================
# Soru kutusu
# ==============================================================================

if use_custom_input:
    answer_modes = [
        {"id": "llm", "label": LLM_LABEL,
         "hint": ("Bulunan maddelerden kısa ve samimi bir cevap yazar."
                  if ollama_ok else f"Ollama ve {retrieval.OLLAMA_MODEL} kurulunca açılır."),
         "disabled": not ollama_ok},
        {"id": "alinti", "label": QUOTE_LABEL, "hint": "Maddenin kendi cümlelerini gösterir."},
    ]
    # Ekranın altına sabitlenir (st.chat_input gibi); eski sürümlerde akışta kalır
    with getattr(st, "bottom", None) or st.container():
        box = soru_kutusu(placeholder=PLACEHOLDER, modes=answer_modes, mode="llm" if ollama_ok else "alinti")
    use_llm = ollama_ok and box.get("mode") == "llm"
    submitted = box.get("submit") or {}
    typed = (submitted.get("text") or "").strip() or None
else:
    typed = st.chat_input(PLACEHOLDER)
question = typed or st.session_state.pop("pending_query", None)

# ==============================================================================
# Sayfa
# ==============================================================================

st.markdown("<div class='ust-satir'><span class='ad'>Mevzuat Asistanı</span>"
            "<span class='kurum'>İstanbul Gedik Üniversitesi</span></div>", unsafe_allow_html=True)

if not st.session_state["messages"] and not question:
    st.markdown(
        "<h1 class='baslik'>Yönetmelikte ne yazıyor? Kısaca sor.</h1>"
        f"<p class='alt-baslik'>{doc_count} yönetmelik ve yönergeye bakıp kısa bir cevap verir, "
        "cevabın dayandığı maddeyi de gösterir. Mevzuatta karşılığı yoksa tahmin yürütmez, bulamadım der.</p>"
        "<div class='etiket'>Örnek sorular</div>",
        unsafe_allow_html=True,
    )
    with st.container(key="ornekler"):
        for n, q in enumerate(EXAMPLE_QUESTIONS):
            st.button(q, key=f"ornek_{n}", on_click=queue_example, args=(q,),
                      icon=":material/arrow_outward:", type="tertiary", width="stretch")
    if not ollama_ok:
        st.markdown(
            "<div class='not'>Şu an cevaplar yönergeden alıntı. Anlatarak, samimi cevaplar için "
            f"bilgisayarında Ollama ile {html.escape(retrieval.OLLAMA_MODEL)} modelinin çalışması gerekiyor.</div>",
            unsafe_allow_html=True,
        )

for n, message in enumerate(st.session_state["messages"]):
    if message["role"] == "user":
        st.markdown(f"<div class='soru'><span>{html.escape(message['content'])}</span></div>", unsafe_allow_html=True)
    else:
        render_answer(message, str(n), show_debug)

if question:
    st.session_state["messages"].append({"role": "user", "content": question})
    st.markdown(f"<div class='soru'><span>{html.escape(question)}</span></div>", unsafe_allow_html=True)
    with st.spinner("Yönetmeliklere bakıyorum…"):
        entry = ask(question, use_llm)
    st.session_state["messages"].append(entry)
    render_answer(entry, str(len(st.session_state["messages"]) - 1), show_debug)
