"""
app.py
======
Mevzuat Asistanı - Streamlit arayüzü

Temel ilke: asistan YALNIZCA mevzuat metinlerinden yanıt verir. Mevzuatta
karşılığı olmayan sorulara "bulamadım" der; genel bilgiyle yanıt üretmez.

Arayüz ilkeleri:
    * Yanıt bir bakışta okunur: 1-2 cümle + tek satır kaynak (döküman, madde).
    * Maddenin tam metni ve diğer ilgili maddeler isteyene açılır, kapalı gelir.
    * Skorlar, anahtar kelimeler gibi teknik ayrıntılar yalnızca
      "Geliştirici ayrıntıları" açıkken görünür.
    * Renkler .streamlit/config.toml'daki açık/koyu temadan gelir; özel CSS
      yalnızca tipografi için kullanılır, böylece iki temada da okunur.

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
    page_icon=":material/balance:",
    layout="centered",
    initial_sidebar_state="collapsed",
)

# Yalnızca tipografi: renkler temadan miras alınır (açık ve koyu temada çalışır)
st.markdown(
    """
    <style>
    .yanit-metni {
        font-family: "Iowan Old Style", "Palatino Linotype", Palatino, Georgia, "Times New Roman", serif;
        font-size: 1.12rem; line-height: 1.65; margin: 0.1rem 0 0.6rem 0;
    }
    .madde-metni {
        font-family: "Iowan Old Style", "Palatino Linotype", Palatino, Georgia, "Times New Roman", serif;
        font-size: 1rem; line-height: 1.7; white-space: pre-line;
    }
    .kaynak-satiri { font-size: 0.9rem; opacity: 0.85; line-height: 1.45; }
    .bos-durum { opacity: 0.85; line-height: 1.6; }
    @media (prefers-reduced-motion: reduce) { * { transition: none !important; animation: none !important; } }
    </style>
    """,
    unsafe_allow_html=True,
)

EXAMPLE_QUESTIONS = [
    "Meslek yüksekokulunda staj kaç iş günü?",
    "Bütünleme sınavından alınan not nasıl değerlendirilir?",
    "Kurum içi yatay geçiş için not ortalaması kaç olmalı?",
    "Çift ana dal programına kimler başvurabilir?",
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
ollama_ok = check_ollama()

st.session_state.setdefault("messages", [])
st.session_state.setdefault("pending_query", None)


# ==============================================================================
# Görünüm yardımcıları
# ==============================================================================

def citation_line(chunk: Dict[str, Any]) -> None:
    """Kaynak satırı: madde rozeti + döküman adı (varsa ek adı)."""
    c = retrieval.citation(chunk)
    title = f" ({c['madde_title']})" if c["madde_title"] else ""
    st.badge(f"{c['madde']}{title}", icon=":material/bookmark:", color="blue")
    where = html.escape(c["document"]) + (f" › {html.escape(c['part'])}" if c["part"] else "")
    st.markdown(f"<div class='kaynak-satiri'>{where}</div>", unsafe_allow_html=True)


def render_other_sources(sources: List[Dict[str, Any]], label: str) -> None:
    if not sources:
        return
    with st.expander(label, icon=":material/library_books:"):
        for src in sources:
            c = retrieval.citation(src)
            head = c["madde"] + (f" · {c['madde_title']}" if c["madde_title"] else "")
            where = c["document"] + (f" › {c['part']}" if c["part"] else "")
            preview = src["text"][:220].rsplit(" ", 1)[0] + "…" if len(src["text"]) > 220 else src["text"]
            st.markdown(f"**{html.escape(head)}**  \n<span class='kaynak-satiri'>{html.escape(where)}</span>",
                        unsafe_allow_html=True)
            st.caption(preview)


def render_debug(entry: Dict[str, Any]) -> None:
    rows = [{
        "kaynak": retrieval.source_label(s)[:70],
        "hibrit": round(s.get("hybrid_score", 0), 2),
        "semantik": round(s.get("semantic_score", 0), 2),
        "bm25": round(s.get("bm25_score", 0), 2),
        "başlık": round(s.get("title_score", 0), 2),
        "kapsama": round(s.get("coverage", 0), 2),
    } for s in entry.get("sources", [])]
    with st.expander("Geliştirici ayrıntıları", icon=":material/code:"):
        st.caption(f"Yanıt modu: {entry.get('mode')} · Anahtar kökler: {', '.join(entry.get('keywords', [])) or '-'}")
        if rows:
            st.dataframe(rows, hide_index=True, width="stretch")


def render_answer(entry: Dict[str, Any], show_debug: bool) -> None:
    if entry.get("not_found"):
        st.info(retrieval.NOT_FOUND_MESSAGE, icon=":material/search_off:")
        st.caption("Soruyu farklı kelimelerle ya da ilgili birimin adını ekleyerek sormayı deneyebilirsiniz.")
        render_other_sources(entry.get("sources", [])[:3], "En yakın maddeler (soruyu karşılamıyor)")
    else:
        st.markdown(f"<p class='yanit-metni'>{html.escape(entry['content'])}</p>", unsafe_allow_html=True)
        evidence = entry.get("evidence") or []
        if evidence:
            citation_line(evidence[0])
            with st.expander("Maddenin tam metni", icon=":material/article:"):
                full = retrieval.full_madde(evidence[0], chunk_metadata)
                st.markdown(f"<div class='madde-metni'>{html.escape(full)}</div>", unsafe_allow_html=True)
        others = [s for s in entry.get("sources", []) if not evidence or s["id"] != evidence[0]["id"]][:4]
        render_other_sources(others, f"Diğer ilgili maddeler ({len(others)})")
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


def queue_example() -> None:
    choice = st.session_state.get("example_pick")
    if choice:
        st.session_state["pending_query"] = choice
        st.session_state["example_pick"] = None


# ==============================================================================
# Kenar çubuğu: ayarlar
# ==============================================================================

PLACEHOLDER = "Sorunuzu yazın, örn. Yazılım mühendisliği öğrencisi ne zaman staj yapar?"
LLM_HINT = ("Alıntı: yanıt, bulunan maddenin kendi cümleleridir. "
            "Yerel dil modeli: yalnızca bulunan maddelere dayanarak kısa bir yanıt yazar ve madde gösterir.")
# 21st.dev tarzı soru kutusu varsayılan; MEVZUAT_NATIVE_INPUT=1 ile ya da
# Streamlit eskiyse Streamlit'in kendi sohbet kutusu kullanılır.
use_custom_input = soru_kutusu_hazir() and os.environ.get("MEVZUAT_NATIVE_INPUT", "0") != "1"

with st.sidebar:
    st.subheader("Ayarlar")
    if use_custom_input:
        if not ollama_ok:
            st.caption("Ollama bu bilgisayarda çalışmadığı için yanıtlar maddeden alıntıdır.")
        use_llm = False  # soru kutusundaki seçime göre aşağıda belirlenir
    else:
        mode = st.radio(
            "Yanıt biçimi",
            ["Maddeden alıntı", "Yerel dil modeli (Ollama)"],
            index=0,
            disabled=not ollama_ok,
            help=LLM_HINT,
        )
        if not ollama_ok:
            st.caption("Ollama bu bilgisayarda çalışmadığı için yalnızca alıntı kullanılabilir.")
        use_llm = ollama_ok and mode.startswith("Yerel")
    show_debug = st.toggle("Geliştirici ayrıntıları", value=False,
                           help="Skorları ve anahtar kelimeleri her yanıtın altında gösterir.")
    st.divider()
    st.caption(f"{doc_count} yönetmelik ve yönerge · {len(chunk_metadata):,} madde parçası".replace(",", "."))
    st.caption(f"Model: {EMBEDDING_MODEL_NAME.split('/')[-1]} · tamamen yerel")
    if st.button("Sohbeti temizle", icon=":material/delete_sweep:", width="stretch"):
        st.session_state["messages"] = []
        st.rerun()

# ==============================================================================
# Üst bölüm ve sohbet
# ==============================================================================

st.title("Mevzuat Asistanı")
st.markdown(
    f"İstanbul Gedik Üniversitesi'nin **{doc_count} yönetmelik ve yönergesinde** arar. "
    "Her yanıt bir maddeye dayanır ve o maddeyi gösterir."
)
st.caption(":material/verified_user: Yalnızca mevzuattan yanıt verir. Karşılığı yoksa tahmin yürütmez, \"bulamadım\" der.")

if use_custom_input:
    answer_modes = [
        {"id": "alinti", "label": "Maddeden alıntı",
         "hint": "Yanıt, bulunan maddenin kendi cümleleridir."},
        {"id": "llm", "label": "Yerel dil modeli",
         "hint": ("Bulunan maddelere dayanarak kısa bir yanıt yazar."
                  if ollama_ok else "Ollama bu bilgisayarda çalışmıyor."),
         "disabled": not ollama_ok},
    ]
    # Ekranın altına sabitlenir (st.chat_input gibi); eski sürümlerde akışta kalır
    with getattr(st, "bottom", None) or st.container():
        box = soru_kutusu(placeholder=PLACEHOLDER, modes=answer_modes, mode="alinti")
    use_llm = ollama_ok and box.get("mode") == "llm"
    submitted = box.get("submit") or {}
    typed = (submitted.get("text") or "").strip() or None
else:
    typed = st.chat_input(PLACEHOLDER)
question = typed or st.session_state.pop("pending_query", None)

if not st.session_state["messages"] and not question:
    st.write("")
    st.markdown("<div class='bos-durum'>Bir soru yazın ya da örneklerden birini seçin:</div>", unsafe_allow_html=True)
    st.pills("Örnek sorular", EXAMPLE_QUESTIONS, key="example_pick", on_change=queue_example,
             label_visibility="collapsed")

for message in st.session_state["messages"]:
    avatar = ":material/person:" if message["role"] == "user" else ":material/balance:"
    with st.chat_message(message["role"], avatar=avatar):
        if message["role"] == "user":
            st.markdown(message["content"])
        else:
            render_answer(message, show_debug)

if question:
    st.session_state["messages"].append({"role": "user", "content": question})
    with st.chat_message("user", avatar=":material/person:"):
        st.markdown(question)
    with st.chat_message("assistant", avatar=":material/balance:"):
        with st.spinner("Mevzuatta aranıyor…"):
            entry = ask(question, use_llm)
        render_answer(entry, show_debug)
    st.session_state["messages"].append(entry)
