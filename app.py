"""
app.py
======
Mevzuat Asistanı - Streamlit arayüzü

Temel ilke: asistan YALNIZCA mevzuat metinlerinden yanıt verir. Mevzuatta
karşılığı olmayan sorulara "bulamadım" der; genel bilgiyle yanıt üretmez.

Tamamen yerel çalışan bu uygulama:
    1. Soruyu yerel embedding modeliyle vektörleştirir.
    2. FAISS index'inde geniş bir aday havuzu bulur.
    3. Adayları hibrit skorla (%70 semantik + %30 anahtar kelime) yeniden sıralar
       -> yanlış fakültenin dökümanının öne çıkmasını engeller.
    4. Yanıtı, bulunan maddeden alıntı olarak (varsayılan) ya da bilgisayarda
       Ollama çalışıyorsa yerel bir LLM ile kaynaklı olarak üretir.
    5. Kaynak maddeleri kartlar halinde gösterir; sohbet geçmişini tutar.

Çalıştırma:
    streamlit run app.py
"""

from __future__ import annotations

import html
from typing import Any, Dict, List

import streamlit as st
from sentence_transformers import SentenceTransformer

import retrieval
from vector_storage import EMBEDDING_MODEL_NAME, load_index_and_metadata

# ==============================================================================
# SAYFA KONFİGÜRASYONU (dosyadaki İLK Streamlit komutu olmalı)
# ==============================================================================

st.set_page_config(
    page_title="Mevzuat Asistanı",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    .stApp { background-color: #0E1117; color: #E6E6E6; }
    section[data-testid="stSidebar"] { background-color: #161A23; border-right: 1px solid #262B36; }
    h1, h2, h3 { color: #F5F5F5; }
    .stChatMessage { background-color: #1A1F2B; border-radius: 14px; padding: 4px 8px; border: 1px solid #262B36; }
    .kaynak-kart {
        background: linear-gradient(145deg, #1A1F2B, #151922);
        border: 1px solid #2E3444; border-left: 4px solid #6C8EF5;
        border-radius: 10px; padding: 14px 16px; margin-bottom: 10px;
    }
    .kaynak-baslik { font-weight: 600; color: #8FA8F8; font-size: 0.95rem; margin-bottom: 4px; }
    .kaynak-meta { font-size: 0.78rem; color: #8A93A6; margin-bottom: 8px; }
    .kaynak-metin { font-size: 0.88rem; color: #D4D7DD; line-height: 1.5; white-space: pre-line; }
    .ilke-kutu {
        background-color: #16202F; border: 1px solid #2E3D5C; border-radius: 10px;
        padding: 10px 14px; margin: 4px 0 14px 0; font-size: 0.9rem; color: #C9D6F2;
    }
    .skor-etiket {
        display: inline-block; background-color: #23283580; color: #93C47D;
        border-radius: 6px; padding: 1px 8px; font-size: 0.72rem; margin-left: 6px;
    }
    [data-testid="stChatInput"] { background-color: #161A23; }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

EXAMPLE_QUESTIONS = [
    "Meslek yüksekokulunda staj süresi kaç iş günü?",
    "Bütünleme sınavına kimler girebilir?",
    "Yatay geçiş için genel not ortalaması şartı nedir?",
    "Çift ana dal programına başvuru şartları nelerdir?",
]


# ==============================================================================
# CACHE'LENMİŞ KAYNAKLAR (model + index yalnızca bir kez yüklenir)
# ==============================================================================

@st.cache_resource(show_spinner="🔄 Embedding modeli yükleniyor...")
def get_embedding_model() -> SentenceTransformer:
    return SentenceTransformer(EMBEDDING_MODEL_NAME)


@st.cache_resource(show_spinner="🔄 FAISS index yükleniyor...")
def get_index_and_metadata():
    return load_index_and_metadata()


@st.cache_data(ttl=30, show_spinner=False)
def check_ollama() -> bool:
    return retrieval.ollama_available()


# ==============================================================================
# YARDIMCILAR
# ==============================================================================

def render_sources(sources: List[Dict[str, Any]]) -> None:
    """Kaynak kartlarını çizer. Döküman metni HTML olarak kaçışlanır."""
    for src in sources:
        title = html.escape(src.get("document_title") or src["source_file"])
        madde = html.escape(src.get("madde_no") or "Genel")
        madde_title = html.escape(src.get("madde_title") or "")
        section = html.escape(src.get("section") or "-")
        body = src["text"]
        body = html.escape(body[:700] + ("..." if len(body) > 700 else ""))
        st.markdown(
            f"""
            <div class="kaynak-kart">
                <div class="kaynak-baslik">📄 {title}
                    <span class="skor-etiket">skor: {src.get('hybrid_score', 0):.2f}</span>
                </div>
                <div class="kaynak-meta">{madde}{' · ' + madde_title if madde_title else ''} · Bölüm: {section}
                    · Dosya: {html.escape(src['source_file'])}</div>
                <div class="kaynak-metin">{body}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def init_session_state() -> None:
    st.session_state.setdefault("messages", [])  # [{"role", "content", "sources", "mode"}]
    st.session_state.setdefault("query_count", 0)
    st.session_state.setdefault("pending_query", None)


init_session_state()

# ==============================================================================
# KAYNAK YÜKLEME
# ==============================================================================

try:
    embedding_model = get_embedding_model()
    faiss_index, chunk_metadata, passage_owners = get_index_and_metadata()
except FileNotFoundError as e:
    st.error(
        f"⚠️ Vektör veritabanı bulunamadı.\n\n`{e}`\n\n"
        "Lütfen sırasıyla şu komutları çalıştırın:\n\n"
        "```bash\npython data_processor.py\npython vector_storage.py\n```"
    )
    st.stop()

doc_count = len({c["source_file"] for c in chunk_metadata})
ollama_ok = check_ollama()

# ==============================================================================
# SIDEBAR
# ==============================================================================

with st.sidebar:
    st.markdown("## 📚 Mevzuat Asistanı")
    st.caption("Yalnızca mevzuattan • Yerel • Ücretsiz")
    st.divider()

    c1, c2 = st.columns(2)
    c1.metric("Döküman", doc_count)
    c2.metric("Madde parçası", len(chunk_metadata))

    st.markdown("**Yanıt modu**")
    mode = st.radio(
        "Yanıt modu",
        ["Alıntı (LLM'siz)", f"Yerel LLM (Ollama · {retrieval.OLLAMA_MODEL})"],
        index=0,
        label_visibility="collapsed",
        disabled=not ollama_ok,
        help=None if ollama_ok else "Ollama bu bilgisayarda çalışmıyor; yalnızca alıntı modu kullanılabilir.",
    )
    use_llm = ollama_ok and mode.startswith("Yerel")
    if not ollama_ok:
        st.caption("Ollama bulunamadı. Alıntı modu, yanıtı doğrudan madde metninden seçer.")

    st.divider()
    st.markdown("**Örnek sorular**")
    for q in EXAMPLE_QUESTIONS:
        if st.button(q, use_container_width=True, key=f"ex_{q}"):
            st.session_state["pending_query"] = q

    st.divider()
    st.metric("Bu oturumdaki soru sayısı", st.session_state["query_count"])
    if st.button("🗑️ Sohbeti temizle", use_container_width=True):
        st.session_state["messages"] = []
        st.session_state["query_count"] = 0
        st.rerun()
    st.caption(f"Embedding: `{EMBEDDING_MODEL_NAME.split('/')[-1]}`")

# ==============================================================================
# ANA ALAN
# ==============================================================================

st.title("📚 Mevzuat Asistanı")
st.markdown(
    f"""<div class="ilke-kutu">🔒 <b>Yalnızca mevzuattan yanıt verir.</b>
    Her yanıt İstanbul Gedik Üniversitesi'nin {doc_count} yönetmelik ve yönergesinden birindeki
    bir maddeye dayanır ve o maddeyi kaynak olarak gösterir. Mevzuatta karşılığı olmayan
    sorulara tahminle yanıt vermez, "bulamadım" der.</div>""",
    unsafe_allow_html=True,
)

for message in st.session_state["messages"]:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("sources"):
            st.caption(f"Yanıt modu: {message.get('mode', 'alıntı')}")
            label = ("🔎 En yakın maddeler (soruyu karşılamıyor)" if message.get("not_found")
                     else f"📎 {len(message['sources'])} kaynak madde")
            with st.expander(label, expanded=False):
                render_sources(message["sources"])

typed = st.chat_input("Örn: Meslek yüksekokulunda staj süresi kaç iş günü?")
user_query = typed or st.session_state.pop("pending_query", None)

if user_query:
    st.session_state["messages"].append({"role": "user", "content": user_query, "sources": []})
    st.session_state["query_count"] += 1
    with st.chat_message("user"):
        st.markdown(user_query)

    with st.chat_message("assistant"):
        spinner = "🧠 Yerel LLM yanıt yazıyor..." if use_llm else "🔍 İlgili maddeler aranıyor..."
        with st.spinner(spinner):
            res = retrieval.answer(user_query, embedding_model, faiss_index, chunk_metadata, passage_owners, use_llm=use_llm)

        if res.not_found:
            st.info(res.answer, icon="🔒")
        else:
            st.markdown(res.answer)
        if res.results:
            st.caption(f"Yanıt modu: {res.answer_mode} · Anahtar kelimeler: {', '.join(retrieval.keyword_labels(res.keywords)[:8]) or '-'}")
            if res.not_found:
                with st.expander("🔎 En yakın maddeler (soruyu karşılamıyor)", expanded=False):
                    render_sources(res.results[:3])
            else:
                with st.expander(f"📎 {len(res.results)} kaynak madde", expanded=True):
                    render_sources(res.results)

    st.session_state["messages"].append({
        "role": "assistant", "content": res.answer, "mode": res.answer_mode, "not_found": res.not_found,
        "sources": res.results[:3] if res.not_found else res.results,
    })
