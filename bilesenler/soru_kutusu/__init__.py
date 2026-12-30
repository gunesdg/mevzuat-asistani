"""
Soru kutusu
===========
21st.dev'deki "AI chat input" (@jahed) bileşeninin görünüm ve davranışını
Streamlit'e taşır. Orijinal bileşen React + Tailwind ile yazılmıştır; burada
aynı tasarım düz HTML, CSS ve JavaScript ile yeniden kurulup
``st.components.v2`` ile çalıştırılır. Böylece Node.js, npm ya da derleme
adımı gerekmez; ``pip install -r requirements.txt`` yeterlidir.

Kullanım:
    from bilesenler.soru_kutusu import soru_kutusu, kullanilabilir

    sonuc = soru_kutusu(
        placeholder="Sorunuzu yazın…",
        modes=[{"id": "alinti", "label": "Maddeden alıntı"}],
        mode="alinti",
    )
    if sonuc.submit:          # {"text": "...", "mode": "alinti"} ya da None
        ...
    sonuc.mode                # seçili yanıt biçimi

Streamlit bu bileşeni desteklemiyorsa (1.51'den eski sürüm) ``kullanilabilir()``
False döner; uygulama o durumda ``st.chat_input``'a geri döner.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import streamlit as st

_KLASOR = Path(__file__).parent
_AD = "mevzuat_asistani.soru_kutusu"


def _oku(dosya: str) -> str:
    return (_KLASOR / dosya).read_text(encoding="utf-8")


def _kaydet():
    try:
        from streamlit.components.v2 import component
    except Exception:  # Streamlit < 1.51
        return None
    return component(_AD, html=_oku("kutu.html"), css=_oku("kutu.css"), js=_oku("kutu.js"))


_cizici = _kaydet()


def kullanilabilir() -> bool:
    return _cizici is not None


def _bos() -> None:
    # Değerler sonuç nesnesinden okunur; Streamlit her durum ve tetik anahtarı
    # için bir geri çağırma ister.
    return None


def soru_kutusu(
    *,
    placeholder: str,
    modes: List[Dict[str, Any]],
    mode: Optional[str] = None,
    key: str = "soru_kutusu",
):
    """Soru kutusunu çizer ve ``submit`` / ``mode`` alanları olan sonucu döndürür."""
    if _cizici is None:
        raise RuntimeError("Bu Streamlit sürümü st.components.v2 desteklemiyor.")
    secili = mode or (modes[0]["id"] if modes else "")
    return _cizici(
        key=key,
        data={"placeholder": placeholder, "modes": modes, "mode": secili},
        default={"mode": secili},
        on_submit_change=_bos,
        on_mode_change=_bos,
    )
