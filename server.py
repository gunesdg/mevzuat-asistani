"""
server.py
=========
Mevzuat Asistanı - web arayüzü ve API

Arayüz (web/ klasöründeki derlenmiş React uygulaması) ile arama/cevap kodunu
(retrieval.py) aynı küçük Python sunucusunda çalıştırır. Node.js gerekmez:
web/ klasörü depoda hazır gelir.

Çalıştırma:
    python server.py            # http://127.0.0.1:8765 adresini tarayıcıda açar
    python server.py --port 8080 --no-browser

API:
    GET  /api/durum              -> döküman sayısı, dil modeli çalışıyor mu
    POST /api/sor {soru, bicim}  -> cevap + dayandığı maddeler (bicim: "anlatarak" | "alinti")
    GET  /api/madde/{id}         -> maddenin tam metni
"""

from __future__ import annotations

import argparse
import asyncio
import socket
import threading
import time
import webbrowser
from pathlib import Path
from typing import Any, Dict, List, Optional

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

import retrieval
from vector_storage import EMBEDDING_MODEL_NAME, load_index_and_metadata

BASE_DIR = Path(__file__).resolve().parent
WEB_DIR = BASE_DIR / "web"


class Kaynaklar:
    """Model ve index ilk istekte bir kez yüklenir."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.model = None
        self.index = None
        self.metadata: List[Dict[str, Any]] = []
        self.owners = None
        self.by_id: Dict[str, Dict[str, Any]] = {}
        self._ollama_checked = 0.0
        self._ollama_ok = False

    def yukle(self) -> "Kaynaklar":
        with self._lock:
            if self.model is None:
                from sentence_transformers import SentenceTransformer

                self.index, self.metadata, self.owners = load_index_and_metadata()
                self.by_id = {c["id"]: c for c in self.metadata}
                self.model = SentenceTransformer(EMBEDDING_MODEL_NAME)
        return self

    def ollama(self) -> bool:
        if time.time() - self._ollama_checked > 30:
            self._ollama_ok = retrieval.ollama_available()
            self._ollama_checked = time.time()
        return self._ollama_ok


kaynak = Kaynaklar()
app = FastAPI(title="Mevzuat Asistanı", docs_url=None, redoc_url=None)


def madde_json(chunk: Dict[str, Any], full: bool = False) -> Dict[str, Any]:
    c = retrieval.citation(chunk)
    out = {
        "id": chunk["id"],
        "madde": c["madde"],
        "baslik": c["madde_title"],
        "yonerge": c["document"],
        "ek": c["part"],
        "ozet": chunk["text"][:220].rsplit(" ", 1)[0] + ("…" if len(chunk["text"]) > 220 else ""),
    }
    if full:
        out["metin"] = retrieval.full_madde(chunk, kaynak.metadata)
    return out


class Soru(BaseModel):
    soru: str = Field(min_length=2, max_length=500)
    bicim: str = "anlatarak"


@app.get("/api/durum")
def durum() -> Dict[str, Any]:
    try:
        k = kaynak.yukle()
    except FileNotFoundError as exc:
        return {"uygulama": "mevzuat-asistani", "hazir": False, "hata": f"Mevzuat dizini bulunamadı ({exc}). Önce python data_processor.py ve python vector_storage.py çalıştırın."}
    return {
        "uygulama": "mevzuat-asistani",
        "hazir": True,
        "dokuman": len({c["source_file"] for c in k.metadata}),
        "madde": len(k.metadata),
        "dil_modeli": k.ollama(),
        "dil_modeli_adi": retrieval.OLLAMA_MODEL,
    }


@app.post("/api/sor")
def sor(body: Soru) -> Dict[str, Any]:
    try:
        k = kaynak.yukle()
    except FileNotFoundError as exc:
        raise HTTPException(503, f"Mevzuat dizini bulunamadı: {exc}") from exc
    use_llm = body.bicim == "anlatarak" and k.ollama()
    res = retrieval.answer(body.soru.strip(), k.model, k.index, k.metadata, k.owners, use_llm=use_llm)
    shown = {c["id"] for c in res.evidence}
    return {
        "soru": body.soru.strip(),
        "cevap": res.answer,
        "bulunamadi": res.not_found,
        "bicim": "anlatarak" if res.answer_mode.startswith("LLM") else ("alinti" if not res.not_found else "yok"),
        "dayanak": [madde_json(c) for c in res.evidence[:3]],
        "diger": [madde_json(c) for c in res.results if c["id"] not in shown][:4],
    }


@app.get("/api/madde/{chunk_id}")
def madde(chunk_id: str) -> Dict[str, Any]:
    k = kaynak.yukle()
    chunk = k.by_id.get(chunk_id)
    if not chunk:
        raise HTTPException(404, "Madde bulunamadı")
    return madde_json(chunk, full=True)


# Derlenmiş arayüz: /assets/* dosyaları ve tek sayfa
if (WEB_DIR / "assets").exists():
    app.mount("/assets", StaticFiles(directory=WEB_DIR / "assets"), name="assets")


@app.get("/{path:path}", include_in_schema=False)
def sayfa(path: str) -> FileResponse:
    if path.startswith("api/"):
        raise HTTPException(404, "Böyle bir API adresi yok")
    target = (WEB_DIR / path).resolve()
    if path and target.is_file() and WEB_DIR.resolve() in target.parents:
        return FileResponse(target)
    index = WEB_DIR / "index.html"
    if not index.exists():
        raise HTTPException(500, "web/index.html bulunamadı. Depoyu yeniden indirin ya da frontend/ içinde npm run build çalıştırın.")
    return FileResponse(index)


def bos_port(host: str, port: int, deneme: int = 20) -> int:
    """
    İstenen port doluysa (ör. bilgisayarda 8000'de başka bir uygulama çalışıyorsa)
    sıradaki boş portu bulur. Böylece tarayıcı yanlışlıkla başka bir uygulamayı açmaz.
    """
    for p in range(port, port + deneme):
        # Önce biri bu portta cevap veriyor mu bak (Windows'ta bind tek başına yetmeyebilir)
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as c:
            c.settimeout(0.3)
            if c.connect_ex((host if host != "0.0.0.0" else "127.0.0.1", p)) == 0:
                continue
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind((host, p))
                return p
            except OSError:
                continue
    raise SystemExit(f"{port}-{port + deneme - 1} arasında boş port bulunamadı. --port ile başka bir port deneyin.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Mevzuat Asistanı web arayüzü")
    parser.add_argument("--host", default="127.0.0.1")
    # 8000 gibi yaygın portlarda başka uygulamalar sık çalıştığı için daha az kullanılan bir port
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-browser", action="store_true", help="Tarayıcıyı otomatik açma")
    args = parser.parse_args()

    port = bos_port(args.host, args.port)
    if port != args.port:
        print(f"\n⚠️  {args.port} portu başka bir uygulama tarafından kullanılıyor; {port} portu kullanılacak.")
    url = f"http://{args.host}:{port}"
    print(f"\n📚 Mevzuat Asistanı: {url}\n   Kapatmak için Ctrl+C\n")
    # Model ilk açılışta arka planda yüklenir; sayfa beklerken "hazırlanıyor" der.
    threading.Thread(target=lambda: _safe_load(), daemon=True).start()

    config = uvicorn.Config(app, host=args.host, port=port, log_level="warning")
    server = uvicorn.Server(config)
    if not args.no_browser:
        # Tarayıcı ancak sunucu gerçekten dinlemeye başlayınca açılır
        def ac() -> None:
            for _ in range(100):
                if server.started:
                    webbrowser.open(url)
                    return
                time.sleep(0.1)
        threading.Thread(target=ac, daemon=True).start()
    asyncio.run(_calistir(server))


async def _calistir(server: "uvicorn.Server") -> None:
    """
    Windows'ta tarayıcı bir bağlantıyı kapattığında asyncio, zararsız bir
    'WinError 10054' hata izi basar. Bu yalnızca gürültüdür; burada susturulur.
    """
    loop = asyncio.get_running_loop()
    varsayilan = loop.get_exception_handler()

    def handler(lp: asyncio.AbstractEventLoop, ctx: Dict[str, Any]) -> None:
        if isinstance(ctx.get("exception"), (ConnectionResetError, ConnectionAbortedError)):
            return
        if varsayilan is not None:
            varsayilan(lp, ctx)
        else:
            lp.default_exception_handler(ctx)

    loop.set_exception_handler(handler)
    await server.serve()


def _safe_load() -> Optional[Kaynaklar]:
    try:
        return kaynak.yukle()
    except FileNotFoundError:
        return None


if __name__ == "__main__":
    main()
