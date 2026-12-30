"""
vector_storage.py
==================
Bu modül, `data_processor.py` tarafından üretilen `output/mevzuat_chunks.json`
dosyasındaki metinleri, tamamen yerel ve ücretsiz bir embedding modeli olan
`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` ile vektörleştirir
ve hızlı benzerlik araması için bir FAISS index'i olarak diske kaydeder.

Çıktılar:
    output/mevzuat.index        -> FAISS vektör index dosyası
    output/mevzuat_metadata.json -> index sırasına karşılık gelen chunk metadata'sı

Kullanım:
    python vector_storage.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import List, Dict, Any

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from retrieval import build_passages

# ------------------------------------------------------------------------
# Sabitler / Konfigürasyon
# ------------------------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "output"
INPUT_JSON = OUTPUT_DIR / "mevzuat_chunks.json"
INDEX_PATH = OUTPUT_DIR / "mevzuat.index"
METADATA_PATH = OUTPUT_DIR / "mevzuat_metadata.json"
PASSAGES_PATH = OUTPUT_DIR / "mevzuat_passages.json"   # pasaj -> chunk eşlemesi

# Çok dilli, hafif ve Türkçe için iyi performans gösteren yerel embedding modeli.
EMBEDDING_MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

ENCODE_BATCH_SIZE = 32


# ------------------------------------------------------------------------
# Yardımcı Fonksiyonlar
# ------------------------------------------------------------------------

def load_chunks(input_path: Path = INPUT_JSON) -> List[Dict[str, Any]]:
    """data_processor.py çıktısı olan JSON dosyasını yükler."""
    if not input_path.exists():
        raise FileNotFoundError(
            f"'{input_path}' bulunamadı. Önce `python data_processor.py` çalıştırın."
        )
    with open(input_path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_embedding_model(model_name: str = EMBEDDING_MODEL_NAME) -> SentenceTransformer:
    """Yerel embedding modelini yükler (ilk çalıştırmada otomatik indirilir)."""
    print(f"🔄 Embedding modeli yükleniyor: {model_name}")
    model = SentenceTransformer(model_name)
    print("✅ Model yüklendi.")
    return model


def build_faiss_index(embeddings: np.ndarray) -> faiss.Index:
    """
    Kosinüs benzerliği için embedding'leri L2-normalize eder ve
    IndexFlatIP (Inner Product) tabanlı bir FAISS index'i oluşturur.

    Not: 108 dökümanlık ölçekte (birkaç bin chunk) IndexFlatIP hem yeterince
    hızlı hem de tam doğru (exact search) sonuç verir; IVF/HNSW gibi
    yaklaşık arama yapılarına gerek yoktur.
    """
    dimension = embeddings.shape[1]
    faiss.normalize_L2(embeddings)
    index = faiss.IndexFlatIP(dimension)
    index.add(embeddings)
    return index


def encode_passages(model: SentenceTransformer, texts: List[str]) -> np.ndarray:
    """
    Pasaj metinlerini batch halinde embedding vektörlerine dönüştürür.
    Model en fazla 128 token okuduğu için maddeler önce kısa pasajlara bölünür
    (bkz. retrieval.build_passages); her pasajın başında kısa döküman adı ve
    madde başlığı bulunur.
    """
    embeddings = model.encode(
        texts,
        batch_size=ENCODE_BATCH_SIZE,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=False,  # normalize işlemini FAISS aşamasında yapıyoruz
    )
    return embeddings.astype("float32")


def save_index(index: faiss.Index, index_path: Path = INDEX_PATH) -> None:
    index_path.parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(index_path))
    print(f"✅ FAISS index kaydedildi -> {index_path}")


def save_metadata(chunks: List[Dict[str, Any]], metadata_path: Path = METADATA_PATH) -> None:
    """
    FAISS index'teki her vektörün sırası, bu listedeki aynı sıradaki
    chunk'a karşılık gelir. app.py bu eşleşmeyi kullanarak arama
    sonuçlarındaki metni ve kaynağı geri getirir.
    """
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False, indent=2)
    print(f"✅ Metadata kaydedildi -> {metadata_path}")


# ------------------------------------------------------------------------
# Dışa Açık Yardımcı Fonksiyon (app.py tarafından da kullanılabilir)
# ------------------------------------------------------------------------

def load_index_and_metadata(
    index_path: Path = INDEX_PATH, metadata_path: Path = METADATA_PATH, passages_path: Path = PASSAGES_PATH
) -> tuple[faiss.Index, List[Dict[str, Any]], List[int]]:
    """
    Daha önce oluşturulmuş index'i, chunk metadata'sını ve pasaj -> chunk
    eşlemesini diskten yükler. Eşleme dosyası yoksa (eski index) her vektör
    bir chunk kabul edilir.
    """
    if not index_path.exists() or not metadata_path.exists():
        raise FileNotFoundError(
            "Index veya metadata dosyası bulunamadı. Önce `python vector_storage.py` çalıştırın."
        )
    index = faiss.read_index(str(index_path))
    with open(metadata_path, "r", encoding="utf-8") as f:
        metadata = json.load(f)
    if passages_path.exists():
        with open(passages_path, "r", encoding="utf-8") as f:
            owners = json.load(f)
    else:
        owners = list(range(index.ntotal))
    if len(owners) != index.ntotal:
        raise ValueError("Index ile pasaj eşlemesi uyuşmuyor. `python vector_storage.py` ile yeniden oluşturun.")
    return index, metadata, owners


# ------------------------------------------------------------------------
# Ana Çalıştırma Bloğu
# ------------------------------------------------------------------------

def main() -> None:
    chunks = load_chunks()
    print(f"📄 {len(chunks)} adet chunk yüklendi.")

    texts, owners = build_passages(chunks)
    print(f"✂️  {len(chunks)} madde parçası -> {len(texts)} pasaj")

    model = load_embedding_model()

    print("🔄 Pasajlar vektörleştiriliyor...")
    embeddings = encode_passages(model, texts)
    print(f"✅ Embedding boyutu: {embeddings.shape}")

    index = build_faiss_index(embeddings)
    print(f"✅ FAISS index oluşturuldu. Toplam vektör sayısı: {index.ntotal}")

    save_index(index)
    save_metadata(chunks)
    with open(PASSAGES_PATH, "w", encoding="utf-8") as f:
        json.dump(owners, f)
    print(f"✅ Pasaj eşlemesi kaydedildi -> {PASSAGES_PATH}")

    print("\n🎉 Vektör veritabanı hazır! Artık `streamlit run app.py` çalıştırabilirsiniz.")


if __name__ == "__main__":
    main()
