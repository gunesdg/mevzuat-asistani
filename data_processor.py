"""
data_processor.py
==================
`data/mevzuat_dosyalari/` klasöründeki mevzuat dökümanlarını (.txt ve .pdf)
okur, temizler ve rastgele karakter sınırı yerine dökümanların KENDİ
hiyerarşisine (BÖLÜM > MADDE) göre anlamsal parçalara (chunk) böler.

Desteklenen girdiler:
    * .txt  -> PDF'lerden önceden çıkarılmış düz metin (UTF-8, BOM'lu olabilir)
    * .pdf  -> pdfplumber ile metni çıkarılır (pdfplumber kurulu olmalı)

Çıktı: output/mevzuat_chunks.json, output/isleme_raporu.json

Kullanım:
    python data_processor.py
"""

from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, List, Optional, Tuple

try:  # tqdm yalnızca ilerleme çubuğu için; yoksa sessizce devam et
    from tqdm import tqdm
except ImportError:  # pragma: no cover
    def tqdm(iterable: Iterable, **_: object) -> Iterable:  # type: ignore[no-redef]
        return iterable

# ------------------------------------------------------------------------
# Sabitler / Konfigürasyon
# ------------------------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
INPUT_DIR = BASE_DIR / "data" / "mevzuat_dosyalari"
OUTPUT_DIR = BASE_DIR / "output"
OUTPUT_JSON = OUTPUT_DIR / "mevzuat_chunks.json"
REPORT_JSON = OUTPUT_DIR / "isleme_raporu.json"

SUPPORTED_SUFFIXES = (".txt", ".pdf")

# Satır başındaki "MADDE X" başlıklarını yakalar. Metinlerde görülen biçimler:
#   "MADDE 1 –", "MADDE 12-", "Madde 5.", "Madde 3:", "MADDE-4", "MADDE 7",
#   "GEÇİCİ MADDE 1 –", "EK MADDE 2-"
# Satır başı şartı (^), metin içindeki "... 5 inci madde ..." gibi atıfların
# yanlışlıkla başlık sanılmasını engeller. Rakamdan sonra gelen kesme işareti
# ("Madde 5'te") veya harf, başlık olmadığını gösterir.
MADDE_PATTERN = re.compile(
    r"^[ \t]*(?P<baslik>(?P<tur>GEÇİCİ|Geçici|EK|Ek)?[ \t]*(?:MADDE|Madde)[ \t]*-?[ \t]*(?P<no>\d+)"
    r"(?![\d'’a-zA-ZçğıöşüÇĞİÖŞÜ]))",
    re.MULTILINE,
)

# Bölüm başlıkları: "BİRİNCİ BÖLÜM", "İkinci Bölüm", "1.BÖLÜM", "3. BÖLÜM"
_SIRA = (
    "BİRİNCİ|İKİNCİ|ÜÇÜNCÜ|DÖRDÜNCÜ|BEŞİNCİ|ALTINCI|YEDİNCİ|SEKİZİNCİ|DOKUZUNCU|ONUNCU|"
    "Birinci|İkinci|Üçüncü|Dördüncü|Beşinci|Altıncı|Yedinci|Sekizinci|Dokuzuncu|Onuncu"
)
BOLUM_PATTERN = re.compile(
    rf"^[ \t]*(?:(?:{_SIRA})[ \t]+(?:BÖLÜM|Bölüm)|\d+[ \t]*\.[ \t]*(?:BÖLÜM|Bölüm))(?![a-zA-ZçğıöşüÇĞİÖŞÜ]).*$",
    re.MULTILINE,
)

# Sayfa üst/alt bilgisi gibi tekrar eden gürültü satırları
NOISE_LINE_PATTERNS = [
    re.compile(r"^\s*\d{1,2}\.\d{1,2}\.\d{4}\s+\d{1,2}:\d{2}\s+\S*kaysis\S*\s*$", re.IGNORECASE),
    re.compile(r"^\s*https?://\S+\s+\d+/\d+\s*$"),
    re.compile(r"^\s*(?:Sayfa\s*)?\d+\s*/\s*\d+\s*$", re.IGNORECASE),
    re.compile(r"^\s*-?\s*\d{1,3}\s*-?\s*$"),  # tek başına sayfa numarası
]

# Bazı eski PDF'lerde Türkçe harfler yanlış glifle çıkıyor
# ("ÇALIġMA", "ĠĢleyiĢi"). Bu tablo onları düzeltir.
GLYPH_FIXES = str.maketrans({"Ġ": "İ", "ġ": "Ş", "Ģ": "ş"})

# Dökümanın sonuna eklenmiş form/ek başlıkları ("EK-1", "Ek 2:", "EKLER")
EK_PATTERN = re.compile(r"^[ \t]*(?:EK|Ek)[ \t]*-?[ \t]*(?:\d+|[IVX]+)\b.*$|^[ \t]*EKLER[ \t]*$", re.MULTILINE)
MIN_ANNEX_BODY = 300

MIN_CHUNK_CHARS = 40
MAX_CHUNK_CHARS = 1800
CHUNK_OVERLAP = 150
FALLBACK_CHUNK_CHARS = 1200   # MADDE'siz dökümanlarda paragraf grubu boyutu
MIN_MEANINGFUL_WORDS = 15     # bundan az anlamlı kelime varsa döküman boş sayılır


# ------------------------------------------------------------------------
# Veri Modeli
# ------------------------------------------------------------------------

@dataclass
class Chunk:
    """Tek bir anlamsal metin parçasını temsil eder."""
    id: str
    source_file: str            # Kaynak dosya adı (örn: 58336.txt)
    document_title: str         # Dökümanın başlığı
    section: Optional[str]      # Bulunduğu BÖLÜM (varsa)
    madde_no: Optional[str]     # "MADDE 5" / "GEÇİCİ MADDE 1" gibi kısa referans
    madde_title: Optional[str]  # Maddenin başlığı (örn. "Staj süresi")
    text: str                   # Chunk'ın asıl metni
    char_count: int


# ------------------------------------------------------------------------
# Metin okuma ve temizleme
# ------------------------------------------------------------------------

def read_text_file(path: Path) -> str:
    """UTF-8 (BOM'lu/BOM'suz) metni okur, olmazsa Windows-1254 dener."""
    raw = path.read_bytes()
    for enc in ("utf-8-sig", "cp1254"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="ignore")


def extract_pdf_text(pdf_path: Path) -> str:
    """pdfplumber ile PDF'in tüm sayfalarındaki metni sırasıyla çıkarır."""
    import pdfplumber  # yalnızca PDF işlenirken gerekli

    with pdfplumber.open(pdf_path) as pdf:
        return "\n".join((page.extract_text() or "") for page in pdf.pages)


def load_document_text(path: Path) -> str:
    if path.suffix.lower() == ".pdf":
        return extract_pdf_text(path)
    return read_text_file(path)


def clean_text(text: str) -> str:
    """Glif hatalarını düzeltir, gürültü satırlarını atar, boşlukları sadeleştirir."""
    text = unicodedata.normalize("NFC", text)
    text = text.replace("\ufeff", "").replace("\xa0", " ").replace("\u200b", "")
    text = text.translate(GLYPH_FIXES)
    # Bazı PDF'lerde büyük harfli başlıklarda "İ" harfinden önce boşluk
    # oluşuyor ("GED İK ÜN İVERS İTES İ"). Bu imza görülürse düzelt.
    if re.search(r"ÜN İVERS|GED İK", text):
        text = re.sub(r"(?<=[A-ZÇĞÖŞÜ]) İ(?=[A-ZÇĞÖŞÜ]|[ \t]*$|[ \t]+[A-ZÇĞÖŞÜ]{2})", "İ", text, flags=re.MULTILINE)
    lines = []
    for line in text.splitlines():
        if any(p.match(line) for p in NOISE_LINE_PATTERNS):
            continue
        lines.append(re.sub(r"[ \t]+", " ", line).rstrip())
    text = "\n".join(lines)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def flatten(text: str) -> str:
    """Chunk metni için: satır sonlarını tek boşluğa indirir, paragrafları korur."""
    paragraphs = [re.sub(r"\s*\n\s*", " ", p).strip() for p in re.split(r"\n\s*\n", text)]
    return "\n".join(p for p in paragraphs if p)


def is_readable(text: str) -> bool:
    """
    Boş veya bozuk kodlamalı (harflerin çoğu kaybolmuş) metinleri ayıklar.
    Ölçüt: 3+ harfli kelimelerin, boşluksuz metnin en az %60'ını oluşturması.
    Kısa ama sağlam metinler (örn. 3 maddelik yürürlükten kaldırma
    yönetmelikleri) bu sayede korunur.
    """
    words = re.findall(r"[a-zA-ZçğıöşüÇĞİÖŞÜâîûÂÎÛ]{3,}", text)
    compact = re.sub(r"\s", "", text)
    if len(words) < MIN_MEANINGFUL_WORDS or not compact:
        return False
    return sum(map(len, words)) / len(compact) >= 0.6


# ------------------------------------------------------------------------
# Başlık ve yapı çıkarımı
# ------------------------------------------------------------------------

_TITLE_STOP = re.compile(
    r"^(?:BİRİNCİ|Birinci|1\s*\.)\s*(?:BÖLÜM|Bölüm)|^(?:AMAÇ|Amaç)\b|^(?:MADDE|Madde)\s*-?\s*\d|^İÇİNDEKİLER"
)
_RG_HEADER = re.compile(
    r"Resmî Gazete|Resmi Gazete|^Sayı\s*:|^YÖNETMELİK$|Üniversitesinden:$|^\d{1,2}\s+\w+\s+\d{4}\s+\w+$"
)


def guess_document_title(text: str) -> str:
    """
    Dökümanın en üstündeki büyük harfli başlık satırlarını birleştirir.
    Resmî Gazete künyesi, tarih, "T.C." gibi satırlar atlanır.
    """
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    title_lines: List[str] = []
    for line in lines[:25]:
        if _TITLE_STOP.search(line):
            break
        if _RG_HEADER.search(line) or re.fullmatch(r"T\.?\s?C\.?", line):
            continue
        if re.search(r"\d{2}[./]\d{2}[./]\d{4}", line) and len(line) < 40:
            continue
        letters = [c for c in line if c.isalpha()]
        upper_ratio = sum(c.isupper() for c in letters) / max(len(letters), 1)
        only_university = bool(title_lines) and title_lines[-1].upper().endswith("ÜNİVERSİTESİ")
        if upper_ratio < 0.6 and title_lines and not only_university:
            break
        title_lines.append(line)
        if len(title_lines) >= 6:
            break
    title = re.sub(r"\s+", " ", " ".join(title_lines)).strip()
    title = re.sub(r"\s*\(\d\)|(?<=[A-ZİĞÜŞÖÇ])\d+$", "", title).strip()  # dipnot işaretleri
    return title[:200] if title else "Bilinmeyen Döküman"


def _looks_like_heading(line: str) -> bool:
    """MADDE'den hemen önceki kısa satır, o maddenin başlığı mı?"""
    line = line.strip()
    if not line or len(line) > 90:
        return False
    if line.endswith((".", ";", ",", ":")):
        return False
    if BOLUM_PATTERN.match(line) or MADDE_PATTERN.match(line):
        return False
    return bool(re.match(r"^[A-ZÇĞİÖŞÜ]", line))


def split_long_chunk(text: str, max_chars: int, overlap: int) -> List[str]:
    """Çok uzun bir metni, kelime sınırlarını bozmadan örtüşmeli parçalara böler."""
    if len(text) <= max_chars:
        return [text]
    parts = []
    start = 0
    while start < len(text):
        end = min(start + max_chars, len(text))
        if end < len(text):
            last_space = text.rfind(" ", start, end)
            if last_space > start:
                end = last_space
        parts.append(text[start:end].strip())
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
        next_space = text.find(" ", start, end)  # bir sonraki parçayı kelime başından başlat
        if next_space != -1:
            start = next_space + 1
    return [p for p in parts if p]


def group_paragraphs(text: str, target: int) -> List[str]:
    """MADDE yapısı olmayan dökümanlar için paragrafları ~target karakterlik gruplara toplar."""
    paragraphs = [p for p in flatten(text).split("\n") if p.strip()]
    groups: List[str] = []
    current = ""
    for p in paragraphs:
        if current and len(current) + len(p) + 1 > target:
            groups.append(current)
            current = p
        else:
            current = f"{current}\n{p}" if current else p
    if current:
        groups.append(current)
    out: List[str] = []
    for g in groups:
        out.extend(split_long_chunk(g, MAX_CHUNK_CHARS, CHUNK_OVERLAP))
    return out


def find_annex_start(text: str, start: int) -> Optional[int]:
    """
    Son maddeden sonra gelen ekleri (form şablonları vb.) bulur. Madde içinde
    eklerin yalnızca listelendiği kısa satırları atlamak için, ardından en az
    MIN_ANNEX_BODY karakter içerik gelen ilk ek başlığını döndürür.
    """
    matches = list(EK_PATTERN.finditer(text, start))
    for i, m in enumerate(matches):
        nxt = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        if nxt - m.end() >= MIN_ANNEX_BODY:
            return m.start()
    return None


def split_by_madde(text: str, source_file: str, document_title: str) -> List[Chunk]:
    """Metni MADDE başlıklarından böler; her chunk'a BÖLÜM ve madde başlığını ekler."""
    chunks: List[Chunk] = []
    used_ids: dict[str, int] = {}

    def unique_id(base: str) -> str:
        n = used_ids.get(base, 0)
        used_ids[base] = n + 1
        return base if n == 0 else f"{base}#{n + 1}"

    bolum_matches = list(BOLUM_PATTERN.finditer(text))

    def section_at(pos: int) -> Optional[str]:
        current = None
        for m in bolum_matches:
            if m.start() > pos:
                break
            current = m.group(0).strip()
            # "BİRİNCİ BÖLÜM" satırından sonraki satır genelde bölümün adıdır
            only_label = re.fullmatch(r"(?:\S+|\d+\s*\.)\s*(?:BÖLÜM|Bölüm)", current)
            nxt = text[m.end():m.end() + 160].strip().split("\n", 1)[0].strip()
            if only_label and nxt and len(nxt) < 100 and not MADDE_PATTERN.match(nxt):
                current = f"{current} – {nxt}"
        return current

    madde_matches = list(MADDE_PATTERN.finditer(text))

    if len(madde_matches) < 2:
        for idx, piece in enumerate(group_paragraphs(text, FALLBACK_CHUNK_CHARS)):
            if len(piece) < MIN_CHUNK_CHARS:
                continue
            chunks.append(Chunk(
                id=unique_id(f"{source_file}::genel::{idx}"),
                source_file=source_file, document_title=document_title, section=None,
                madde_no=None, madde_title=None, text=piece, char_count=len(piece),
            ))
        return chunks

    # İlk maddeden önceki kısım genelde yalnızca başlıktır; uzunsa onu da al.
    preamble_body = flatten(text[: madde_matches[0].start()])
    if len(preamble_body) > 400:
        for idx, piece in enumerate(split_long_chunk(preamble_body, MAX_CHUNK_CHARS, CHUNK_OVERLAP)):
            chunks.append(Chunk(
                id=unique_id(f"{source_file}::giris::{idx}"),
                source_file=source_file, document_title=document_title, section=None,
                madde_no=None, madde_title="Giriş", text=piece, char_count=len(piece),
            ))

    # Son maddeye yapışan ekler (formlar, tablolar) maddeye dahil edilmez;
    # ayrı "Ekler" parçaları olarak saklanır, böylece yanıt "MADDE 14" diye
    # bir form şablonunu göstermez.
    annex_start = find_annex_start(text, madde_matches[-1].end())
    text_end = annex_start if annex_start is not None else len(text)

    for i, match in enumerate(madde_matches):
        start = match.start()
        end = madde_matches[i + 1].start() if i + 1 < len(madde_matches) else text_end
        segment_lines = text[start:end].rstrip().split("\n")

        # Bir sonraki maddenin başlığı (örn. "Staj süresi") ve bölüm başlıkları
        # bu segmentin sonunda kalır; onları buradan çıkar.
        if i + 1 < len(madde_matches):
            while len(segment_lines) > 1 and (
                not segment_lines[-1].strip()
                or BOLUM_PATTERN.match(segment_lines[-1])
                or _looks_like_heading(segment_lines[-1])
            ):
                segment_lines.pop()
        segment = flatten("\n".join(segment_lines))
        if len(segment) < MIN_CHUNK_CHARS:
            continue

        before = text[:start].rstrip().split("\n")
        madde_title = before[-1].strip() if before and _looks_like_heading(before[-1]) else None

        tur = (match.group("tur") or "").upper()
        madde_no = f"{tur + ' ' if tur else ''}MADDE {match.group('no')}"
        section = section_at(start)

        sub_pieces = split_long_chunk(segment, MAX_CHUNK_CHARS, CHUNK_OVERLAP)
        for j, piece in enumerate(sub_pieces):
            suffix = f"_{j + 1}" if len(sub_pieces) > 1 else ""
            chunks.append(Chunk(
                id=unique_id(f"{source_file}::{madde_no.replace(' ', '_')}{suffix}"),
                source_file=source_file, document_title=document_title, section=section,
                madde_no=madde_no, madde_title=madde_title, text=piece, char_count=len(piece),
            ))

    if annex_start is not None:
        for idx, piece in enumerate(group_paragraphs(text[annex_start:], FALLBACK_CHUNK_CHARS)):
            if len(piece) < MIN_CHUNK_CHARS:
                continue
            chunks.append(Chunk(
                id=unique_id(f"{source_file}::ekler::{idx}"),
                source_file=source_file, document_title=document_title, section=None,
                madde_no=None, madde_title="Ekler", text=piece, char_count=len(piece),
            ))
    return chunks


# ------------------------------------------------------------------------
# Toplu işleme
# ------------------------------------------------------------------------

def process_document(path: Path) -> Tuple[List[Chunk], Optional[str]]:
    """Tek dosyayı işler. (chunk listesi, atlanma nedeni) döner."""
    text = clean_text(load_document_text(path))
    if not text:
        return [], "boş (metin çıkarılamamış, büyük olasılıkla taranmış PDF)"
    if not is_readable(text):
        return [], "okunamıyor (karakter kodlaması bozuk)"
    title = guess_document_title(text)
    return split_by_madde(text, source_file=path.name, document_title=title), None


def process_all(input_dir: Path = INPUT_DIR) -> Tuple[List[Chunk], List[dict]]:
    files = sorted(p for p in input_dir.iterdir() if p.suffix.lower() in SUPPORTED_SUFFIXES)
    if not files:
        raise FileNotFoundError(f"'{input_dir}' klasöründe .txt veya .pdf dosyası bulunamadı.")
    # Aynı dökümanın hem PDF hem TXT hali varsa TXT'yi tercih et
    by_stem: dict[str, Path] = {}
    for p in files:
        if p.stem not in by_stem or p.suffix.lower() == ".txt":
            by_stem[p.stem] = p

    all_chunks: List[Chunk] = []
    report: List[dict] = []
    for path in tqdm(sorted(by_stem.values()), desc="Dökümanlar işleniyor"):
        try:
            chunks, skip_reason = process_document(path)
        except Exception as exc:  # noqa: BLE001 - loglayıp devam et
            chunks, skip_reason = [], f"hata: {exc}"
        all_chunks.extend(chunks)
        report.append({
            "file": path.name,
            "title": chunks[0].document_title if chunks else None,
            "chunks": len(chunks),
            "madde_chunks": sum(1 for c in chunks if c.madde_no),
            "skipped": skip_reason,
        })
    return all_chunks, report


def save_json(data: object, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def main() -> None:
    print(f"📂 Kaynak klasör: {INPUT_DIR}")
    chunks, report = process_all()
    save_json([asdict(c) for c in chunks], OUTPUT_JSON)
    save_json(report, REPORT_JSON)

    processed = [r for r in report if not r["skipped"]]
    skipped = [r for r in report if r["skipped"]]
    print(f"\n📊 İşlenen döküman: {len(processed)} / {len(report)}")
    print(f"📊 Toplam chunk: {len(chunks)} (madde bazlı: {sum(1 for c in chunks if c.madde_no)})")
    print(f"📊 Ortalama chunk/döküman: {len(chunks) / max(len(processed), 1):.1f}")
    if skipped:
        print(f"\n⚠️  {len(skipped)} dosya atlandı:")
        for r in skipped:
            print(f"  - {r['file']}: {r['skipped']}")
    print(f"\n✅ Chunk'lar -> {OUTPUT_JSON}\n✅ Rapor    -> {REPORT_JSON}")


if __name__ == "__main__":
    main()
