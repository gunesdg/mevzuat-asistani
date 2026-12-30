# 📚 Mevzuat Asistanı

İstanbul Gedik Üniversitesi'nin yönetmelik ve yönergeleri üzerinde çalışan, **tamamen yerel ve ücretsiz** bir RAG (Retrieval-Augmented Generation) soru-cevap asistanı. Ücretli bir LLM API'si kullanmaz.

> **🔒 Temel ilke: asistan yalnızca mevzuattan yanıt verir.**
> Her yanıt yüklü yönetmelik ve yönergelerden birindeki bir maddeye dayanır ve o maddeyi (döküman + madde no) kaynak olarak gösterir. Mevzuatta karşılığı olmayan sorulara genel bilgiyle ya da tahminle yanıt vermez; "mevzuatta bulamadım" der.

Bu ilke kodda üç yerde uygulanır:

1. **Alıntı yanıt (dil modeli yoksa):** yanıt, bulunan maddelerin kendi cümlelerinden değiştirilmeden seçilir; model metin üretmez.
2. **Kapsam kontrolü:** en iyi madde sorunun anahtar kelimelerini yeterince içermiyor ve anlamca da yeterince yakın değilse (`retrieval.is_in_scope`), en yakın madde yanıt diye sunulmaz; "bulamadım" mesajı gösterilir ve LLM hiç çağrılmaz.
3. **"Anlatarak" yanıt (yerel dil modeli, Ollama):** modele yalnızca bulunan maddeler verilir, genel bilgi kullanması yasaklanır ve her cümlede `[1]` gibi madde atfı istenir. Geçerli bir atıf içermeyen yanıt reddedilir ve alıntıya dönülür. Atıf işaretleri metinden çıkarılıp cevabın altında madde etiketi olarak gösterilir.

![Mevzuat Asistanı açılış ekranı](docs/ekran/acilis-ekrani.jpg)

![“Yazılım mühendisliği öğrencisi ne zaman staj yapar?” sorusunun cevabı ve dayandığı maddeler](docs/ekran/staj-cevabi.jpg)

```
Soru ─┬─► embedding ──► FAISS (pasajlar) ──┐
      └─► kökler ─────► BM25 ───────────────┴─► hibrit sıralama ──► en iyi maddeler ──► yanıt + kaynak
                                               %70 semantik                          · alıntı (varsayılan)
                                               %30 anahtar kelime                    · yerel LLM (Ollama, isteğe bağlı)
```

## 🧱 Mimari

| Bileşen | Teknoloji |
|---|---|
| Metin çıkarma | Hazır `.txt` metinler veya `pdfplumber` ile PDF |
| Parçalama (chunking) | Satır başı `MADDE` başlıklarına göre; BÖLÜM ve madde başlığı metadata olarak saklanır |
| Embedding | `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (yerel, çok dilli) |
| Vektör veritabanı | `FAISS` `IndexFlatIP` (kosinüs benzerliği, tam arama), madde başına birden çok pasaj vektörü |
| Anahtar kelime araması | Kök tabanlı `BM25` (saf Python/NumPy) + döküman/madde başlığı eşleşmesi |
| Sıralama | Hibrit: semantik skor %70 + anahtar kelime skoru %30 |
| Yanıt | Alıntı (madde metninden soruya en yakın cümleler) veya Ollama ile yerel LLM |
| Arayüz | React + Tailwind (derlenmiş hâli `web/` içinde) + küçük bir FastAPI sunucusu (`server.py`) |

## 📂 Klasör yapısı

```
mevzuat-asistani/
├── data/mevzuat_dosyalari/   # 96 mevzuat metni (.txt); PDF de konabilir
├── output/                   # otomatik üretilir (chunk JSON, FAISS index, işleme raporu)
├── data_processor.py         # metin -> temizlik -> MADDE bazlı chunk JSON
├── vector_storage.py         # chunk JSON -> embedding -> FAISS index
├── retrieval.py              # arama, hibrit sıralama, yanıt üretimi (arayüzden bağımsız)
├── server.py                 # web arayüzünü ve API'yi sunar: python server.py
├── web/                      # derlenmiş arayüz (hazır gelir, Node.js gerekmez)
├── frontend/                 # arayüzün kaynak kodu (React + Tailwind; yalnızca değiştirmek için)
├── ask.py                    # komut satırından soru sorma ve değerlendirme
├── tests/
│   ├── test_processing.py    # chunking, anahtar kelime ve kapsam testleri (model gerektirmez)
│   └── eval_questions.json   # 16 kapsam içi (beklenen madde ile) + 4 kapsam dışı soru
└── requirements.txt
```

## 🚀 Kurulum ve çalıştırma

```bash
python -m venv venv
source venv/bin/activate            # Windows: venv\Scripts\activate
pip install -r requirements.txt

python data_processor.py            # 1) metinleri MADDE bazlı parçalara böl
python vector_storage.py            # 2) embedding + FAISS index (ilk seferde model ~470 MB iner)
python server.py                    # 3) arayüzü aç: tarayıcıda http://127.0.0.1:8765 açılır
```

Node.js gerekmez: arayüz `web/` klasöründe derlenmiş olarak gelir. Kapatmak için terminalde Ctrl+C. Port doluysa sunucu sıradaki boş portu seçer ve terminale yazar; tarayıcıda o adresi açın. Belirli bir port için `python server.py --port 8080`.

Komut satırından:

```bash
python ask.py "Meslek yüksekokulunda staj süresi en az kaç iş günü?"
python ask.py --eval                # değerlendirme setini çalıştırır
python ask.py --llm "soru"          # yerel dil modeliyle (Ollama) cevap
python -m unittest discover tests   # hızlı birim testleri
```

### "Anlatarak" cevap için: yerel dil modeli (Ollama, ücretsiz)

Dil modeli olmadan da çalışır: cevap, bulunan maddelerin kendi cümlelerinden **alıntıdır**. Soruyu doğrudan, kısa ve samimi bir dille ("sen" diye) cevaplaması için bilgisayarda küçük bir yerel model çalışmalıdır:

1. https://ollama.com/download adresinden Ollama'yı kurun (Windows, macOS, Linux).
2. Modeli indirin (~3,4 GB, bir kez): `ollama pull gemma3:4b`
3. `python server.py`: soru kutusundaki seçici kendiliğinden "Anlatarak" olur.

Gemma 3 4B, Türkçe dahil 140'tan fazla dili destekleyen ve sıradan bir dizüstünde çalışabilen bir model. Başka bir model için `OLLAMA_MODEL` (örn. `qwen2.5:3b`), başka bir adres için `OLLAMA_URL` ortam değişkeni kullanılır. Modele en fazla 5 madde verilir; kaynak numarası içermeyen ya da olmayan bir kaynağa atıf yapan cevap kabul edilmez. Ollama çalışmıyorsa uygulama kendiliğinden alıntıya döner.

## 🖥️ Arayüz

Arayüz React + Tailwind ile yazıldı; `server.py` hem derlenmiş sayfayı hem de arama/cevap API'sini (`/api/sor`, `/api/madde/{id}`, `/api/durum`) aynı adreste sunar.

- **Soru kutusu:** [21st.dev "AI chat input"](https://21st.dev/@jahed/components/ai-chat-input) bileşeninin görünüm ve davranışından React + Tailwind + Motion ile yeniden kuruldu (bileşenin kaynak kodu hesap gerektirdiği için kopyalanmadı; örnek sayfasındaki davranış birebir alındı). Kapalıyken hap biçiminde tek satır ve siyah yuvarlak düğme; tıklanınca yay eğrisiyle büyüyen beyaz kart, altta cevap biçimi seçici (Anlatarak / Alıntı) ve gönder düğmesi. Orijinaldeki model seçicinin yerini cevap biçimi aldı; mikrofon, dosya ekleme ve efor düğmeleri bu uygulamada karşılığı olmadığı için yok.
- **Arka plan:** örnekteki gibi alttan yükselen turuncu, üstte pembe ve gök mavisi bir şafak; sohbet başlayınca turuncu geri çekilir ve cevaplar beyaz kartlarda okunur.
- **Kısa cevap:** soruya doğrudan cevap veren 1-3 cümle, serif yazıyla. Alıntıda en fazla 2 cümle; "ne zaman" sorusunda zaman bildiren, "kaç" sorusunda sayı içeren cümle öne çıkar.
- **Madde etiketi:** cevabın altında `Madde 2.3 · Staj Süresi` gibi etiketler; tıklayınca maddenin tam metni bir pencerede açılır. Altında yönerge adı (ve bölüm eki). "Diğer ilgili maddeler" kapalı gelir.
- **"Bulamadım" durumu:** mevzuatta karşılığı yoksa kısa bir not; en yakın maddeler yalnızca kapalı bir bölümde.
- **Yazı tipleri** (Inter, Source Serif 4) sayfayla birlikte gelir; internet gerekmez.

Arayüzü değiştirmek isterseniz (Node.js 20+ gerekir):

```bash
cd frontend
npm install
npm run dev        # http://localhost:5173 (API için ayrıca: python server.py --no-browser)
npm run build      # sonucu ../web klasörüne yazar; bu klasör depoya eklenir
```

## 🧠 Neden "MADDE" bazlı parçalama?

Mevzuat metni sabit karakter sayısıyla bölündüğünde bir maddenin ortasından kesilir. Burada her parça tek bir maddedir:

- `MADDE 1 –`, `Madde 2-`, `Madde 3.`, `Madde 4:`, `MADDE-5`, `GEÇİCİ MADDE 1` gibi yazımların hepsi tanınır; satır başı şartı sayesinde metin içindeki "Madde 5'te belirtilen" gibi atıflar başlık sanılmaz.
- Maddeden önceki kısa satır (örn. "Staj Süresi ve Dönemleri") maddenin başlığı olarak saklanır ve embedding'e eklenir.
- 1.800 karakteri aşan maddeler, kelime sınırında ve örtüşmeli olarak alt parçalara bölünür.
- `MADDE` kullanmayan, `1. Genel Kurallar / 1.1. … / 2.3. …` biçiminde numaralanmış yönergeler her numaralı bende göre bölünür ve `Madde 2.3` olarak etiketlenir; bulunduğu bölüm başlığı (`Staj Süresi`) madde başlığı olur.
- Bölümlere özel esasları `EK.1`, `EK.2`… diye ekleyen yönergelerde her ek ayrı tutulur ve kaynakta gösterilir. Ana metnin maddeleri, eklerdeki bölüm adlarıyla da eşleşir; çünkü ana yönerge tüm bölümler için geçerlidir.
- Hiçbir yapısı olmayan dökümanlar (politika metinleri) paragraf gruplarına bölünür.

Temizlik adımları: sayfa üst/alt bilgileri (KAYSİS tarih/URL satırları, sayfa numaraları) atılır, Resmî Gazete künyesi başlıktan ayıklanır, bazı eski PDF'lerdeki bozuk Türkçe glifler (`ÇALIġMA` → `ÇALIŞMA`) düzeltilir. Boş veya okunamayan dosyalar atlanır ve `output/isleme_raporu.json` içinde nedeniyle listelenir.

## ✂️ Neden pasaj bazlı embedding?

Kullanılan embedding modeli en fazla **128 token** okur, uzun bir maddenin geri kalanını sessizce keser. Bu yüzden her madde, embedding için ~320 karakterlik pasajlara bölünür; her pasajın başına kısa döküman adı ve madde başlığı eklenir (`psikoloji bölümü staj yönergesi. Stajın Zamanı: ...`). Arama pasajlar üzerinde yapılır, sonuç maddeye geri bağlanır: bir maddenin semantik skoru, en iyi pasajının skorudur. Kullanıcıya her zaman maddenin tamamı gösterilir.

## 🎯 Hibrit sıralama neden gerekli?

Pek çok birimin benzer yönergesi var (ör. Meslek Yüksekokulu, Adalet MYO, Mimarlık, Psikoloji staj yönergeleri). Saf semantik arama "psikoloji stajı" sorusunda başka bölümün staj yönergesini öne çıkarabilir. Bu yüzden:

1. Sorudaki kelimeler basit bir kök bulma ile (`stajın` → `staj`) ve `DOMAIN_SYNONYMS` sözlüğüyle genişletilir.
2. Aday havuzu iki yoldan dolar: FAISS'in en iyi 40 maddesi + BM25'in en iyi 20 maddesi. Böylece embedding'in kaçırdığı ama kelimesi birebir geçen maddeler de değerlendirilir.
3. Anahtar kelime skoru = `0.5 × BM25 (adaylar içinde normalize)` + `0.5 × başlık eşleşmesi`. BM25'in IDF ağırlığı, "staj" gibi her yerde geçen kelimelerden çok "psikoloji" gibi birimi ayıran nadir kelimeleri öne çıkarır.
4. Nihai skor = `0.7 × semantik + 0.3 × anahtar kelime`; aynı maddenin alt parçaları tekrar gösterilmez.
5. Alıntı yanıt her zaman sıralamada **ilk** gelen maddeden seçilir.

Ağırlıkların etkisini görmek için `python ask.py --sweep` değerlendirme setini farklı ağırlıklarla çalıştırır. Set yalnızca 12 sorudan oluştuğu için sonuçlar yön gösterir, ağırlıkları bu sete göre ince ayarlamak aşırı uyum riski taşır.

## 📊 Değerlendirme

`tests/eval_questions.json`, beklenen döküman ve maddesi metinden elle doğrulanmış 16 gerçek soru ile mevzuatta karşılığı olmayan 4 kapsam dışı sorudan (ör. "Türkiye'nin başkenti neresidir?") oluşur. Kapsam dışı sorularda doğru davranış "bulamadım" demektir; `ask.py --eval` ikisini ayrı ayrı raporlar.

Kapsam eşikleri ortam değişkeniyle denenebilir (PowerShell'de `$env:MEVZUAT_MIN_SEMANTIC="0.4"`, bash'te `MEVZUAT_MIN_SEMANTIC=0.4 python ask.py --eval`): `MEVZUAT_MIN_COVERAGE` (varsayılan 0.5), `MEVZUAT_MIN_SEMANTIC` (0.35), `MEVZUAT_STRONG_SEMANTIC` (0.6).

Arama sonuçları (kapsam kontrolü eklenmeden önce ölçüldü): Gerçek embedding modeliyle (`python ask.py --sweep`, 30 Aralık 2026):

| Semantik / anahtar kelime ağırlığı | Yanıt doğru maddeden | Doğru madde ilk 3'te |
|---|---|---|
| 1.0 / 0.0 (yalnızca embedding) | 4/12 | 6/12 |
| 0.5 / 0.5 | 8/12 | 11/12 |
| **0.7 / 0.3 (varsayılan)** | **8/12** | **11/12** |
| 0.8 / 0.2 | 7/12 | 11/12 |

Bu tablo 12 soruluk ilk setle ölçüldü. Set 16 soruya çıktı ve "yanıt kaynağı" artık cevabın dayandığı ilk madde olarak sayılıyor; yeni sonuç için `python ask.py --eval` çalıştırın.

Yalnızca embedding ile arama zayıf kalıyor; BM25 ve başlık eşleşmesi doğru maddeyi ilk 3'e taşıyan asıl katkı. Set küçük olduğu için bu sayılar kesin bir doğruluk oranı değil, değişikliklerin yönünü gösteren bir kontroldür.

Model yüklenirken görülen `UNEXPECTED ... can be ignored` notu `transformers` kütüphanesinin bilgi mesajıdır; sonucu etkilemez.

## 📄 Veri

`data/mevzuat_dosyalari/` içindeki 96 metin, İstanbul Gedik Üniversitesi'nin yayımlanmış yönetmelik ve yönergelerinden PDF'ten çıkarılmış hâlleridir; yönetmeliklerin bir kısmı Resmî Gazete'de ve KAYSİS'te yayımlanmıştır. Dosya adları çoğunlukla KAYSİS belge numarasıdır. Metinler projenin kutudan çıktığı gibi çalışması için depoya eklendi; **güncel ve resmî metin için üniversitenin ve Resmî Gazete'nin kendi yayınları esas alınmalıdır.** Bu asistan hukuki danışmanlık yerine geçmez.

Orijinal 108 dosyadan 12'si eklenmedi: 11'i boş çıktı (büyük olasılıkla taranmış PDF'ler; OCR gerekir), 1'inin karakter kodlaması bozuk. Bunların PDF'leri `data/mevzuat_dosyalari/` klasörüne konursa `data_processor.py` onları da işler (taranmış PDF'ler için önce OCR yapılmalıdır).

## 📝 Notlar ve sınırlar

- Kök bulma basit bir önek yaklaşımıdır; Zemberek gibi bir Türkçe morfoloji kütüphanesi eşleşmeyi iyileştirebilir.
- `DOMAIN_SYNONYMS` (`retrieval.py`) gerçek birim adlarıyla genişletildikçe sıralama kalitesi artar.
- Alıntı, cümleleri değiştirmeden seçer; birden çok maddeyi birleştirip yorumlaması gereken sorularda "Anlatarak" (dil modeli) daha iyi sonuç verir.
- Bölüm ekine odaklanma (`LexicalIndex.part_focus`), soruda bir bölümün adı geçtiğinde o bölümün ekini öne alır, aynı yönergenin diğer bölüm eklerini geriye iter; ana metindeki genel kurallar (ör. stajın ne zaman yapılacağı) aday olarak kalır.
- Resmî metne doğrudan bağlantı yok: dosya adlarını üniversitenin yayımladığı PDF'lerle güvenilir biçimde eşleyen bir liste henüz yok. Madde etiketi tam metni uygulama içinde açar.
