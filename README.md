# 📚 Mevzuat Asistanı

İstanbul Gedik Üniversitesi'nin yönetmelik ve yönergeleri üzerinde çalışan, **tamamen yerel ve ücretsiz** bir RAG (Retrieval-Augmented Generation) soru-cevap asistanı. Ücretli bir LLM API'si kullanmaz.

> **🔒 Temel ilke: asistan yalnızca mevzuattan yanıt verir.**
> Her yanıt yüklü yönetmelik ve yönergelerden birindeki bir maddeye dayanır ve o maddeyi (döküman + madde no) kaynak olarak gösterir. Mevzuatta karşılığı olmayan sorulara genel bilgiyle ya da tahminle yanıt vermez; "mevzuatta bulamadım" der.

Bu ilke kodda üç yerde uygulanır:

1. **Alıntı yanıt (varsayılan):** yanıt, bulunan maddenin kendi cümlelerinden değiştirilmeden seçilir; model metin üretmez.
2. **Kapsam kontrolü:** en iyi madde sorunun anahtar kelimelerini yeterince içermiyor ve anlamca da yeterince yakın değilse (`retrieval.is_in_scope`), en yakın madde yanıt diye sunulmaz; "bulamadım" mesajı gösterilir ve LLM hiç çağrılmaz.
3. **Yerel LLM modu (isteğe bağlı):** LLM'e yalnızca bulunan maddeler verilir, genel bilgi kullanması yasaklanır ve her cümlede `[1]` gibi madde atfı istenir. Geçerli bir atıf içermeyen yanıt reddedilir ve alıntı moduna dönülür.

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
| Arayüz | `Streamlit` (açık/koyu tema, 21st.dev tarzı soru kutusu, örnek sorular) |

## 📂 Klasör yapısı

```
mevzuat-asistani/
├── data/mevzuat_dosyalari/   # 96 mevzuat metni (.txt); PDF de konabilir
├── output/                   # otomatik üretilir (chunk JSON, FAISS index, işleme raporu)
├── data_processor.py         # metin -> temizlik -> MADDE bazlı chunk JSON
├── vector_storage.py         # chunk JSON -> embedding -> FAISS index
├── retrieval.py              # arama, hibrit sıralama, yanıt üretimi (arayüzden bağımsız)
├── app.py                    # Streamlit arayüzü
├── bilesenler/soru_kutusu/   # soru kutusu bileşeni (HTML + CSS + JS, derleme gerektirmez)
├── ask.py                    # komut satırından soru sorma ve değerlendirme
├── tests/
│   ├── test_processing.py    # chunking, anahtar kelime ve kapsam testleri (model gerektirmez)
│   └── eval_questions.json   # 12 kapsam içi (beklenen madde ile) + 4 kapsam dışı soru
└── requirements.txt
```

## 🚀 Kurulum ve çalıştırma

```bash
python -m venv venv
source venv/bin/activate            # Windows: venv\Scripts\activate
pip install -r requirements.txt

python data_processor.py            # 1) metinleri MADDE bazlı parçalara böl
python vector_storage.py            # 2) embedding + FAISS index (ilk seferde model ~470 MB iner)
streamlit run app.py                # 3) arayüzü aç
```

Komut satırından:

```bash
python ask.py "Meslek yüksekokulunda staj süresi en az kaç iş günü?"
python ask.py --eval                # 12 soruluk değerlendirme setini çalıştırır
python -m unittest discover tests   # hızlı birim testleri
```

### İsteğe bağlı: yerel LLM ile yanıt (Ollama)

Varsayılan mod LLM kullanmaz: bulunan maddeden soruya en yakın cümleleri **olduğu gibi** alıntılar, böylece uydurma yanıt riski yoktur. Daha akıcı yanıt isterseniz:

```bash
# https://ollama.com adresinden Ollama'yı kurun, sonra:
ollama pull qwen2.5:3b
streamlit run app.py                # kenar çubuğunda "Yerel LLM" modu açılır
```

Model `OLLAMA_MODEL`, adres `OLLAMA_URL` ortam değişkeniyle değiştirilebilir. LLM'e yalnızca bulunan 4 madde bağlam olarak verilir; kaynak numarası içermeyen ya da olmayan bir kaynağa atıf yapan yanıt kabul edilmez. Ollama çalışmıyorsa uygulama kendiliğinden alıntı moduna döner.

## 🖥️ Arayüz

Yanıt bir bakışta okunacak biçimde tasarlandı:

- **Kısa yanıt:** bulunan maddeden en fazla 2 cümle (~320 karakter), değiştirilmeden.
- **Tek satır kaynak:** madde rozeti (ör. `Madde 2.3 (Staj Süresi)`) ve döküman adı; döküman bir yönergenin ekiyse ek de yazılır (ör. `Mühendislik Fakültesi Staj Yönergesi › Ek 8: Yazılım Mühendisliği Bölümü…`).
- **İsteyene açılan ayrıntı:** "Maddenin tam metni" ve "Diğer ilgili maddeler" kapalı gelir.
- **"Bulamadım" durumu:** mevzuatta karşılığı yoksa net bir bilgi kutusu; en yakın maddeler yalnızca kapalı bir bölümde.
- **Teknik ayrıntılar gizli:** skorlar ve anahtar kelimeler kenar çubuğundaki "Geliştirici ayrıntıları" anahtarıyla açılır.
- **Soru kutusu:** [21st.dev "AI chat input"](https://21st.dev/@jahed/components/ai-chat-input) bileşeninin görünüm ve davranışından uyarlandı. Kapalıyken ekranın altında hap biçiminde tek satır; tıklanınca yumuşak bir geçişle büyüyen kart, altında yanıt biçimi seçici (Maddeden alıntı / Yerel dil modeli) ve yuvarlak gönder düğmesi. Enter gönderir, Shift+Enter yeni satır açar, Esc kapatır; seçici klavyeyle de kullanılır.
  - Orijinal bileşen React + Tailwind ile yazılmış. Projeye Node.js ve derleme adımı eklememek için aynı tasarım `bilesenler/soru_kutusu/` içinde düz HTML, CSS ve JavaScript olarak yeniden kuruldu ve Streamlit'in `st.components.v2` özelliğiyle çalışıyor. Kurulum değişmedi: `pip install -r requirements.txt` yeterli.
  - Orijinaldeki mikrofon, dosya ekleme ve "efor" düğmeleri alınmadı; bu uygulamada karşılıkları yok. Model seçicinin yerini yanıt biçimi seçici aldı.
  - Streamlit'in kendi sohbet kutusuna dönmek için: `MEVZUAT_NATIVE_INPUT=1` (Windows PowerShell: `$env:MEVZUAT_NATIVE_INPUT="1"`). Streamlit 1.51'den eskiyse uygulama buna kendiliğinden döner.
- **Açık / koyu tema:** renkler `.streamlit/config.toml` içinde iki tema için tanımlı (Streamlit menüsü ⋮ › Settings). Madde metinleri okunurluk için serif yazı tipiyle gösterilir; yazı tipleri sistemden gelir, internet bağlantısı gerekmez.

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

`tests/eval_questions.json`, beklenen döküman ve maddesi elle belirlenmiş 12 gerçek soru ile mevzuatta karşılığı olmayan 4 kapsam dışı sorudan (ör. "Türkiye'nin başkenti neresidir?") oluşur. Kapsam dışı sorularda doğru davranış "bulamadım" demektir; `ask.py --eval` ikisini ayrı ayrı raporlar.

Kapsam eşikleri ortam değişkeniyle denenebilir (PowerShell'de `$env:MEVZUAT_MIN_SEMANTIC="0.4"`, bash'te `MEVZUAT_MIN_SEMANTIC=0.4 python ask.py --eval`): `MEVZUAT_MIN_COVERAGE` (varsayılan 0.5), `MEVZUAT_MIN_SEMANTIC` (0.35), `MEVZUAT_STRONG_SEMANTIC` (0.6).

Arama sonuçları (kapsam kontrolü eklenmeden önce ölçüldü): Gerçek embedding modeliyle (`python ask.py --sweep`, 30 Aralık 2026):

| Semantik / anahtar kelime ağırlığı | Yanıt doğru maddeden | Doğru madde ilk 3'te |
|---|---|---|
| 1.0 / 0.0 (yalnızca embedding) | 4/12 | 6/12 |
| 0.5 / 0.5 | 8/12 | 11/12 |
| **0.7 / 0.3 (varsayılan)** | **8/12** | **11/12** |
| 0.8 / 0.2 | 7/12 | 11/12 |

Yalnızca embedding ile arama zayıf kalıyor; BM25 ve başlık eşleşmesi doğru maddeyi ilk 3'e taşıyan asıl katkı. Set küçük olduğu için bu sayılar kesin bir doğruluk oranı değil, değişikliklerin yönünü gösteren bir kontroldür.

Model yüklenirken görülen `UNEXPECTED ... can be ignored` notu `transformers` kütüphanesinin bilgi mesajıdır; sonucu etkilemez.

## 📄 Veri

`data/mevzuat_dosyalari/` içindeki 96 metin, İstanbul Gedik Üniversitesi'nin yayımlanmış yönetmelik ve yönergelerinden PDF'ten çıkarılmış hâlleridir; yönetmeliklerin bir kısmı Resmî Gazete'de ve KAYSİS'te yayımlanmıştır. Dosya adları çoğunlukla KAYSİS belge numarasıdır. Metinler projenin kutudan çıktığı gibi çalışması için depoya eklendi; **güncel ve resmî metin için üniversitenin ve Resmî Gazete'nin kendi yayınları esas alınmalıdır.** Bu asistan hukuki danışmanlık yerine geçmez.

Orijinal 108 dosyadan 12'si eklenmedi: 11'i boş çıktı (büyük olasılıkla taranmış PDF'ler; OCR gerekir), 1'inin karakter kodlaması bozuk. Bunların PDF'leri `data/mevzuat_dosyalari/` klasörüne konursa `data_processor.py` onları da işler (taranmış PDF'ler için önce OCR yapılmalıdır).

## 📝 Notlar ve sınırlar

- Kök bulma basit bir önek yaklaşımıdır; Zemberek gibi bir Türkçe morfoloji kütüphanesi eşleşmeyi iyileştirebilir.
- `DOMAIN_SYNONYMS` (`retrieval.py`) gerçek birim adlarıyla genişletildikçe sıralama kalitesi artar.
- Alıntı modu, yanıtı tek bir maddeden verir; birden çok maddeyi birleştirmesi gereken sorularda kaynak kartlarına bakmak gerekir.
