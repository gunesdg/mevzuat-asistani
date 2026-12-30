"""
Veri işleme ve anahtar kelime mantığı için hızlı testler.
Model ya da FAISS gerektirmez:  python -m unittest discover tests
"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import data_processor as dp  # noqa: E402
import retrieval  # noqa: E402

SAMPLE = """\ufeff10 Haziran 2018 PAZAR Resmî Gazete Sayı : 30447
YÖNETMELİK
İstanbul Gedik Üniversitesinden:
İSTANBUL GEDİK ÜNİVERSİTESİ ÖRNEK STAJ YÖNERGESİ
BİRİNCİ BÖLÜM
Amaç, Kapsam, Dayanak ve Tanımlar
Amaç
MADDE 1 – (1) Bu Yönergenin amacı, öğrencilerin staj esaslarını düzenlemektir.
Staj Süresi
Madde 2- (1) Staj süresi yirmi iş gününden az olamaz.
(2) Madde 5'te belirtilen haller saklıdır.
14.10.2025 19:33 kms.kaysis.gov.tr/Home/Goster/42048
İKİNCİ BÖLÜM
Son Hükümler
Yürürlük
Madde 3. Bu Yönerge Senatoda kabul edildiği tarihte yürürlüğe girer.
"""


class ProcessingTests(unittest.TestCase):
    def setUp(self):
        self.text = dp.clean_text(SAMPLE)
        self.title = dp.guess_document_title(self.text)
        self.chunks = dp.split_by_madde(self.text, "ornek.txt", self.title)

    def test_title_skips_gazette_header(self):
        self.assertEqual(self.title, "İSTANBUL GEDİK ÜNİVERSİTESİ ÖRNEK STAJ YÖNERGESİ")

    def test_madde_formats_and_inline_reference(self):
        # "MADDE 1 –", "Madde 2-", "Madde 3." yakalanmalı; "Madde 5'te" yakalanmamalı
        self.assertEqual([c.madde_no for c in self.chunks], ["MADDE 1", "MADDE 2", "MADDE 3"])

    def test_madde_titles_and_sections(self):
        by_no = {c.madde_no: c for c in self.chunks}
        self.assertEqual(by_no["MADDE 1"].madde_title, "Amaç")
        self.assertEqual(by_no["MADDE 2"].madde_title, "Staj Süresi")
        self.assertEqual(by_no["MADDE 3"].madde_title, "Yürürlük")
        self.assertTrue(by_no["MADDE 2"].section.startswith("BİRİNCİ BÖLÜM"))
        self.assertTrue(by_no["MADDE 3"].section.startswith("İKİNCİ BÖLÜM"))

    def test_next_heading_and_noise_not_in_previous_chunk(self):
        madde2 = next(c for c in self.chunks if c.madde_no == "MADDE 2")
        self.assertNotIn("Yürürlük", madde2.text)
        self.assertNotIn("İKİNCİ BÖLÜM", madde2.text)
        self.assertNotIn("kaysis", madde2.text)

    def test_annex_after_last_madde_is_separate(self):
        form = "EK-1\nSTAJ DEVAM FORMU\n" + ("Tarih ...... İmza ...... Kaşe ......\n" * 15)
        text = dp.clean_text(SAMPLE + "Ekler\nMadde 4- Yönergenin ekleri şunlardır:\nEK-1: Staj Devam Formu\n" + form)
        chunks = dp.split_by_madde(text, "ornek.txt", "X")
        madde4 = next(c for c in chunks if c.madde_no == "MADDE 4")
        self.assertIn("EK-1: Staj Devam Formu", madde4.text)  # listeleme maddede kalır
        self.assertNotIn("Kaşe", madde4.text)                # form şablonu kalmaz
        self.assertTrue(any(c.madde_title == "Ekler" and "Kaşe" in c.text for c in chunks))

    def test_glyph_fix(self):
        self.assertEqual(dp.clean_text("ÇALIġMA ĠĢleyiĢi"), "ÇALIŞMA İşleyişi")

    def test_unreadable_detection(self):
        self.assertFalse(dp.is_readable("MADDE 1 – (1)      i   i  i .   " * 40))
        self.assertTrue(dp.is_readable(SAMPLE))

    def test_long_split_has_no_mid_word_cuts(self):
        text = " ".join(f"kelime{i}" for i in range(800))
        parts = dp.split_long_chunk(text, 500, 50)
        self.assertGreater(len(parts), 1)
        for p in parts:
            self.assertTrue(p.split()[0].startswith("kelime"))
            self.assertLessEqual(len(p), 500)


class NumberedAndAnnexTests(unittest.TestCase):
    DOC = (
        "İSTANBUL GEDİK ÜNİVERSİTESİ\nMÜHENDİSLİK FAKÜLTESİ STAJ YÖNERGESİ\n"
        "1. Genel Kurallar\n1.1. Yönergenin amacı stajın esaslarını düzenlemektir.\n"
        "1.2. Staj, öğrencilere verilen teorik bilgileri pekiştirir.\n"
        "2. Staj Süresi\n2.1. Öğrenciler en az 40 iş günü staj yapar.\n"
        "2.3. Staj çalışmaları, güz ve bahar yarıyılları ile sınav dönemleri dışında\n"
        "kalan zamanlarda yapılır.\n\nEK.1\n\nİSTANBUL GEDİK ÜNİVERSİTESİ\nYAZILIM MÜHENDİSLİĞİ BÖLÜMÜ\n"
        "STAJ UYGULAMA ESASLARI\n1. TANIM, KONU ve SÜRESİ\n"
        "1.1. " + "Stajlar uygulama çalışmalarıdır ve iş yerinde yapılır. " * 8 + "\n"
        "1.2. Yazılım stajı toplamı 20 işgününden az olamaz.\n"
    )

    def setUp(self):
        text = dp.clean_text(self.DOC)
        self.chunks = dp.split_document(text, "muh.txt", dp.guess_document_title(text))

    def test_numbered_items_become_maddes_with_section_titles(self):
        main = {c.madde_no: c for c in self.chunks if c.part is None}
        self.assertEqual(sorted(main), ["Madde 1.1", "Madde 1.2", "Madde 2.1", "Madde 2.3"])
        self.assertEqual(main["Madde 2.3"].madde_title, "Staj Süresi")
        self.assertIn("kalan zamanlarda yapılır", main["Madde 2.3"].text)
        self.assertNotIn("EK.1", main["Madde 2.3"].text)

    def test_annex_is_separate_part_with_readable_label(self):
        annex = [c for c in self.chunks if c.part]
        self.assertTrue(annex)
        self.assertEqual(annex[0].part, "Ek 1: Yazılım Mühendisliği Bölümü Staj Uygulama Esasları")
        self.assertEqual(sorted(c.madde_no for c in annex), ["Madde 1.1", "Madde 1.2"])
        self.assertEqual(len({c.id for c in self.chunks}), len(self.chunks))  # kimlikler tekil

    def test_tr_title(self):
        self.assertEqual(dp.tr_title("İÇ MİMARLIK VE ÇEVRE TASARIMI I-II"), "İç Mimarlık ve Çevre Tasarımı I-II")


class KeywordTests(unittest.TestCase):
    def test_suffix_insensitive_match(self):
        kws = retrieval.extract_keywords("Stajın süresi kaç gün?")
        cand = {"document_title": "STAJ YÖNERGESİ", "madde_title": "Staj Süresi", "text": "Staj süresi yirmi iş günüdür."}
        self.assertGreater(retrieval.keyword_boost_score(kws, cand), 0.8)

    def test_title_match_beats_body_only(self):
        kws = retrieval.extract_keywords("mühendislik fakültesi staj")
        eng = {"document_title": "MÜHENDİSLİK FAKÜLTESİ STAJ YÖNERGESİ", "text": "staj"}
        arch = {"document_title": "MİMARLIK BÖLÜMÜ STAJ YÖNERGESİ", "text": "staj fakültesi"}
        self.assertGreater(retrieval.keyword_boost_score(kws, eng), retrieval.keyword_boost_score(kws, arch))

    def test_sentence_split_removes_madde_header(self):
        sents = retrieval.split_sentences("MADDE 6- (1) Staj süresi yirmi iş gününden az olamaz. (2) Stajlar yaz aylarında yapılır ve uzatılabilir.")
        self.assertTrue(sents[0].startswith("(1) Staj süresi"))
        self.assertEqual(len(sents), 2)


class PassageAndBm25Tests(unittest.TestCase):
    CHUNKS = [
        {"document_title": "İSTANBUL GEDİK ÜNİVERSİTESİ PSİKOLOJİ BÖLÜMÜ STAJ YÖNERGESİ", "madde_title": "Stajın Zamanı",
         "text": "MADDE 8 – (1) Stajın süresi toplam 20 iş günüdür. " + "Öğrenci staj dosyasını teslim eder. " * 20},
        {"document_title": "İSTANBUL GEDİK ÜNİVERSİTESİ MİMARLIK BÖLÜMÜ STAJ YÖNERGESİ", "madde_title": "Staj Süresi",
         "text": "Madde 4- Staj süresi 40 iş günüdür."},
        {"document_title": "İSTANBUL GEDİK ÜNİVERSİTESİ KÜTÜPHANE YÖNERGESİ", "madde_title": "Ödünç Verme",
         "text": "Madde 11- Üniversite mensupları kitap ödünç alabilir."},
    ]

    def test_passages_are_short_and_prefixed(self):
        texts, owners = retrieval.build_passages(self.CHUNKS)
        self.assertGreater(owners.count(0), 1)  # uzun madde birden çok pasaja bölünür
        self.assertEqual(sorted(set(owners)), [0, 1, 2])
        for t in texts:
            self.assertLessEqual(len(t), retrieval.PASSAGE_CHARS + 120)
        self.assertTrue(texts[0].startswith("psikoloji bölümü staj yönergesi. Stajın Zamanı:"))

    def test_bm25_prefers_rare_unit_word(self):
        lex = retrieval.LexicalIndex(self.CHUNKS)
        scores = lex.scores(retrieval.extract_keywords("psikoloji stajı kaç gün"))
        self.assertEqual(int(scores.argmax()), 0)
        self.assertGreater(lex.idf[retrieval.stem("psikoloji")], lex.idf[retrieval.stem("staj")])

    def test_unknown_word_lowers_coverage(self):
        lex = retrieval.LexicalIndex(self.CHUNKS)
        in_scope = lex.coverage(retrieval.extract_keywords("kütüphaneden kitap ödünç"), 2)
        out_scope = lex.coverage(retrieval.extract_keywords("kütüphanede yemekhane menüsü"), 2)
        self.assertEqual(in_scope, 1.0)
        self.assertLess(out_scope, 0.5)


class OnlyFromRegulationsTests(unittest.TestCase):
    def _res(self, sem, cov, keywords=(["staj"],)):
        top = {"semantic_score": sem, "coverage": cov, "text": "x", "source_file": "a.txt", "hybrid_score": sem}
        return retrieval.SearchResult(query="q", keywords=list(keywords), results=[top])

    def test_out_of_scope_rules(self):
        self.assertFalse(retrieval.is_in_scope(self._res(0.30, 0.0)))   # ne anlam ne kelime
        self.assertTrue(retrieval.is_in_scope(self._res(0.40, 0.8)))    # kelimeler maddede geçiyor
        self.assertFalse(retrieval.is_in_scope(self._res(0.20, 0.8)))   # kelime geçiyor ama anlam çok uzak
        self.assertTrue(retrieval.is_in_scope(self._res(0.75, 0.0)))    # anlamca çok yakın
        self.assertFalse(retrieval.is_in_scope(retrieval.SearchResult("q", [], [])))

    def test_not_found_gives_no_quote(self):
        res = self._res(0.2, 0.0)
        res.not_found = True
        out = retrieval.extractive_answer(res, model=None)
        self.assertEqual(out.answer, retrieval.NOT_FOUND_MESSAGE)
        self.assertEqual(out.evidence, [])

    def test_llm_answer_without_citation_is_rejected(self):
        res = self._res(0.7, 0.9)
        res.results[0].update(document_title="D", madde_no="MADDE 1")
        original = retrieval.urllib.request.urlopen

        class Fake:
            def __init__(self, body): self.body = body
            def __enter__(self): return self
            def __exit__(self, *a): return False
            def read(self): return self.body

        try:
            retrieval.urllib.request.urlopen = lambda *a, **k: Fake(b'{"response": "Staj 20 gundur."}')
            with self.assertRaises(ValueError):
                retrieval.llm_answer(res)
            retrieval.urllib.request.urlopen = lambda *a, **k: Fake(b'{"response": "Staj 20 gundur [1]."}')
            out = retrieval.llm_answer(res)
            self.assertEqual(out.answer, "Staj 20 gundur.")      # atıf işaretleri metinden çıkar
            self.assertEqual(out.evidence, [res.results[0]])     # ve kaynak olarak döner
            retrieval.urllib.request.urlopen = lambda *a, **k: Fake(b'{"response": "Staj 20 gundur [3]."}')
            with self.assertRaises(ValueError):                  # olmayan kaynağa atıf
                retrieval.llm_answer(res)
            refusal = ('{"response": "%s"}' % retrieval.LLM_REFUSAL).encode()
            retrieval.urllib.request.urlopen = lambda *a, **k: Fake(refusal)
            self.assertTrue(retrieval.llm_answer(res).not_found)
        finally:
            retrieval.urllib.request.urlopen = original

    def test_strip_citations(self):
        self.assertEqual(retrieval.strip_citations("Yazın yapılır [1]. İki dönemdir [1, 2]."),
                         "Yazın yapılır. İki dönemdir.")

    def test_part_focus_picks_named_department(self):
        chunks = [
            {"id": "a", "source_file": "s.txt", "document_title": "STAJ YÖNERGESİ", "part": None, "text": "Staj yaz tatilinde yapılır."},
            {"id": "b", "source_file": "s.txt", "document_title": "STAJ YÖNERGESİ", "part": "Ek 1: Bilgisayar Mühendisliği Bölümü", "text": "Yazılım stajı 20 gün."},
            {"id": "c", "source_file": "s.txt", "document_title": "STAJ YÖNERGESİ", "part": "Ek 8: Yazılım Mühendisliği Bölümü", "text": "İki dönem staj."},
        ]
        lex = retrieval.LexicalIndex(chunks)
        kw = retrieval.extract_keywords("yazılım mühendisliği öğrencisi ne zaman staj yapar")
        self.assertEqual(lex.part_focus(kw, "s.txt"), "Ek 8: Yazılım Mühendisliği Bölümü")
        self.assertIsNone(lex.part_focus(retrieval.extract_keywords("mühendislik stajı kaç gün"), "s.txt"))

    def test_intent_hits_matches_suffixed_forms(self):
        stems = {retrieval.stem(t) for t in retrieval.tokenize("Bir Dönemde yapılacak yaz stajı")}
        self.assertEqual(retrieval.intent_hits([retrieval.stem("dönem")], stems), 1)


if __name__ == "__main__":
    unittest.main()
