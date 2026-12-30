"""
ask.py
======
Arayüz açmadan, komut satırından soru sormak ve sonuçları denetlemek için.

Kullanım:
    python ask.py "Meslek yüksekokulunda staj süresi kaç iş günü?"
    python ask.py --llm "Bütünleme sınavına kimler girebilir?"   # Ollama çalışıyorsa
    python ask.py --eval                                         # örnek soru setini çalıştırır
    python ask.py --sweep                                        # farklı hibrit ağırlıklarını karşılaştırır
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from sentence_transformers import SentenceTransformer

import retrieval
from vector_storage import EMBEDDING_MODEL_NAME, load_index_and_metadata

EVAL_FILE = Path(__file__).resolve().parent / "tests" / "eval_questions.json"


def print_result(res: retrieval.SearchResult) -> None:
    print(f"\n❓ {res.query}\n")
    print(res.answer)
    if res.evidence:
        print(f"\n📌 {retrieval.source_label(res.evidence[0])}")
    if res.results:
        title = "En yakın maddeler (soruyu karşılamıyor olabilir):" if res.not_found else "Diğer ilgili maddeler:"
        print(f"\n{title}")
        for c in res.results[(0 if res.not_found else 1):]:
            print(f"  · {retrieval.source_label(c)}")


def _fmt(c) -> str:
    part = f" [{c['part'].split(':')[0]}]" if c.get("part") else ""
    return (f"{c['source_file']}{part} {c.get('madde_no') or '-'}  hibrit={c['hybrid_score']:.2f} "
            f"sem={c['semantic_score']:.2f} bm25={c.get('bm25_score', 0):.2f} "
            f"baslik={c.get('title_score', 0):.2f} tur={c.get('intent_score', 0):.2f} kapsama={c.get('coverage', 0):.2f}")


def run_eval(model, index, metadata, owners, verbose: bool = True) -> dict:
    """
    Kapsam içi sorular: yanıtın kaynağı beklenen madde mi, beklenen madde ilk 3'te mi,
    soru yanlışlıkla "bulunamadı" diye reddedildi mi?
    Kapsam dışı sorular: asistan "mevzuatta bulamadım" dedi mi?
    """
    cases = json.loads(EVAL_FILE.read_text(encoding="utf-8"))
    st = {"top1": 0, "top3": 0, "n_in": 0, "false_refusal": 0, "refused_oos": 0, "n_oos": 0}
    for case in cases:
        res = retrieval.answer(case["question"], model, index, metadata, owners)
        if case.get("out_of_scope"):
            st["n_oos"] += 1
            st["refused_oos"] += res.not_found
            if verbose:
                print(f"{'✅' if res.not_found else '❌'} [kapsam dışı] {case['question']}  ->  "
                      f"{'reddedildi' if res.not_found else 'YANIT VERDİ'}")
                if res.results:
                    print(f"    en yakın: {_fmt(res.results[0])}")
            continue
        st["n_in"] += 1
        expected = [tuple(e) for e in case["expected"]]

        def matches(c) -> bool:
            # beklenen: [dosya, madde] ya da [dosya, madde, ek] (ek null = ana metin)
            return any(c["source_file"] == e[0] and c.get("madde_no") == e[1]
                       and (len(e) < 3 or (c.get("part") or None) == e[2]) for e in expected)

        # Yanıt kaynağı: yanıtın dayandığı ilk madde (alıntıda birden çok madde olabilir)
        answer_src = res.evidence[0] if res.evidence else (res.results[0] if res.results else None)
        hit1 = answer_src is not None and matches(answer_src) and not res.not_found
        hit3 = any(matches(c) for c in res.results[:3])
        st["top1"] += hit1
        st["top3"] += hit3
        st["false_refusal"] += res.not_found
        if verbose:
            mark = "✅" if hit1 else ("🟡" if hit3 else "❌")
            flag = "  ⚠️ yanlışlıkla reddedildi" if res.not_found else ""
            print(f"{mark} {case['question']}{flag}\n    beklenen: {expected}")
            for i, c in enumerate(res.results[:3], start=1):
                print(f"    {i}. {_fmt(c)}")
    if verbose:
        print(f"\nKapsam içi ({st['n_in']} soru): yanıt kaynağı doğru {st['top1']}/{st['n_in']} · "
              f"ilk 3 içinde {st['top3']}/{st['n_in']} · yanlışlıkla reddedilen {st['false_refusal']}")
        print(f"Kapsam dışı ({st['n_oos']} soru): doğru reddedilen {st['refused_oos']}/{st['n_oos']}")
        print(f"Eşikler: MIN_COVERAGE={retrieval.MIN_COVERAGE}  MIN_SEMANTIC={retrieval.MIN_SEMANTIC}  STRONG_SEMANTIC={retrieval.STRONG_SEMANTIC}")
    return st


def run_sweep(model, index, metadata, owners) -> None:
    """Semantik ağırlığı değiştirerek değerlendirmeyi tekrarlar (yalnızca bilgi amaçlı)."""
    original = retrieval.SEMANTIC_WEIGHT
    print("semantik  anahtar  yanıt_doğru  ilk_3  yanlış_ret  kapsam_dışı_ret")
    for w in (0.4, 0.5, 0.6, 0.7, 0.8, 1.0):
        retrieval.SEMANTIC_WEIGHT, retrieval.KEYWORD_WEIGHT = w, round(1 - w, 2)
        st = run_eval(model, index, metadata, owners, verbose=False)
        print(f"  {w:.1f}      {1 - w:.1f}       {st['top1']}/{st['n_in']}        {st['top3']}/{st['n_in']}"
              f"     {st['false_refusal']}          {st['refused_oos']}/{st['n_oos']}")
    retrieval.SEMANTIC_WEIGHT, retrieval.KEYWORD_WEIGHT = original, round(1 - original, 2)


def main() -> int:
    parser = argparse.ArgumentParser(description="Mevzuat Asistanı - komut satırı")
    parser.add_argument("question", nargs="?", help="Sorulacak soru")
    parser.add_argument("--llm", action="store_true", help="Ollama ile yanıt üret (çalışıyorsa)")
    parser.add_argument("--eval", action="store_true", help="tests/eval_questions.json setini çalıştır")
    parser.add_argument("--sweep", action="store_true", help="değerlendirmeyi farklı semantik/anahtar kelime ağırlıklarıyla tekrarla")
    args = parser.parse_args()

    model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    index, metadata, owners = load_index_and_metadata()

    if args.sweep:
        run_sweep(model, index, metadata, owners)
        return 0
    if args.eval:
        st = run_eval(model, index, metadata, owners)
        return 0 if st["top3"] == st["n_in"] and st["refused_oos"] == st["n_oos"] else 1
    if not args.question:
        parser.error("bir soru yazın ya da --eval kullanın")
    use_llm = args.llm and retrieval.ollama_available()
    if args.llm and not use_llm:
        print("⚠️  Ollama bulunamadı, alıntı modunda yanıtlanıyor.")
    print_result(retrieval.answer(args.question, model, index, metadata, owners, use_llm=use_llm))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
