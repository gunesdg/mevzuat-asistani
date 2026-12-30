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
    print(f"\n❓ {res.query}")
    print(f"🔑 {', '.join(retrieval.keyword_labels(res.keywords))}")
    print(res.answer)
    print("\nKaynaklar:")
    for i, c in enumerate(res.results, start=1):
        print(f"  {i}. [{c['hybrid_score']:.2f}] {retrieval.source_label(c)}  <{c['source_file']}>")


def _fmt(c) -> str:
    return (f"{c['source_file']} {c.get('madde_no') or '-'}  hibrit={c['hybrid_score']:.2f} "
            f"sem={c['semantic_score']:.2f} bm25={c.get('bm25_score', 0):.2f} baslik={c.get('title_score', 0):.2f}")


def run_eval(model, index, metadata, owners, verbose: bool = True) -> tuple[int, int, int]:
    """Her soru için: yanıtın kaynağı beklenen madde mi, beklenen madde ilk 3'te mi?"""
    cases = json.loads(EVAL_FILE.read_text(encoding="utf-8"))
    top1 = top3 = 0
    for case in cases:
        res = retrieval.answer(case["question"], model, index, metadata, owners)
        expected = {tuple(e) for e in case["expected"]}
        got = [(c["source_file"], c.get("madde_no")) for c in res.results]
        hit1 = bool(got) and got[0] in expected
        hit3 = any(g in expected for g in got[:3])
        top1 += hit1
        top3 += hit3
        if verbose:
            mark = "✅" if hit1 else ("🟡" if hit3 else "❌")
            print(f"{mark} {case['question']}\n    beklenen: {sorted(expected)}")
            for i, c in enumerate(res.results[:3], start=1):
                print(f"    {i}. {_fmt(c)}")
    n = len(cases)
    if verbose:
        print(f"\nYanıt kaynağı doğru: {top1}/{n}   ·   ilk 3 içinde: {top3}/{n}")
    return top1, top3, n


def run_sweep(model, index, metadata, owners) -> None:
    """Semantik ağırlığı değiştirerek değerlendirmeyi tekrarlar (yalnızca bilgi amaçlı)."""
    original = retrieval.SEMANTIC_WEIGHT
    print("semantik  anahtar  yanıt_doğru  ilk_3")
    for w in (0.4, 0.5, 0.6, 0.7, 0.8, 1.0):
        retrieval.SEMANTIC_WEIGHT, retrieval.KEYWORD_WEIGHT = w, round(1 - w, 2)
        t1, t3, n = run_eval(model, index, metadata, owners, verbose=False)
        print(f"  {w:.1f}      {1 - w:.1f}       {t1}/{n}        {t3}/{n}")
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
        t1, t3, n = run_eval(model, index, metadata, owners)
        return 0 if t3 == n else 1
    if not args.question:
        parser.error("bir soru yazın ya da --eval kullanın")
    use_llm = args.llm and retrieval.ollama_available()
    if args.llm and not use_llm:
        print("⚠️  Ollama bulunamadı, alıntı modunda yanıtlanıyor.")
    print_result(retrieval.answer(args.question, model, index, metadata, owners, use_llm=use_llm))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
