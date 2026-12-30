"""
ask.py
======
Arayüz açmadan, komut satırından soru sormak ve sonuçları denetlemek için.

Kullanım:
    python ask.py "Meslek yüksekokulunda staj süresi kaç iş günü?"
    python ask.py --llm "Bütünleme sınavına kimler girebilir?"   # Ollama çalışıyorsa
    python ask.py --eval                                         # örnek soru setini çalıştırır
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


def run_eval(model, index, metadata) -> int:
    """Her soru için beklenen dosya+madde ilk 3 sonuçta mı, yanıtın kaynağı doğru mu?"""
    cases = json.loads(EVAL_FILE.read_text(encoding="utf-8"))
    top1 = top3 = 0
    for case in cases:
        res = retrieval.answer(case["question"], model, index, metadata)
        expected = {tuple(e) for e in case["expected"]}
        got = [(c["source_file"], c.get("madde_no")) for c in res.results]
        hit1 = bool(res.evidence) and (res.evidence[0]["source_file"], res.evidence[0].get("madde_no")) in expected
        hit3 = any(g in expected for g in got[:3])
        top1 += hit1
        top3 += hit3
        mark = "✅" if hit1 else ("🟡" if hit3 else "❌")
        ev = (res.evidence[0]["source_file"], res.evidence[0].get("madde_no")) if res.evidence else None
        print(f"{mark} {case['question']}\n    beklenen: {sorted(expected)}  yanıt kaynağı: {ev}")
    n = len(cases)
    print(f"\nYanıt kaynağı doğru: {top1}/{n}   ·   ilk 3 içinde: {top3}/{n}")
    return 0 if top3 == n else 1


def main() -> int:
    parser = argparse.ArgumentParser(description="Mevzuat Asistanı - komut satırı")
    parser.add_argument("question", nargs="?", help="Sorulacak soru")
    parser.add_argument("--llm", action="store_true", help="Ollama ile yanıt üret (çalışıyorsa)")
    parser.add_argument("--eval", action="store_true", help="tests/eval_questions.json setini çalıştır")
    args = parser.parse_args()

    model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    index, metadata = load_index_and_metadata()

    if args.eval:
        return run_eval(model, index, metadata)
    if not args.question:
        parser.error("bir soru yazın ya da --eval kullanın")
    use_llm = args.llm and retrieval.ollama_available()
    if args.llm and not use_llm:
        print("⚠️  Ollama bulunamadı, alıntı modunda yanıtlanıyor.")
    print_result(retrieval.answer(args.question, model, index, metadata, use_llm=use_llm))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
