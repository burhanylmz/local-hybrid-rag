"""
Akademik Doğrulama ve Kıyaslama Motoru (src/evaluate.py)
--------------------------------------------------------
`data/testset.json` içindeki 23 soruluk (19 gerçek + 4 tuzak) veri setini
4 farklı arama modunda otomatik test eder:
  1. Yalnızca Vektör (`vector`)
  2. Yalnızca BM25 (`bm25`)
  3. Hibrit RRF (`hybrid_rrf`)
  4. Hibrit + FlashRank (`hybrid_rerank`)

Hesaplanan Metrikler:
  - Hit% (Belge & Sayfa İsabet Oranı)
  - MRR (Mean Reciprocal Rank — Doğru Belge/Sayfanın Ortalama Ters Sırası)
  - Sadakat / Groundedness% (Yanıtın Kaynak Parçalara Kelime/Atıf Sadakati)
  - Tuzak Soru Reddetme% (Adversarial Refusal Accuracy)
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from . import config
from .ingest import compute_embeddings
from .llm import answer_question
from .retrieval import RetrievalMode, retrieve_chunks

console = Console()

EVALUATION_MODES: list[tuple[str, RetrievalMode]] = [
    ("1. Yalnızca Vektör (ChromaDB)", "vector"),
    ("2. Yalnızca BM25 (rank-bm25)", "bm25"),
    ("3. Hibrit RRF (k=60)", "hybrid_rrf"),
    ("4. Hibrit + FlashRank (CPU)", "hybrid_rerank"),
]


def load_testset(path: Path = config.TESTSET_PATH) -> list[dict]:
    """23 soruluk test veri setini yükler."""
    if not path.exists():
        raise FileNotFoundError(f"Test veri seti bulunamadı: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict) and "questions" in data:
        return data["questions"]
    return list(data)


def compute_hit_and_rr(
    chunks: list[dict],
    expected_doc: str | None,
    expected_page: int | None,
) -> tuple[float, float]:
    """
    Gerçek sorular için getirilen parçalar arasında beklenen PDF ve sayfa numarasının
    tam eşleşip eşleşmediğini (Hit: 1.0 veya 0.0) ve Reciprocal Rank (1/sıra) değerini hesaplar.
    """
    if not expected_doc:
        return 0.0, 0.0

    for rank_idx, chunk in enumerate(chunks, start=1):
        doc_match = chunk["document_name"].lower() == expected_doc.lower()
        page_match = (expected_page is None) or (int(chunk["page_number"]) == int(expected_page))
        if doc_match and page_match:
            return 1.0, round(1.0 / rank_idx, 4)

    return 0.0, 0.0


def evaluate_single_mode(
    questions: list[dict],
    mode: RetrievalMode,
    use_fusion: bool = False,
    top_k: int = config.FINAL_TOP_K,
) -> dict:
    """Tek bir arama modunu tüm test soruları üzerinde çalıştırır ve metrikleri toplar."""
    real_hits: list[float] = []
    real_rrs: list[float] = []
    groundedness_scores: list[float] = []
    adversarial_refusals: list[float] = []
    latencies_ms: list[int] = []
    per_question_logs: list[dict] = []

    total_q = len(questions)
    for idx, item in enumerate(questions, start=1):
        if idx % 5 == 0 or idx == total_q:
            print(f"    [{mode}] İlerleme: {idx}/{total_q}", flush=True)
        q_id = item.get("id", "?")
        q_text = item["question"]
        is_adv = bool(item.get("is_adversarial", False))
        exp_doc = item.get("expected_document")
        exp_page = item.get("expected_page")

        result = answer_question(q_text, mode=mode, top_k=top_k, use_fusion=use_fusion)
        latencies_ms.append(result["timings_ms"]["total_ms"])

        # Arama katmanı ham parçaları (reddedilse bile retrieval kalitesini ölçmek için)
        raw_chunks = result["chunks"]
        if not raw_chunks and not is_adv:
            raw_chunks = retrieve_chunks(q_text, mode=mode, top_k=top_k, use_fusion=use_fusion)["chunks"]

        if is_adv:
            refused_correctly = 1.0 if result["refused"] else 0.0
            adversarial_refusals.append(refused_correctly)
            # Tuzak soruyu reddetmek %100 sadakattir (uydurmama)
            groundedness_scores.append(1.0 if result["refused"] else 0.0)
            hit_val, rr_val = None, None
        else:
            hit_val, rr_val = compute_hit_and_rr(raw_chunks, exp_doc, exp_page)
            real_hits.append(hit_val)
            real_rrs.append(rr_val)
            # Gerçek soruda yanıt reddedilmediyse kelime örtüşmesi ve atıf varlığına göre sadakat puanı
            if result["refused"]:
                groundedness_scores.append(0.0)
            else:
                # Extractive fallback veya yüksek kelime örtüşmesi + kaynak atfı sadakati belirler
                overlap = float(result.get("lexical_overlap", 0.0))
                has_citation = 1.0 if result.get("citations") else 0.5
                g_score = min(1.0, (overlap * 1.35) * has_citation)
                groundedness_scores.append(round(g_score, 4))

        per_question_logs.append(
            {
                "id": q_id,
                "question": q_text,
                "is_adversarial": is_adv,
                "expected_document": exp_doc,
                "expected_page": exp_page,
                "hit": hit_val,
                "rr": rr_val,
                "refused": result["refused"],
                "confidence": result["confidence"],
                "lexical_overlap": result["lexical_overlap"],
                "answer": result["answer"],
            }
        )

    hit_rate_pct = round(statistics.mean(real_hits) * 100, 2) if real_hits else 0.0
    mrr_score = round(statistics.mean(real_rrs), 4) if real_rrs else 0.0
    groundedness_pct = round(statistics.mean(groundedness_scores) * 100, 2) if groundedness_scores else 0.0
    adv_refusal_pct = round(statistics.mean(adversarial_refusals) * 100, 2) if adversarial_refusals else 0.0
    avg_latency = round(statistics.mean(latencies_ms), 1) if latencies_ms else 0.0

    return {
        "mode": mode,
        "total_questions": len(questions),
        "real_questions": len(real_hits),
        "adversarial_questions": len(adversarial_refusals),
        "hit_rate_pct": hit_rate_pct,
        "mrr": mrr_score,
        "groundedness_pct": groundedness_pct,
        "adversarial_refusal_pct": adv_refusal_pct,
        "avg_latency_ms": avg_latency,
        "details": per_question_logs,
    }


def run_full_evaluation(use_fusion: bool = False, top_k: int = config.FINAL_TOP_K) -> list[dict]:
    """4 arama modunu sırayla değerlendirir ve Rich karşılaştırma tablosu basar."""
    questions = load_testset()
    real_count = sum(1 for q in questions if not q.get("is_adversarial", False))
    adv_count = sum(1 for q in questions if q.get("is_adversarial", False))

    console.print(
        Panel(
            f"Toplam Soru: [bold]{len(questions)}[/bold] "
            f"([green]{real_count} Gerçek Kurumsal Soru[/green] + [red]{adv_count} Tuzak Soru[/red])\n"
            f"RAG-Fusion: [bold]{'Açık' if use_fusion else 'Kapalı'}[/bold] | Top-K: [bold]{top_k}[/bold]",
            title="[bold bright_cyan]Akademik Doğrulama ve Kıyaslama Motoru (src/evaluate.py)[/bold bright_cyan]",
            border_style="cyan",
        )
    )

    # Tüm test sorularının embedding vektörlerini tek seferde önceden hesapla ve önbelleğe al
    compute_embeddings([q["question"] for q in questions])

    all_reports: list[dict] = []
    for label, mode_key in EVALUATION_MODES:
        console.print(f"[cyan]>>> Değerlendiriliyor:[/cyan] [bold]{label}[/bold] ...")
        report = evaluate_single_mode(questions, mode=mode_key, use_fusion=use_fusion, top_k=top_k)
        report["label"] = label
        all_reports.append(report)

    summary_table = Table(
        title="4 Arama Modu Akademik Performans Kıyaslaması",
        box=box.DOUBLE_EDGE,
        header_style="bold bright_yellow",
        show_lines=True,
    )
    summary_table.add_column("Arama Modu", style="bold cyan", width=32)
    summary_table.add_column("Hit% (İsabet)", justify="right", style="green", width=15)
    summary_table.add_column("MRR (Sıra Kalitesi)", justify="right", style="magenta", width=19)
    summary_table.add_column("Sadakat (Groundedness%)", justify="right", style="blue", width=23)
    summary_table.add_column("Tuzak Reddetme%", justify="right", style="bold red", width=17)
    summary_table.add_column("Ort. Süre (ms)", justify="right", width=15)

    for rep in all_reports:
        summary_table.add_row(
            rep["label"],
            f"%{rep['hit_rate_pct']:.2f}",
            f"{rep['mrr']:.4f}",
            f"%{rep['groundedness_pct']:.2f}",
            f"%{rep['adversarial_refusal_pct']:.2f}",
            f"{rep['avg_latency_ms']:.1f} ms",
        )

    console.print()
    console.print(summary_table)

    # Raporu JSON olarak kaydet
    config.STORAGE_DIR.mkdir(parents=True, exist_ok=True)
    report_path = config.STORAGE_DIR / "latest_evaluation_report.json"
    report_path.write_text(json.dumps(all_reports, ensure_ascii=False, indent=2), encoding="utf-8")
    console.print(f"\n[dim]Detaylı JSON değerlendirme raporu kaydedildi: {report_path}[/dim]")
    return all_reports


def main() -> None:
    parser = argparse.ArgumentParser(description="4 Arama Modunu Kıyaslayan Akademik RAG Değerlendirme Motoru")
    parser.add_argument("--fusion", action="store_true", help="Değerlendirmeyi RAG-Fusion açıkken çalıştır")
    parser.add_argument("--top-k", type=int, default=config.FINAL_TOP_K, help="Top-K parça sayısı")
    args = parser.parse_args()

    run_full_evaluation(use_fusion=args.fusion, top_k=args.top_k)


if __name__ == "__main__":
    main()
