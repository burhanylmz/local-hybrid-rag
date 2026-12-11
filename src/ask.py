"""
Rich Destekli Komut Satırı Arayüzü (src/ask.py)
-----------------------------------------------
Kullanım:
  python -m src.ask "soru" --fusion --compare --show-chunks
Özellikler:
  - `--fusion`: RAG-Fusion ile alternatif sorgular türeterek arama yapar.
  - `--compare`: Vektör, BM25 ve Hibrit+FlashRank sonuçlarını yan yana renkli tabloda kıyaslar.
  - `--show-chunks`: Seçilen parçaları, sayfa numaralarını ve skorlarını (Vektör, BM25, RRF, FlashRank) gösterir.
"""

from __future__ import annotations

import argparse

from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from . import config
from .llm import answer_question

console = Console()


def render_chunks_table(chunks: list[dict], title: str = "Seçilen Belge Parçaları (Chunks)") -> None:
    """Getirilen parçaları Rich tablosu olarak terminale basar."""
    table = Table(title=title, box=box.ROUNDED, show_lines=True, header_style="bold cyan")
    table.add_column("Atıf", justify="center", style="bold yellow", width=6)
    table.add_column("Belge Adı", style="green", width=26)
    table.add_column("Sayfa", justify="center", style="magenta", width=7)
    table.add_column("Vektör", justify="right", width=8)
    table.add_column("BM25", justify="right", width=8)
    table.add_column("RRF (k=60)", justify="right", width=10)
    table.add_column("FlashRank", justify="right", width=10)
    table.add_column("Güven", justify="right", style="bold", width=8)
    table.add_column("Metin Özeti", style="white")

    if not chunks:
        console.print("[yellow]Hiçbir belge parçası eşleşmedi.[/yellow]")
        return

    for idx, ch in enumerate(chunks, start=1):
        preview = ch["raw_text"].replace("\n", " ")
        if len(preview) > 130:
            preview = preview[:127] + "..."

        rerank_str = f"{ch['rerank_score']:.4f}" if ch.get("rerank_score") is not None else "-"
        table.add_row(
            f"[{idx}]",
            ch["document_name"],
            str(ch["page_number"]),
            f"{ch.get('vector_score', 0.0):.4f}",
            f"{ch.get('bm25_score', 0.0):.4f}",
            f"{ch.get('rrf_score', 0.0):.5f}",
            rerank_str,
            f"{ch.get('confidence', 0.0):.4f}",
            preview,
        )

    console.print(table)


def render_single_result(result: dict, show_chunks: bool = False) -> None:
    """Tek bir arama modunun yanıtını, kalkan bilgisini ve parçalarını görüntüler."""
    if result.get("use_fusion") and len(result.get("fusion_queries", [])) > 1:
        q_lines = "\n".join(f"  {i}. {q}" for i, q in enumerate(result["fusion_queries"], start=1))
        console.print(
            Panel(
                q_lines,
                title="[bold magenta]RAG-Fusion Alternatif Arama Sorguları[/bold magenta]",
                border_style="magenta",
            )
        )

    if show_chunks:
        render_chunks_table(result.get("chunks", []))

    border = "red" if result["refused"] else ("yellow" if result["used_extractive_fallback"] else "green")
    subtitle_parts = [
        f"Mod: {result['mode']}",
        f"Güven: {result['confidence']:.3f}",
        f"Örtüşme: {result['lexical_overlap']:.2f}",
        f"Süre: {result['timings_ms']['total_ms']} ms",
    ]
    if result.get("guardrail_triggered"):
        subtitle_parts.append(f"Kalkan: {result['guardrail_triggered']}")

    console.print(
        Panel(
            result["answer"],
            title="[bold]Kurumsal Hibrit RAG Yanıtı[/bold]",
            subtitle=" | ".join(subtitle_parts),
            border_style=border,
        )
    )

    if result.get("citations"):
        cit_table = Table(title="Kaynak Atıfları", box=box.SIMPLE_HEAD, header_style="bold blue")
        cit_table.add_column("Atıf", style="bold yellow", width=6)
        cit_table.add_column("PDF Dosyası", style="green")
        cit_table.add_column("Sayfa No", justify="center", style="magenta")
        cit_table.add_column("Güven Skoru", justify="right")
        for cit in result["citations"]:
            cit_table.add_row(
                cit["label"],
                cit["document_name"],
                str(cit["page_number"]),
                f"{cit['confidence']:.4f}",
            )
        console.print(cit_table)


def run_comparison(query: str, use_fusion: bool = config.DEFAULT_USE_FUSION, show_chunks: bool = False, top_k: int = config.FINAL_TOP_K) -> None:
    """
    Vektör, BM25 ve Hibrit+Rerank modlarını yan yana çalıştırıp Rich tablosuyla kıyaslar.
    """
    modes_to_compare: list[tuple[str, str]] = [
        ("1. Vektör (ChromaDB bge-m3)", "vector"),
        ("2. Anahtar Kelime (rank-bm25)", "bm25"),
        ("3. Hibrit RRF + FlashRank", "hybrid_rerank"),
    ]

    comp_table = Table(
        title=f"Arama Modları Kıyaslama Tablosu {'(RAG-Fusion Aktif)' if use_fusion else ''}",
        box=box.DOUBLE_EDGE,
        show_lines=True,
        header_style="bold bright_cyan",
    )
    comp_table.add_column("Arama Modu", style="bold cyan", width=26)
    comp_table.add_column("En İyi Kaynak (Sayfa)", style="green", width=26)
    comp_table.add_column("Güven", justify="right", width=8)
    comp_table.add_column("Örtüşme", justify="right", width=8)
    comp_table.add_column("Durum / Kalkan", style="yellow", width=20)
    comp_table.add_column("Üretilen Yanıt", style="white")

    mode_results: list[tuple[str, dict]] = []
    for label, m_code in modes_to_compare:
        res = answer_question(query, mode=m_code, top_k=top_k, use_fusion=use_fusion)  # type: ignore[arg-type]
        mode_results.append((label, res))

        top_chunks = res.get("chunks", [])
        top_src = (
            f"{top_chunks[0]['document_name']} (S.{top_chunks[0]['page_number']})"
            if top_chunks
            else "-"
        )
        status = (
            "REDDEDİLDİ"
            if res["refused"]
            else ("EXTRACTIVE FALLBACK" if res["used_extractive_fallback"] else "LLM DOĞRULANDI")
        )
        comp_table.add_row(
            label,
            top_src,
            f"{res['confidence']:.3f}",
            f"{res['lexical_overlap']:.2f}",
            status,
            res["answer"],
        )

    console.print(comp_table)

    if show_chunks:
        for label, res in mode_results:
            render_chunks_table(res.get("chunks", []), title=f"{label} — Seçilen Parçalar")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Yerel Kurumsal Hibrit RAG — Rich Destekli Komut Satırı Arayüzü"
    )
    parser.add_argument("question", nargs="*", help="Sorulacak kurumsal soru")
    parser.add_argument(
        "--mode",
        choices=["vector", "bm25", "hybrid_rrf", "hybrid_rerank"],
        default="hybrid_rerank",
        help="Arama modu (varsayılan: hybrid_rerank)",
    )
    parser.add_argument(
        "--fusion",
        dest="fusion",
        action="store_true",
        default=config.DEFAULT_USE_FUSION,
        help="RAG-Fusion ile çoklu sorgu türetimini etkinleştir (varsayılan: açık)",
    )
    parser.add_argument(
        "--no-fusion",
        dest="fusion",
        action="store_false",
        help="RAG-Fusion çoklu sorgu türetimini devre dışı bırak",
    )
    parser.add_argument(
        "--compare",
        action="store_true",
        help="Vektör, BM25 ve Hibrit+FlashRank modlarını kıyasla",
    )
    parser.add_argument(
        "--show-chunks",
        action="store_true",
        help="Getirilen parçaları ve skor detaylarını tabloda göster",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=config.FINAL_TOP_K,
        help="Seçilecek parça sayısı (varsayılan: 8)",
    )
    args = parser.parse_args()

    query_text = " ".join(args.question).strip()
    if not query_text:
        console.print("[bold red]Lütfen bir soru girin. Örnek:[/bold red] python -m src.ask \"Yıllık izin kaç gündür?\" --fusion --compare --show-chunks")
        return

    console.print(
        Panel(
            f"[bold white]{query_text}[/bold white]",
            title="[bold blue]Sorgu[/bold blue]",
            border_style="blue",
        )
    )

    if args.compare:
        run_comparison(
            query_text,
            use_fusion=args.fusion,
            show_chunks=args.show_chunks,
            top_k=args.top_k,
        )
    else:
        res = answer_question(
            query_text,
            mode=args.mode,
            top_k=args.top_k,
            use_fusion=args.fusion,
        )
        render_single_result(res, show_chunks=args.show_chunks)


if __name__ == "__main__":
    main()
