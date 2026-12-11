"""
FastAPI + Pydantic REST Servisi (src/api.py)
--------------------------------------------
Uç Noktalar:
  - POST /ingest    : `data/docs/` altındaki PDF belgelerini PyPDF ile okur, ~500 token
                      parçalara böler, ChromaDB (1024-dim bge-m3) ve SQLite'a indeksler.
  - POST /ask       : 5 katmanlı halüsinasyon kalkanı, RAG-Fusion, Hibrit RRF ve FlashRank
                      ile soruyu yanıtlar ve kaynak/sayfa atıflarını döner.
  - POST /summarize : Belirtilen PDF belgesinin tüm sayfalarını bağlama alarak bütünsel özet üretir.
  - GET  /health    : Sistem ve indeks durumunu döner.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from . import config
from .ingest import count_indexed_chunks, ingest_directory, list_indexed_documents
from .llm import answer_question, summarize_document

app = FastAPI(
    title="Yerel Kurumsal Hibrit RAG API",
    description=(
        "%100 Çevrimdışı (Offline) Ollama (qwen2.5 + bge-m3), ChromaDB, SQLite, "
        "rank-bm25, RRF (k=60), FlashRank ve 5 Katmanlı Halüsinasyon Kalkanı REST Servisi."
    ),
    version="1.0.0",
)


# ---------------------------------------------------------------------------
# Pydantic Katı Tip Şemaları
# ---------------------------------------------------------------------------


class IngestRequest(BaseModel):
    docs_directory: str | None = Field(
        default=None,
        description="İndekslenecek PDF klasörü (boş bırakılırsa data/docs kullanılır).",
    )
    clear_existing: bool = Field(
        default=True,
        description="Mevcut ChromaDB ve SQLite indeksini temizleyip yeniden oluştur.",
    )


class IngestResponse(BaseModel):
    total_documents: int
    total_chunks: int
    documents: dict[str, int]
    embedding_model: str
    embedding_dimension: int


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, description="Kurumsal belgelere sorulacak soru")
    mode: Literal["vector", "bm25", "hybrid_rrf", "hybrid_rerank"] = Field(
        default="hybrid_rerank",
        description="Arama modu: vector | bm25 | hybrid_rrf | hybrid_rerank",
    )
    use_fusion: bool = Field(
        default=config.DEFAULT_USE_FUSION,
        description="RAG-Fusion ile 3-4 alternatif sorgu türetimini etkinleştir (varsayılan: açık)",
    )
    top_k: int = Field(
        default=config.FINAL_TOP_K,
        ge=1,
        le=15,
        description="Yeniden sıralama sonrası seçilecek en alakalı parça sayısı",
    )


class CitationSchema(BaseModel):
    ref_id: int
    label: str
    document_name: str
    page_number: int
    chunk_id: str
    confidence: float
    raw_text: str
    cited_in_answer: bool


class ChunkSchema(BaseModel):
    chunk_id: str
    document_name: str
    page_number: int
    chunk_order: int
    raw_text: str
    vector_score: float
    bm25_score: float
    rrf_score: float
    rerank_score: float | None = None
    confidence: float


class AskResponse(BaseModel):
    question: str
    answer: str
    refused: bool
    guardrail_triggered: str | None = None
    used_extractive_fallback: bool
    confidence: float
    lexical_overlap: float
    mode: str
    use_fusion: bool
    fusion_queries: list[str]
    citations: list[CitationSchema]
    chunks: list[ChunkSchema]
    timings_ms: dict[str, int]


class SummarizeRequest(BaseModel):
    document_name: str | None = Field(
        default=None,
        description="Özetlenecek PDF dosya adı (boş bırakılırsa ilk indekslenmiş belge özetlenir).",
    )


class SummarizeResponse(BaseModel):
    document_name: str
    summary: str
    page_count: int
    chunk_count: int
    elapsed_ms: int


# ---------------------------------------------------------------------------
# REST Uç Noktaları
# ---------------------------------------------------------------------------


@app.get("/health", tags=["Sistem"])
def health_check() -> dict:
    """Sistem sağlık durumunu ve indekslenen belge/parça sayılarını döner."""
    return {
        "status": "ok",
        "llm_model": config.LLM_MODEL_NAME,
        "embedding_model": config.EMBEDDING_MODEL_NAME,
        "embedding_dimension": config.EMBEDDING_DIMENSION,
        "indexed_documents": list_indexed_documents(),
        "indexed_chunks": count_indexed_chunks(),
    }


@app.post("/ingest", response_model=IngestResponse, tags=["RAG"])
def api_ingest(payload: IngestRequest = IngestRequest()) -> IngestResponse:
    """PDF belgelerini okur, ~500 token cümle duyarlı parçalara böler ve indeksler."""
    target_dir = Path(payload.docs_directory) if payload.docs_directory else config.DOCS_DIR
    if not target_dir.exists():
        raise HTTPException(status_code=400, detail=f"Klasör bulunamadı: {target_dir}")

    summary = ingest_directory(docs_dir=target_dir, clear_existing=payload.clear_existing)
    return IngestResponse(**summary)


@app.post("/ask", response_model=AskResponse, tags=["RAG"])
def api_ask(payload: AskRequest) -> AskResponse:
    """5 Katmanlı Halüsinasyon Kalkanı ve Hibrit Arama ile soruyu yanıtlar."""
    result = answer_question(
        query=payload.question,
        mode=payload.mode,
        top_k=payload.top_k,
        use_fusion=payload.use_fusion,
    )
    return AskResponse(**result)


@app.post("/summarize", response_model=SummarizeResponse, tags=["RAG"])
def api_summarize(payload: SummarizeRequest = SummarizeRequest()) -> SummarizeResponse:
    """Parça aramasını atlayarak belgenin tamamını bağlama alıp özetler."""
    result = summarize_document(document_name=payload.document_name)
    return SummarizeResponse(**result)
