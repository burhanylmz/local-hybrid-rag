"""
Merkezi Yapılandırma Modülü (src/config.py)
-------------------------------------------
Yerel Kurumsal Hibrit RAG sisteminin model parametreleri, dosya yolları,
parçalama (chunking) sınırları, RRF sabiti ve halüsinasyon kalkanı eşiklerini
tek bir merkezden yönetir.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

# Windows konsollarında Türkçe karakter (UTF-8) kodlama hatalarını önle
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

# Yerel Ollama çağrılarının (localhost/127.0.0.1) sistem HTTP vekil sunucusuna yönlendirilmesini önle
for _proxy_var in ("NO_PROXY", "no_proxy"):
    _existing = [x.strip() for x in os.environ.get(_proxy_var, "").split(",") if x.strip()]
    for _local_host in ("localhost", "127.0.0.1"):
        if _local_host not in _existing:
            _existing.append(_local_host)
    os.environ[_proxy_var] = ",".join(_existing)

# --- Klasör ve Veritabanı Yolları ---
BASE_DIR: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = BASE_DIR / "data"
DOCS_DIR: Path = DATA_DIR / "docs"
TESTSET_PATH: Path = DATA_DIR / "testset.json"

STORAGE_DIR: Path = BASE_DIR / ".storage"
SQLITE_DB_PATH: Path = STORAGE_DIR / "metadata_store.sqlite3"
CHROMA_DB_DIR: Path = STORAGE_DIR / "chroma_index"
CHROMA_COLLECTION_NAME: str = "corporate_hybrid_chunks"

# --- Yerel Ollama Model Ayarları ---
OLLAMA_HOST: str = os.getenv("OLLAMA_HOST", "http://localhost:11434")
LLM_MODEL_NAME: str = os.getenv("RAG_LLM_MODEL", "qwen2.5")
EMBEDDING_MODEL_NAME: str = os.getenv("RAG_EMBED_MODEL", "bge-m3")
EMBEDDING_DIMENSION: int = 1024  # bge-m3 standart vektör boyutu
LLM_TEMPERATURE: float = 0.0     # Katman 3: Deterministik, sıfır rastgelelik

# --- Belge Parçalama (Chunking) Ayarları ---
TARGET_CHUNK_TOKENS: int = 500
CHUNK_OVERLAP_TOKENS: int = 75
APPROX_CHARS_PER_TOKEN: int = 4  # Yaklaşık 1 token ~ 4 karakter

# --- Hibrit Arama, RAG-Fusion ve FlashRank Ayarları ---
RRF_K: int = 60                  # Reciprocal Rank Fusion sabiti: Σ 1 / (60 + rank)
RRF_CANDIDATE_POOL: int = 25     # FlashRank'e gönderilecek en iyi RRF aday sayısı
FINAL_TOP_K: int = 8             # Yeniden sıralama sonrası LLM'e aktarılacak varsayılan parça sayısı
DEFAULT_USE_FUSION: bool = True  # RAG-Fusion çoklu sorgu türetimi varsayılan olarak açık
FUSION_QUERY_VARIANTS: int = 3   # RAG-Fusion aktifken türetilecek alternatif sorgu sayısı
FLASHRANK_MODEL_NAME: str = os.getenv("RAG_FLASHRANK_MODEL", "ms-marco-MultiBERT-L-12")

# --- 5 Katmanlı Halüsinasyon Kalkanı (Guardrails) Eşikleri ---
MIN_QUERY_LENGTH: int = 4        # Katman 1: Minimum anlamlı sorgu karakter sayısı
CONFIDENCE_THRESHOLD: float = float(os.getenv("RAG_CONFIDENCE_THRESHOLD", "0.61"))  # Katman 2: Güven eşiği (bge-m3 ölçeği)
MIN_LEXICAL_OVERLAP: float = 0.16  # Katman 5: Üretilen yanıt ile kaynak parçalar arası minimum kelime örtüşmesi
MAX_NGRAM_REPEAT: int = 5        # Katman 5: Tekrarlayan n-gram bozuk üretim tespiti

STANDARD_REFUSAL_MESSAGE: str = "Belgelerde bu bilgi bulunmamaktadır."
EMPTY_QUERY_MESSAGE: str = "Sorgu çok kısa veya anlamsız. Lütfen en az 4 karakterlik geçerli bir soru girin."
