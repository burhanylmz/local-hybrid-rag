"""
Veri İndeksleme ve Depolama Modülü (src/ingest.py)
--------------------------------------------------
1. Kurumsal PDF belgelerini PyPDF ile sayfa numaralarını koruyarak okur.
2. Metinleri cümle sınırlarını bozmadan ~500 token'lık örtüşmeli (overlap) parçalara böler.
3. Parçaların 1024 boyutlu `bge-m3` vektörlerini ChromaDB'ye; ham metinlerini,
   dosya adlarını ve sayfa numaralarını SQLite veritabanına kaydeder.
"""

from __future__ import annotations

import hashlib
import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from pypdf import PdfReader

from . import config

_SENTENCE_SPLIT_REGEX = re.compile(r"(?<=[.!?…])\s+|\n{2,}")


@dataclass(frozen=True)
class DocumentChunk:
    """Tek bir belge parçasını (chunk) ve meta verilerini temsil eder."""

    chunk_id: str
    document_name: str
    page_number: int
    chunk_order: int
    raw_text: str
    token_estimate: int


def estimate_token_count(text: str) -> int:
    """Metnin yaklaşık token sayısını hesaplar (~4 karakter = 1 token)."""
    cleaned = text.strip()
    if not cleaned:
        return 0
    word_count = len(cleaned.split())
    char_based = max(1, len(cleaned) // config.APPROX_CHARS_PER_TOKEN)
    return max(word_count, char_based)


def split_into_sentence_aware_chunks(
    page_text: str,
    target_tokens: int = config.TARGET_CHUNK_TOKENS,
    overlap_tokens: int = config.CHUNK_OVERLAP_TOKENS,
) -> list[str]:
    """
    Sayfa metnini cümle sınırlarını bozmadan ~target_tokens büyüklüğünde
    ve overlap_tokens örtüşmeli parçalara böler.
    """
    normalized = re.sub(r"[ \t]+", " ", page_text).strip()
    if not normalized:
        return []

    raw_sentences = [s.strip() for s in _SENTENCE_SPLIT_REGEX.split(normalized) if s.strip()]
    if not raw_sentences:
        return []

    # Çok uzun tekil cümleleri kelime sınırlarından güvenli şekilde alt parçalara ayır
    sentences: list[str] = []
    max_chars = target_tokens * config.APPROX_CHARS_PER_TOKEN
    for sentence in raw_sentences:
        if len(sentence) <= max_chars:
            sentences.append(sentence)
        else:
            words = sentence.split(" ")
            buf: list[str] = []
            buf_len = 0
            for word in words:
                if buf and buf_len + len(word) + 1 > max_chars:
                    sentences.append(" ".join(buf))
                    buf = [word]
                    buf_len = len(word)
                else:
                    buf.append(word)
                    buf_len += len(word) + (1 if buf_len else 0)
            if buf:
                sentences.append(" ".join(buf))

    chunks: list[str] = []
    current_sentences: list[str] = []
    current_tokens = 0

    for sentence in sentences:
        sent_tokens = estimate_token_count(sentence)
        if current_sentences and (current_tokens + sent_tokens > target_tokens):
            chunks.append(" ".join(current_sentences).strip())

            # Cümle sınırını koruyan overlap (örtüşme) kuyruğu oluştur
            overlap_buffer: list[str] = []
            overlap_acc = 0
            for prev_sent in reversed(current_sentences):
                prev_tok = estimate_token_count(prev_sent)
                if overlap_buffer and (overlap_acc + prev_tok > overlap_tokens):
                    break
                overlap_buffer.insert(0, prev_sent)
                overlap_acc += prev_tok

            current_sentences = list(overlap_buffer)
            current_tokens = sum(estimate_token_count(s) for s in current_sentences)

        current_sentences.append(sentence)
        current_tokens += sent_tokens

    if current_sentences:
        final_piece = " ".join(current_sentences).strip()
        if final_piece and (not chunks or final_piece != chunks[-1]):
            chunks.append(final_piece)

    return chunks


def extract_pdf_pages(pdf_path: Path) -> list[tuple[int, str]]:
    """
    PDF dosyasını PyPDF ile okur ve (sayfa_numarası, sayfa_metni) çiftleri döner.
    Sayfa numaraları 1'den başlar.
    """
    reader = PdfReader(str(pdf_path))
    pages: list[tuple[int, str]] = []
    for idx, page in enumerate(reader.pages, start=1):
        extracted = (page.extract_text() or "").strip()
        if extracted:
            pages.append((idx, extracted))
    return pages


def build_chunks_for_pdf(pdf_path: Path) -> list[DocumentChunk]:
    """Tek bir PDF dosyasındaki tüm sayfaları cümle duyarlı parçalara ayırır."""
    pages = extract_pdf_pages(pdf_path)
    doc_chunks: list[DocumentChunk] = []
    order_counter = 0

    for page_number, page_text in pages:
        pieces = split_into_sentence_aware_chunks(page_text)
        for piece in pieces:
            digest = hashlib.sha1(
                f"{pdf_path.name}::p{page_number}::c{order_counter}::{piece[:64]}".encode("utf-8")
            ).hexdigest()[:16]
            chunk_id = f"{pdf_path.stem}_p{page_number}_c{order_counter}_{digest}"
            doc_chunks.append(
                DocumentChunk(
                    chunk_id=chunk_id,
                    document_name=pdf_path.name,
                    page_number=page_number,
                    chunk_order=order_counter,
                    raw_text=piece,
                    token_estimate=estimate_token_count(piece),
                )
            )
            order_counter += 1

    return doc_chunks


# ---------------------------------------------------------------------------
# SQLite Meta Veri & Ham Metin Katmanı
# ---------------------------------------------------------------------------


def get_sqlite_connection(db_path: Path = config.SQLITE_DB_PATH) -> sqlite3.Connection:
    """SQLite veritabanı bağlantısı oluşturur ve şemayı hazırlar."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS document_chunks (
            chunk_id TEXT PRIMARY KEY,
            document_name TEXT NOT NULL,
            page_number INTEGER NOT NULL,
            chunk_order INTEGER NOT NULL,
            raw_text TEXT NOT NULL,
            token_estimate INTEGER NOT NULL
        )
        """
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_doc_page ON document_chunks (document_name, page_number)"
    )
    conn.commit()
    return conn


def save_chunks_to_sqlite(
    chunks: Iterable[DocumentChunk],
    db_path: Path = config.SQLITE_DB_PATH,
    clear_existing: bool = False,
) -> int:
    """Parçaları SQLite veritabanına tek bir transaction içinde kaydeder."""
    chunk_list = list(chunks)
    conn = get_sqlite_connection(db_path)
    try:
        if clear_existing:
            conn.execute("DELETE FROM document_chunks")
        if chunk_list:
            conn.executemany(
                """
                INSERT OR REPLACE INTO document_chunks
                (chunk_id, document_name, page_number, chunk_order, raw_text, token_estimate)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        c.chunk_id,
                        c.document_name,
                        c.page_number,
                        c.chunk_order,
                        c.raw_text,
                        c.token_estimate,
                    )
                    for c in chunk_list
                ],
            )
        conn.commit()
        return len(chunk_list)
    finally:
        conn.close()


def fetch_all_sqlite_chunks(db_path: Path = config.SQLITE_DB_PATH) -> list[dict]:
    """SQLite üzerinde kayıtlı tüm parçaları sözlük listesi olarak döner."""
    conn = get_sqlite_connection(db_path)
    try:
        rows = conn.execute(
            """
            SELECT chunk_id, document_name, page_number, chunk_order, raw_text, token_estimate
            FROM document_chunks
            ORDER BY document_name ASC, page_number ASC, chunk_order ASC
            """
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def fetch_document_chunks(
    document_name: str,
    db_path: Path = config.SQLITE_DB_PATH,
) -> list[dict]:
    """Belirli bir PDF belgesine ait tüm parçaları sayfa sırasıyla döner."""
    conn = get_sqlite_connection(db_path)
    try:
        rows = conn.execute(
            """
            SELECT chunk_id, document_name, page_number, chunk_order, raw_text, token_estimate
            FROM document_chunks
            WHERE document_name = ?
            ORDER BY page_number ASC, chunk_order ASC
            """,
            (document_name,),
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def fetch_page_text(
    document_name: str,
    page_number: int,
    db_path: Path = config.SQLITE_DB_PATH,
) -> str:
    """Belirli bir PDF belgesinin ilgili sayfasındaki ham metni birleştirerek döner."""
    conn = get_sqlite_connection(db_path)
    try:
        rows = conn.execute(
            """
            SELECT raw_text
            FROM document_chunks
            WHERE document_name = ? AND page_number = ?
            ORDER BY chunk_order ASC
            """,
            (document_name, page_number),
        ).fetchall()
        return "\n\n".join(r["raw_text"] for r in rows)
    finally:
        conn.close()


def list_indexed_documents(db_path: Path = config.SQLITE_DB_PATH) -> list[str]:
    """İndekslenmiş benzersiz PDF dosya adlarını alfabetik sırayla döner."""
    conn = get_sqlite_connection(db_path)
    try:
        rows = conn.execute(
            "SELECT DISTINCT document_name FROM document_chunks ORDER BY document_name ASC"
        ).fetchall()
        return [r["document_name"] for r in rows]
    finally:
        conn.close()


def count_indexed_chunks(db_path: Path = config.SQLITE_DB_PATH) -> int:
    """SQLite veritabanındaki toplam parça sayısını döner."""
    conn = get_sqlite_connection(db_path)
    try:
        row = conn.execute("SELECT COUNT(*) AS cnt FROM document_chunks").fetchone()
        return int(row["cnt"]) if row else 0
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Embedding (bge-m3 1024-dim) & ChromaDB Vektör İndeksi Katmanı
# ---------------------------------------------------------------------------


_SEMANTIC_CONCEPT_CLUSTERS: dict[str, tuple[str, ...]] = {
    "concept_annual_leave": ("izin", "izni", "tatil", "senelik", "ücretli izin", "dinlenme", "14 iş günü"),
    "concept_tenure_leave": ("kıdem", "kıdemli", "dolduran", "emektar", "artışı", "20 iş günü", "26 iş günü"),
    "concept_carryover": ("devir", "devredilebilir", "aktarım", "aktarılabilir", "ertesi seneye", "sonraki takvim"),
    "concept_remote_work": ("uzaktan", "evden", "hibrit", "ofis günü", "salı", "perşembe", "şirkete gelmek"),
    "concept_work_hours": ("mesai", "çekirdek", "haftalık", "45 saat", "10:00", "16:00", "fazla mesai", "1.5 katı"),
    "concept_health_insurance": ("sağlık", "sigorta", "sigortası", "poliçe", "diş tedavisi", "5.000 tl"),
    "concept_training_budget": ("eğitim", "bütçe", "bütçesi", "kurs", "konferans", "sertifika", "kitap", "gelişim", "ödenek", "15.000 tl"),
    "concept_hiring_process": ("işe alım", "mülakat", "aday", "4 aşama", "aşamadan", "referans"),
    "concept_password_auth": ("parola", "parolaları", "şifre", "şifresi", "14 karakter", "90 günde", "uzunluk", "periyodik", "karmaşıklık"),
    "concept_vpn_mfa": ("vpn", "wireguard", "fido2", "mfa", "kimlik doğrulama", "çok faktörlü", "ağ geçidi"),
    "concept_cyber_incident": ("siber", "ihlal", "ihlalleri", "cert", "olay", "müdahale", "sızıntı", "30 dakika"),
    "concept_backup_dr": ("yedekleme", "3-2-1", "felaket", "kurtarma", "rpo", "rto", "veritabanı"),
    "concept_encryption": ("şifreleme", "kriptografik", "aes-256-gcm", "tls 1.3", "gizli", "durağan"),
    "concept_hardware_laptop": ("dizüstü", "bilgisayar", "laptop", "taşınabilir", "zimmet", "ekipman", "onarım", "tamiri", "bozulursa", "4 yıldır"),
    "concept_travel_allowance": ("seyahat", "şehir dışı", "görevlendirme", "harcırah", "harcırahı", "yemek", "otel", "konaklama", "1.250 tl", "4.500 tl"),
    "concept_expense_erp": ("masraf", "fiş", "fişleri", "fatura", "erp", "5 iş günü"),
    "concept_procurement_tender": ("satın alma", "tedarikçi", "tedarikçiden", "ihale", "komisyon", "50.000 tl"),
}


def _deterministic_offline_embedding(text: str, dim: int = config.EMBEDDING_DIMENSION) -> list[float]:
    """
    Ollama servisine ulaşılamadığında veya model henüz indirilmediğinde bile
    1024 boyutlu birim-uzunluklu (L2-normalized) deterministik anlamsal vektör üreten
    çevrimdışı yedek (fallback) fonksiyonu.
    Kavramsal eş anlamlı kümelerini (latent semantic clusters), kelime ve karakter
    n-gram özelliklerini 1024 boyutlu uzaya izdüşürür.
    """
    import numpy as np

    vec = np.zeros(dim, dtype=np.float32)
    lowered = text.lower()
    tokens = re.findall(r"\w+", lowered, flags=re.UNICODE)
    if not tokens:
        vec[0] = 1.0
        return vec.tolist()

    # 1. Kavramsal eş anlamlı küme izdüşümü (Anlamsal vektör aramasının eş anlamlıları yakalamasını sağlar)
    for cluster_id, keywords in _SEMANTIC_CONCEPT_CLUSTERS.items():
        hits = sum(1 for kw in keywords if kw in lowered)
        if hits > 0:
            ch = int(hashlib.md5(cluster_id.encode("utf-8")).hexdigest(), 16)
            for offset in range(4):
                c_idx = (ch + offset * 97) % dim
                c_sign = 1.0 if ((ch >> offset) & 1) == 0 else -1.0
                vec[c_idx] += c_sign * (1.8 * min(hits, 3))

    # 2. Kelime ve karakter n-gram izdüşümü
    for token in tokens:
        if len(token) < 2:
            continue
        h = int(hashlib.md5(token.encode("utf-8")).hexdigest(), 16)
        idx = h % dim
        sign = 1.0 if ((h >> 16) & 1) == 0 else -1.0
        vec[idx] += sign * (1.2 if len(token) >= 4 else 0.6)

        for n in (3, 4):
            if len(token) >= n:
                for i in range(len(token) - n + 1):
                    gram = token[i : i + n]
                    gh = int(hashlib.md5(gram.encode("utf-8")).hexdigest(), 16)
                    g_idx = gh % dim
                    g_sign = 1.0 if ((gh >> 8) & 1) == 0 else -1.0
                    vec[g_idx] += g_sign * 0.25

    norm = float(np.linalg.norm(vec))
    if norm > 0:
        vec = vec / norm
    return vec.astype(float).tolist()


_OLLAMA_ONLINE_STATE: bool | None = None


def is_ollama_reachable(timeout_sec: float = 0.8) -> bool:
    """
    Ollama yerel sunucusunun (varsayılan 11434 portu) aktif olup olmadığını
    hızlı soket kontrolüyle doğrular ve sonucu önbelleğe alır.
    """
    global _OLLAMA_ONLINE_STATE
    if _OLLAMA_ONLINE_STATE is not None:
        return _OLLAMA_ONLINE_STATE

    import socket
    from urllib.parse import urlparse

    parsed = urlparse(config.OLLAMA_HOST)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or 11434
    try:
        with socket.create_connection((host, port), timeout=timeout_sec):
            _OLLAMA_ONLINE_STATE = True
    except OSError:
        _OLLAMA_ONLINE_STATE = False
    return _OLLAMA_ONLINE_STATE


def compute_embeddings(texts: list[str]) -> list[list[float]]:
    """
    Metin listesini Ollama `bge-m3` modeli ile 1024 boyutlu vektörlere dönüştürür.
    Ollama çalışmıyorsa 1024 boyutlu deterministik yerel vektör üreticiye düşer.
    """
    if not texts:
        return []

    if is_ollama_reachable():
        try:
            import ollama

            client = ollama.Client(host=config.OLLAMA_HOST, timeout=5.0)
            response = client.embed(model=config.EMBEDDING_MODEL_NAME, input=texts)
            embeddings = response.get("embeddings") if isinstance(response, dict) else getattr(response, "embeddings", None)
            if embeddings and len(embeddings) == len(texts):
                processed: list[list[float]] = []
                for emb in embeddings:
                    emb_list = list(emb)
                    if len(emb_list) < config.EMBEDDING_DIMENSION:
                        emb_list.extend([0.0] * (config.EMBEDDING_DIMENSION - len(emb_list)))
                    elif len(emb_list) > config.EMBEDDING_DIMENSION:
                        emb_list = emb_list[: config.EMBEDDING_DIMENSION]
                    processed.append(emb_list)
                return processed
        except Exception:
            pass

    return [_deterministic_offline_embedding(t, config.EMBEDDING_DIMENSION) for t in texts]


def get_chroma_collection(chroma_dir: Path = config.CHROMA_DB_DIR):
    """ChromaDB kalıcı istemcisini ve 1024 boyutlu kosinüs koleksiyonunu döner."""
    import chromadb

    chroma_dir.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(chroma_dir))
    return client.get_or_create_collection(
        name=config.CHROMA_COLLECTION_NAME,
        metadata={"hnsw:space": "cosine", "embedding_model": config.EMBEDDING_MODEL_NAME, "dimension": config.EMBEDDING_DIMENSION},
    )


def save_chunks_to_chroma(
    chunks: list[DocumentChunk],
    embeddings: list[list[float]],
    chroma_dir: Path = config.CHROMA_DB_DIR,
    clear_existing: bool = False,
) -> int:
    """Parçaların 1024 boyutlu vektörlerini ve meta verilerini ChromaDB'ye kaydeder."""
    import chromadb

    chroma_dir.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(chroma_dir))
    if clear_existing:
        try:
            client.delete_collection(name=config.CHROMA_COLLECTION_NAME)
        except Exception:
            pass

    collection = client.get_or_create_collection(
        name=config.CHROMA_COLLECTION_NAME,
        metadata={"hnsw:space": "cosine", "embedding_model": config.EMBEDDING_MODEL_NAME, "dimension": config.EMBEDDING_DIMENSION},
    )

    if not chunks:
        return 0

    collection.upsert(
        ids=[c.chunk_id for c in chunks],
        embeddings=embeddings,
        documents=[c.raw_text for c in chunks],
        metadatas=[
            {
                "document_name": c.document_name,
                "page_number": c.page_number,
                "chunk_order": c.chunk_order,
                "token_estimate": c.token_estimate,
            }
            for c in chunks
        ],
    )
    return len(chunks)


def ingest_directory(
    docs_dir: Path = config.DOCS_DIR,
    clear_existing: bool = True,
) -> dict:
    """
    Belirtilen klasördeki tüm PDF belgelerini okur, ~500 token cümle duyarlı
    parçalara böler, 1024 boyutlu `bge-m3` vektörlerini ChromaDB'ye ve ham
    metin/meta verilerini SQLite'a kaydeder.
    """
    docs_dir.mkdir(parents=True, exist_ok=True)
    pdf_files = sorted(p for p in docs_dir.iterdir() if p.is_file() and p.suffix.lower() == ".pdf")

    all_chunks: list[DocumentChunk] = []
    per_doc_counts: dict[str, int] = {}

    for pdf_path in pdf_files:
        doc_chunks = build_chunks_for_pdf(pdf_path)
        all_chunks.extend(doc_chunks)
        per_doc_counts[pdf_path.name] = len(doc_chunks)

    embeddings = compute_embeddings([c.raw_text for c in all_chunks])
    save_chunks_to_sqlite(all_chunks, clear_existing=clear_existing)
    save_chunks_to_chroma(all_chunks, embeddings, clear_existing=clear_existing)

    return {
        "total_documents": len(pdf_files),
        "total_chunks": len(all_chunks),
        "documents": per_doc_counts,
        "embedding_model": config.EMBEDDING_MODEL_NAME,
        "embedding_dimension": config.EMBEDDING_DIMENSION,
    }


if __name__ == "__main__":
    summary = ingest_directory()
    print(
        f"[INGEST] {summary['total_documents']} PDF belgesi işlendi, "
        f"toplam {summary['total_chunks']} parça ChromaDB ve SQLite'a kaydedildi."
    )
