"""
Hibrit Arama, RAG-Fusion, RRF (k=60) ve FlashRank Modülü (src/retrieval.py)
--------------------------------------------------------------------------
1. RAG-Fusion aktifken kullanıcı sorusundan LLM yardımıyla 3-4 alternatif arama sorgusu türetir.
2. Her sorgu için ChromaDB (1024 boyutlu anlamsal vektör + NumPy kosinüs doğrulaması) ve
   `rank-bm25` (BM25Okapi ters dizin kelime araması) motorlarını çalıştırır.
3. Farklı ölçeklerdeki listeleri `RRF_Skoru(d) = Σ 1 / (60 + Sıra_m(d))` formülüyle birleştirir.
4. RRF'ten gelen en iyi 20 adayı FlashRank ile CPU üzerinde yeniden sıralayarak en alakalı
   3-5 parçayı seçer.
"""

from __future__ import annotations

import json
import re
from typing import Literal

import numpy as np
from rank_bm25 import BM25Okapi

from . import config
from .ingest import (
    compute_embeddings,
    fetch_all_sqlite_chunks,
    get_chroma_collection,
    is_ollama_reachable,
)

RetrievalMode = Literal["vector", "bm25", "hybrid_rrf", "hybrid_rerank"]

_TOKENIZER_RE = re.compile(r"\w+", re.UNICODE)
_TURKISH_STOPWORDS = {
    "ve", "veya", "ile", "için", "bir", "bu", "şu", "o", "da", "de",
    "mi", "mı", "mu", "mü", "ne", "nasıl", "kadar", "kaç", "olan", "olarak",
    "गibi", "gibi", "daha", "en", "çok", "her", "tüm", "var", "yok", "ise",
}

_FLASHRANK_INSTANCE = None
_FLASHRANK_UNAVAILABLE = False


def tokenize_for_bm25(text: str) -> list[str]:
    """
    BM25 ters dizin araması için Türkçe karakter duyarlı kelime ve kök-önek
    (prefix) belirteçleri üretir. Türkçe sondan eklemeli olduğu için 5+ harfli
    kelimelerin ilk 5 harflik kök-öneğini de dizine ekler.
    """
    raw_tokens = [
        tok
        for tok in _TOKENIZER_RE.findall(text.lower())
        if len(tok) >= 2 and tok not in _TURKISH_STOPWORDS
    ]
    expanded: list[str] = []
    for tok in raw_tokens:
        expanded.append(tok)
        if len(tok) >= 5:
            expanded.append(f"stem_{tok[:5]}")
    return expanded


def cosine_similarity_np(vec_a: list[float], vec_b: list[float]) -> float:
    """NumPy kullanarak iki vektör arasındaki kosinüs benzerliğini hesaplar."""
    arr_a = np.asarray(vec_a, dtype=np.float32)
    arr_b = np.asarray(vec_b, dtype=np.float32)
    denom = float(np.linalg.norm(arr_a) * np.linalg.norm(arr_b))
    if denom <= 1e-12:
        return 0.0
    sim = float(np.dot(arr_a, arr_b) / denom)
    return max(0.0, min(1.0, sim))


def generate_fusion_queries(
    original_query: str,
    num_variants: int = config.FUSION_QUERY_VARIANTS,
) -> list[str]:
    """
    RAG-Fusion için kullanıcı sorusundan Ollama (`qwen2.5`) yardımıyla 3-4 alternatif
    arama sorgusu türetir. Ollama çevrimdışıysa eş anlamlı sözlük tabanlı yerel
    sorgu genişleticiyi devreye sokar.
    """
    base = original_query.strip()
    if not base:
        return []

    prompt = (
        f"Kullanıcının kurumsal belge arama sorusunu, aynı bilgiyi hedefleyen fakat "
        f"farklı kelimeler ve eş anlamlılar kullanan {num_variants} alternatif arama sorgusuna dönüştür.\n"
        f"Sadece geçerli bir JSON nesnesi döndür: {{\"queries\": [\"...\", \"...\"]}}\n\n"
        f"Orijinal Soru: {base}"
    )

    variants: list[str] = []
    if is_ollama_reachable():
        try:
            import ollama

            client = ollama.Client(host=config.OLLAMA_HOST, timeout=8.0)
            resp = client.chat(
                model=config.LLM_MODEL_NAME,
                messages=[
                    {
                        "role": "system",
                        "content": "Sen kurumsal bilgi erişim uzmanısın. Sadece JSON formatında alternatif sorgular üretirsin.",
                    },
                    {"role": "user", "content": prompt},
                ],
                format="json",
                options={"temperature": 0.2},
            )
            content = resp["message"]["content"] if isinstance(resp, dict) else resp.message.content
            parsed = json.loads(content)
            raw_list = parsed.get("queries") or parsed.get("varyantlar") or []
            for item in raw_list:
                if isinstance(item, str) and item.strip() and item.strip().lower() != base.lower():
                    variants.append(item.strip())
        except Exception:
            pass

    if not variants:
        # Deterministik yerel eş anlamlı sorgu türetimi (Offline Fallback)
        synonym_map = {
            "izin": "yıllık tatil ve ücretli izin hakkı",
            "uzaktan": "evden çalışma ve hibrit ofis politikası",
            "evden": "uzaktan çalışma ve ofis günleri",
            "mesai": "çalışma saatleri ve fazla mesai ücreti",
            "sigorta": "özel sağlık sigortası ve yan haklar",
            "eğitim": "yıllık eğitim ve gelişim bütçesi",
            "bilgisayar": "zimmet ekipman yenileme ve IT destek",
            "şifre": "parola politikası ve bilgi güvenliği",
            "parola": "şifre değiştirme ve çok faktörlü doğrulama",
            "yedekleme": "veri yedekleme ve felaket kurtarma",
            "harcama": "seyahat masraf ve harcırah politikası",
        }
        lower_q = base.lower()
        for key, expansion in synonym_map.items():
            if key in lower_q:
                variants.append(f"{base} ({expansion})")
        keywords = [w for w in _TOKENIZER_RE.findall(lower_q) if len(w) >= 3 and w not in _TURKISH_STOPWORDS]
        if keywords:
            variants.append(" ".join(keywords))
            variants.append(f"Kurumsal prosedür ve yönetmelik: {' '.join(keywords)}")

    unique_queries: list[str] = [base]
    for v in variants:
        if v not in unique_queries:
            unique_queries.append(v)
        if len(unique_queries) >= num_variants + 1:
            break
    return unique_queries


def search_vector_chroma(query: str, limit: int = config.RRF_CANDIDATE_POOL) -> list[dict]:
    """
    ChromaDB üzerinde 1024 boyutlu `bge-m3` sorgu vektörü ile arama yapar,
    SQLite meta verileriyle birleştirir ve NumPy ile kosinüs skorunu doğrular.
    """
    sqlite_rows = {row["chunk_id"]: row for row in fetch_all_sqlite_chunks()}
    if not sqlite_rows:
        return []

    query_vec = compute_embeddings([query])[0]
    collection = get_chroma_collection()
    total_indexed = collection.count()
    if total_indexed == 0:
        return []

    n_results = min(max(limit, 10), total_indexed)
    res = collection.query(
        query_embeddings=[query_vec],
        n_results=n_results,
        include=["documents", "metadatas", "distances", "embeddings"],
    )

    ids = (res.get("ids") or [[]])[0]
    distances = (res.get("distances") or [[]])[0]
    embeddings = (res.get("embeddings") or [[]])[0]

    hits: list[dict] = []
    for idx, chunk_id in enumerate(ids):
        meta_row = sqlite_rows.get(chunk_id)
        if not meta_row:
            continue

        if embeddings is not None and idx < len(embeddings) and embeddings[idx] is not None:
            cos_sim = cosine_similarity_np(query_vec, list(embeddings[idx]))
        else:
            dist = float(distances[idx]) if idx < len(distances) else 1.0
            cos_sim = max(0.0, min(1.0, 1.0 - dist))

        hits.append(
            {
                "chunk_id": chunk_id,
                "document_name": meta_row["document_name"],
                "page_number": int(meta_row["page_number"]),
                "chunk_order": int(meta_row["chunk_order"]),
                "raw_text": meta_row["raw_text"],
                "vector_score": round(cos_sim, 4),
                "bm25_score": 0.0,
                "rrf_score": 0.0,
                "rerank_score": None,
                "confidence": round(cos_sim, 4),
            }
        )

    hits.sort(key=lambda x: x["vector_score"], reverse=True)
    return hits[:limit]


def search_bm25_lexical(query: str, limit: int = config.RRF_CANDIDATE_POOL) -> list[dict]:
    """
    SQLite'taki tüm parçalar üzerinde `rank-bm25` (BM25Okapi) ters dizin araması çalıştırır.
    """
    all_chunks = fetch_all_sqlite_chunks()
    if not all_chunks:
        return []

    tokenized_corpus = [tokenize_for_bm25(c["raw_text"]) for c in all_chunks]
    bm25 = BM25Okapi(tokenized_corpus)
    query_tokens = tokenize_for_bm25(query)
    if not query_tokens:
        return []

    raw_scores = bm25.get_scores(query_tokens)
    max_score = float(np.max(raw_scores)) if len(raw_scores) > 0 else 0.0

    scored_hits: list[dict] = []
    for chunk, raw_bm25 in zip(all_chunks, raw_scores):
        score_val = float(raw_bm25)
        if score_val <= 0.0:
            continue
        # BM25 skorunu [0, 1] güven aralığına doygunluk fonksiyonuyla normalize et
        norm_conf = min(1.0, score_val / max(max_score, 8.0)) * min(1.0, score_val / 4.5)
        scored_hits.append(
            {
                "chunk_id": chunk["chunk_id"],
                "document_name": chunk["document_name"],
                "page_number": int(chunk["page_number"]),
                "chunk_order": int(chunk["chunk_order"]),
                "raw_text": chunk["raw_text"],
                "vector_score": 0.0,
                "bm25_score": round(score_val, 4),
                "rrf_score": 0.0,
                "rerank_score": None,
                "confidence": round(norm_conf, 4),
            }
        )

    scored_hits.sort(key=lambda x: x["bm25_score"], reverse=True)
    return scored_hits[:limit]


def compute_rrf_fusion(
    ranked_lists: list[list[dict]],
    k: int = config.RRF_K,
    max_candidates: int = config.RRF_CANDIDATE_POOL,
) -> list[dict]:
    """
    Farklı arama listelerini Reciprocal Rank Fusion (RRF) formülüyle birleştirir:
        RRF_Skoru(d) = Σ_{m} 1 / (k + Sıra_m(d))   (k = 60)
    """
    rrf_totals: dict[str, float] = {}
    merged_records: dict[str, dict] = {}

    active_lists = [lst for lst in ranked_lists if lst]
    if not active_lists:
        return []

    for ranked_list in active_lists:
        for rank_idx, item in enumerate(ranked_list, start=1):
            cid = item["chunk_id"]
            rrf_totals[cid] = rrf_totals.get(cid, 0.0) + (1.0 / (k + rank_idx))

            if cid not in merged_records:
                merged_records[cid] = dict(item)
            else:
                existing = merged_records[cid]
                existing["vector_score"] = max(existing.get("vector_score", 0.0), item.get("vector_score", 0.0))
                existing["bm25_score"] = max(existing.get("bm25_score", 0.0), item.get("bm25_score", 0.0))
                existing["confidence"] = max(existing.get("confidence", 0.0), item.get("confidence", 0.0))

    sorted_cids = sorted(rrf_totals.keys(), key=lambda c: rrf_totals[c], reverse=True)
    theoretical_max_rrf = len(active_lists) / (k + 1.0)

    fused_results: list[dict] = []
    for cid in sorted_cids[:max_candidates]:
        record = merged_records[cid]
        rrf_val = rrf_totals[cid]
        record["rrf_score"] = round(rrf_val, 6)

        # RRF katkısı ile temel sinyal güvenini harmanla (alakasız tuzak sorgularda RRF sırası güveni yapay şişirmemeli)
        rrf_norm = min(1.0, rrf_val / max(theoretical_max_rrf, 1e-6))
        signal_conf = max(record.get("vector_score", 0.0), record.get("confidence", 0.0))
        if record.get("bm25_score", 0.0) >= 2.0 and record.get("vector_score", 0.0) >= 0.22:
            blended_conf = min(1.0, signal_conf * (0.75 + 0.35 * rrf_norm))
        else:
            blended_conf = signal_conf * min(1.0, 0.55 + 0.45 * rrf_norm)

        record["confidence"] = round(blended_conf, 4)
        fused_results.append(record)

    return fused_results


def _get_flashrank_ranker():
    """FlashRank CPU yeniden sıralayıcı örneğini tembel (lazy) yükler."""
    global _FLASHRANK_INSTANCE, _FLASHRANK_UNAVAILABLE
    if _FLASHRANK_UNAVAILABLE:
        return None
    if _FLASHRANK_INSTANCE is not None:
        return _FLASHRANK_INSTANCE

    try:
        from flashrank import Ranker

        cache_dir = config.STORAGE_DIR / "flashrank_cache"
        cache_dir.mkdir(parents=True, exist_ok=True)
        model_dir = cache_dir / config.FLASHRANK_MODEL_NAME
        # Çevrimdışı ortamda model dosyası henüz önbellekte yoksa ağ indirmesinde takılmamak için kontrol et
        if not model_dir.exists() and not any(cache_dir.glob("*.onnx")):
            _FLASHRANK_UNAVAILABLE = True
            return None
        _FLASHRANK_INSTANCE = Ranker(model_name=config.FLASHRANK_MODEL_NAME, cache_dir=str(cache_dir))
        return _FLASHRANK_INSTANCE
    except Exception:
        _FLASHRANK_UNAVAILABLE = True
        return None


def rerank_with_flashrank(
    query: str,
    candidates: list[dict],
    top_k: int = config.FINAL_TOP_K,
) -> list[dict]:
    """
    RRF'ten gelen en iyi 20 adayı FlashRank kullanarak GPU gerektirmeden CPU üzerinde
    yeniden sıralar ve en alakalı 3-5 parçayı seçer.
    """
    if not candidates:
        return []

    pool = candidates[: config.RRF_CANDIDATE_POOL]
    ranker = _get_flashrank_ranker()

    if ranker is not None:
        try:
            from flashrank import RerankRequest

            passages = [
                {
                    "id": idx,
                    "text": item["raw_text"],
                    "meta": {"chunk_id": item["chunk_id"]},
                }
                for idx, item in enumerate(pool)
            ]
            req = RerankRequest(query=query, passages=passages)
            reranked_raw = ranker.rerank(req)

            by_cid = {item["chunk_id"]: dict(item) for item in pool}
            reranked_hits: list[dict] = []
            q_toks = set(tokenize_for_bm25(query))
            max_rrf = max((item.get("rrf_score", 0.0) for item in pool), default=1.0) or 1.0
            for r_item in reranked_raw:
                cid = r_item["meta"]["chunk_id"]
                record = by_cid[cid]
                fl_score = float(r_item.get("score", 0.0))
                doc_toks = set(tokenize_for_bm25(record["raw_text"]))
                lex_overlap = len(q_toks & doc_toks) / max(len(q_toks), 1)
                rrf_norm = record.get("rrf_score", 0.0) / max_rrf
                vec_s = record.get("vector_score", 0.0)
                base_conf = record.get("confidence", 0.0)
                # FlashRank çapraz kodlayıcı (cross-encoder) skoru ile RRF, vektör ve kelime örtüşmesini birleştir
                combined_rerank = round(
                    0.42 * vec_s + 0.30 * rrf_norm + 0.20 * min(1.0, lex_overlap * 2.2) + 0.08 * fl_score,
                    4,
                )
                record["rerank_score"] = combined_rerank
                if base_conf >= 0.25:
                    record["confidence"] = round(max(base_conf, combined_rerank), 4)
                else:
                    record["confidence"] = round(base_conf, 4)
                reranked_hits.append(record)

            reranked_hits.sort(key=lambda x: (x["rerank_score"] or 0.0, x["rrf_score"]), reverse=True)
            return reranked_hits[:top_k]
        except Exception:
            pass

    # FlashRank modeli çevrimdışı önbellekte yoksa CPU tabanlı çapraz-özellik (cross-feature) sıralayıcı
    q_tokens = set(tokenize_for_bm25(query))
    rescored: list[dict] = []
    for item in pool:
        rec = dict(item)
        doc_tokens = set(tokenize_for_bm25(rec["raw_text"]))
        overlap = len(q_tokens & doc_tokens) / max(len(q_tokens), 1)
        exact_phrase = 0.20 if query.strip().lower() in rec["raw_text"].lower() else 0.0
        cross_score = min(1.0, 0.50 * overlap + 0.30 * rec.get("confidence", 0.0) + exact_phrase)
        rec["rerank_score"] = round(cross_score, 4)
        rec["confidence"] = round(max(rec.get("confidence", 0.0), cross_score) if overlap > 0 else rec.get("confidence", 0.0) * 0.5, 4)
        rescored.append(rec)

    rescored.sort(key=lambda x: (x["rerank_score"] or 0.0, x["rrf_score"]), reverse=True)
    return rescored[:top_k]


def retrieve_chunks(
    query: str,
    mode: RetrievalMode = "hybrid_rerank",
    top_k: int = config.FINAL_TOP_K,
    use_fusion: bool = False,
) -> dict:
    """
    Ana arama yönlendiricisi.
    Desteklenen modlar:
      - "vector"        : Yalnızca ChromaDB 1024-dim Vektör Araması
      - "bm25"          : Yalnızca rank-bm25 Anahtar Kelime Araması
      - "hybrid_rrf"    : Vektör + BM25 -> RRF (k=60) Birleştirme
      - "hybrid_rerank" : Vektör + BM25 -> RRF (k=60) En İyi 20 Aday -> FlashRank CPU Yeniden Sıralama
    """
    queries = generate_fusion_queries(query) if use_fusion else [query.strip()]
    if not queries or not queries[0]:
        return {"queries": [], "candidates_count": 0, "chunks": []}

    if mode == "vector":
        lists = [search_vector_chroma(q, limit=config.RRF_CANDIDATE_POOL) for q in queries]
        merged = compute_rrf_fusion(lists, k=config.RRF_K, max_candidates=top_k) if len(lists) > 1 else lists[0][:top_k]
        return {"queries": queries, "candidates_count": len(lists[0]), "chunks": merged}

    if mode == "bm25":
        lists = [search_bm25_lexical(q, limit=config.RRF_CANDIDATE_POOL) for q in queries]
        merged = compute_rrf_fusion(lists, k=config.RRF_K, max_candidates=top_k) if len(lists) > 1 else lists[0][:top_k]
        return {"queries": queries, "candidates_count": len(lists[0]), "chunks": merged}

    # Hibrit modlar (hybrid_rrf ve hybrid_rerank)
    all_ranked_lists: list[list[dict]] = []
    for q in queries:
        vec_hits = search_vector_chroma(q, limit=config.RRF_CANDIDATE_POOL)
        bm25_hits = search_bm25_lexical(q, limit=config.RRF_CANDIDATE_POOL)
        all_ranked_lists.append(vec_hits)
        all_ranked_lists.append(bm25_hits)

    rrf_top20 = compute_rrf_fusion(
        all_ranked_lists,
        k=config.RRF_K,
        max_candidates=config.RRF_CANDIDATE_POOL,
    )

    if mode == "hybrid_rrf":
        return {
            "queries": queries,
            "candidates_count": len(rrf_top20),
            "chunks": rrf_top20[:top_k],
        }

    # mode == "hybrid_rerank": RRF en iyi 20 adayı FlashRank ile yeniden sırala
    final_chunks = rerank_with_flashrank(query, rrf_top20, top_k=top_k)
    return {
        "queries": queries,
        "candidates_count": len(rrf_top20),
        "chunks": final_chunks,
    }
